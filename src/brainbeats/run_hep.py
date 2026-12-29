"""run_hep - Epoch EEG data around heartbeats for heartbeat-evoked potential
(HEP), heartbeat-related spectral perturbation (HRSP) and phase coupling
(HRPC) analyses.

Python port of BrainBeats functions/run_HEP.m (main, v1.7); see its header
for the steps and their reasons. In short:
  1. epoch window: params['hep_window'] (ms, default [-300 600]) or
     'adaptive' (ends 50 ms before the next QRS of the 5% shortest
     intervals, 400-1000 ms);
  2. heartbeats followed by the next one (any detected beat,
     params['detected_beats']) before the epoch end + 50 ms are rejected,
     then outlier inter-beat intervals (Grubbs);
  3. 'R-peak' events, epochs with 650 ms of padding (epochs crossing a
     'boundary' event or the data edges dropped), cropped to the window;
  4. params['clean_eeg']: bad epochs, ICA and ICLabel with eegprep (tested to
     run; not compared with MATLAB), the same linear cleaning applied to the
     continuous data (least squares from the epochs before and after);
  5. hep_level 'ics' or 'both': HEP, HRSP and HRPC of the independent
     components (hep_all_ics);
  6. 'ref' 'csd' (with clean_eeg): surface Laplacian of the epochs and the
     continuous data;
  7. QRS map of the cardiac field artifact and its stability (cfa_map;
     params['hep_cfa'], default on; not for PPG beats without the pulse
     arrival time);
  8. prestim: each heartbeat's baseline voltage (params['hep_baseline_win'],
     default [-150 -50] ms) and induced band power before the QRS;
  9. channels ('channels', 'both'): HRSP, HRPC and the surrogate control
     (compute_hep_tf) of all channels and of the ROI average
     (params['hep_roi'], default frontocentral);
 10. params['keep_heart']: heart channel(s) epoched at the same heartbeats,
     filtered like the EEG (eegprep pop_eegfiltnew);
 11. params['save']: <name>_HEP.set (eegprep, with the brainbeats struct),
     <name>_HEP_beats.csv (ROI values of each heartbeat) and _HEP_CFA.txt.
Not ported: the figures (MATLAB's plots), the ICA copy options of clean_eeg
(ica_cont, ica_asr, ica_epochs, ica_srate), GEDAI and the 'ica_ecg' and
'ica_caracas' heart removals.

Without clean_eeg, steps 1-3 and 5-10 are numpy and reproduce MATLAB:
the epochs are cut with EEGLAB's own index arithmetic (pop_epoch: pos0 =
floor(latency), [round(L1), round(L2 - 1)] points; pop_select 'point': the
crop goes through eeg_point2lat and epoch again), so that HEP.times and the
data are those of MATLAB to the bit.

Also done here (brainbeats_process.m in MATLAB, between the heart and the
HEP blocks): PPG beats shifted back to the heartbeats by the pulse arrival
time ('ppg_transit', ppg_transit_shift; detected_beats shifted too) and the
ECG regression ('heart_removal' 'ecg_regression', remove_heart_regression,
v1.6 port).

Conventions: Rpeaks, params['detected_beats'] and all returned sample
indices are 0-based (MATLAB's minus 1); heartbeat numbers too (0 = the first
heartbeat kept). EEG and CARDIO are EEGLAB datasets as dicts (eegprep's
pop_loadset): data (channels x samples), srate, chanlocs, event (latency in
EEGLAB's 1-based samples), ref, and optionally the ICA fields.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026.
"""
from __future__ import annotations

import copy
import csv
import math
import os
import warnings

import numpy as np

from .cfa import cfa_amplitude, cfa_map, cfa_report
from .compute_hep_tf import compute_hep_tf
from .matlab_utils import grubbs_outliers, matlab_round, percentile_matlab
from .mlmath import colon, median, round_int
from .mlspec import linspace
from .params import default_params

__all__ = ['run_hep', 'pop_run_hep', 'ppg_transit_shift', 'hep_all_ics', 'epoch_points', 'crop_points']

_ROI = ['F1', 'F2', 'F3', 'F4', 'Fz', 'FC1', 'FC2', 'FC3', 'FC4', 'FCz', 'C1', 'C2', 'C3', 'C4', 'Cz']


def run_hep(EEG, CARDIO=None, params=None, Rpeaks=None):
    """HEP, HRSP and HRPC of a continuous EEG dataset time-locked to the
    heartbeats Rpeaks (0-based samples of EEG). Returns the epoched dataset
    (dict) with the results in HEP['brainbeats']."""
    params = default_params(**(dict(params) if params else {}))
    params['analysis'] = 'hep'
    fs = float(EEG['srate'])
    params['fs'] = fs
    EEG = dict(EEG)
    EEG['event'] = [dict(e) for e in _as_list(EEG.get('event'))]
    EEG['brainbeats'] = copy.deepcopy(EEG.get('brainbeats') or {})
    pre_in = EEG['brainbeats'].setdefault('preprocessings', {})
    _ica_checkset(EEG)
    X = np.asarray(EEG['data'], float)
    n_pts = X.shape[1]
    Rpeaks = np.asarray(Rpeaks, float).ravel()

    # PPG: beats shifted back to the heartbeats (brainbeats_process.m)
    if str(params.get('heart_signal', 'ecg')).lower() == 'ppg':
        Rpeaks, pat_info = ppg_transit_shift(params, CARDIO, X, fs, Rpeaks)
        if pat_info:
            pre_in['ppg_transit'] = pat_info
            if params.get('detected_beats') is not None and 'shift' in pat_info:
                D = np.asarray(params['detected_beats'], float).ravel() - pat_info['shift']
                params['detected_beats'] = D[D >= 0]
    # ECG regression of the cardiac field artifact (brainbeats_process.m, v1.6 port)
    if (params.get('clean_eeg') and str(params.get('heart_removal', '')).lower() == 'ecg_regression'):
        if str(params.get('heart_signal', 'ecg')).lower() == 'ecg' and CARDIO is not None:
            from .remove_heart_regression import remove_heart_regression
            EEG, pre_in['heart_regression'] = remove_heart_regression(EEG, CARDIO, Rpeaks + 1, params)
            EEG['brainbeats'] = EEG.get('brainbeats') or {'preprocessings': pre_in}
            X = np.asarray(EEG['data'], float)
        else:
            warnings.warn('ECG regression needs an ECG channel: the heart artifact is not removed.')

    # 1. Epoch window (ms)
    IBI = np.concatenate([np.diff(Rpeaks), [np.nan]]) / fs * 1000
    if params.get('hep_window') is None or (not isinstance(params['hep_window'], str)
                                            and np.size(params['hep_window']) == 0):
        params['hep_window'] = [-300, 600]
    qrs_margin = 50
    if isinstance(params['hep_window'], str):
        p5 = percentile_matlab(IBI, 5)
        win_end = math.floor((p5 - qrs_margin) / 10) * 10
        win_end = min(max(win_end, 400), 1000)
        epoch_win = np.array([-300.0, float(win_end)])
        print(f'Adaptive HEP window: {epoch_win[0]:g} to {epoch_win[1]:g} ms (5th percentile of the '
              f'inter-beat intervals: {p5:.0f} ms). ')
        warnings.warn('The adaptive HEP window depends on the heart rate of this recording. It is meant '
                      'for within-subject analyses: for group analyses, use the same fixed window for '
                      "all subjects (e.g. 'hep_window',[-300 600]) or crop all subjects to the "
                      'shortest one.')
    else:
        epoch_win = np.asarray(params['hep_window'], float).ravel()
    params['hep_window'] = epoch_win

    # 2. Beats followed by the next QRS (any detected beat) before the epoch end + 50 ms
    min_ibi = epoch_win[1] + qrs_margin
    next_qrs = IBI.copy()
    D = params.get('detected_beats')
    if D is not None and np.size(D):
        D = np.sort(np.asarray(D, float).ravel())
        j = np.searchsorted(D, Rpeaks, side='right')            # first detected beat after (0-based)
        next_d = np.full(Rpeaks.shape, np.inf)
        v = j < D.size
        next_d[v] = (D[j[v]] - Rpeaks[v]) / fs * 1000
        next_qrs = np.fmin(IBI, next_d)
    keep = ~(next_qrs < min_ibi)
    if (~keep).any():
        print(f'Removing {int((~keep).sum())}/{IBI.size} heartbeats followed by the next one within '
              f'{min_ibi:g} ms (epoch end + {qrs_margin:g} ms). ')
    kept = np.flatnonzero(keep & ~np.isnan(IBI))
    outliers = kept[grubbs_outliers(IBI[kept])]
    if outliers.size:
        print(f'Removing {outliers.size} outlier trials with the following interbeat intervals (IBI): ')
        for o in outliers:
            print(f'   - IBI = {IBI[o]:g} (ms) ')
        keep[outliers] = False
    print(f'{int(keep.sum())}/{Rpeaks.size} heartbeats kept for HEP epochs. ')
    n_short = int((next_qrs < min_ibi).sum())
    if n_short > .25 * Rpeaks.size:
        warnings.warn(f'{100 * n_short / Rpeaks.size:.0f}% of the heartbeats are followed by the next one '
                      f'within {min_ibi:g} ms: the HEP comes from the slower heartbeats of this recording, '
                      'a subset that depends on the heart rate.')
    beat_counts = {'total': int(Rpeaks.size), 'short_ibi': n_short, 'outlier_ibi': int(outliers.size),
                   'median_ibi_all': _nanmedian(IBI), 'median_ibi_kept': _nanmedian(IBI[keep])}
    all_beats = Rpeaks.copy()                       # whole heartbeat train, for the surrogates
    Rpeaks = Rpeaks[keep]
    IBI = IBI[keep]

    # Analysis settings
    heart_labels = list(_as_list(params.get('heart_channels')))
    level = params.get('hep_level') or 'channels'
    do_chans = level in ('channels', 'both')
    do_ics = level in ('ics', 'both')
    use_csd = bool(params.get('clean_eeg')) and params.get('ref') == 'csd'
    n_surr = int(params.get('hep_surrogates') or 0)
    surr_stat = str(params.get('hep_surr_stat') or 'tmax').lower()
    tf_freqs = np.arange(4, 31, dtype=float)
    if params.get('hep_tf_freqs') is not None and np.size(params['hep_tf_freqs']):
        f = np.asarray(params['hep_tf_freqs'], float).ravel()
        tf_freqs = colon(f[0], 1, f[-1])
    do_cfa = params.get('hep_cfa') is None or bool(params['hep_cfa'])
    bl_win = np.asarray(params.get('hep_baseline_win') if params.get('hep_baseline_win') is not None
                        else [-150, -50], float).ravel()

    # 3. R-peak events and the padded epochs (pop_epoch)
    n_ev = len(EEG['event'])
    for i, r in enumerate(Rpeaks):
        EEG['event'].append({'type': 'R-peak', 'latency': float(r) + 1, 'duration': 0.0,
                             'urevent': n_ev + i + 1, 'beat': i})
    order = np.argsort([float(e['latency']) for e in EEG['event']], kind='stable')
    EEG['event'] = [EEG['event'][i] for i in order]
    pad = 650
    W = epoch_points(X, EEG['event'], fs, (epoch_win + np.array([-pad, pad])) / 1000, 'R-peak')
    if W['data'].shape[2] == 0:
        raise ValueError('run_hep: no heartbeat epoch within the data.')
    wide_beats = W['beats']                         # heartbeat (0-based) of each padded epoch

    # 4. Cleaning of the epochs (eegprep), and the same on the continuous data
    removed_trials = np.zeros(0, int)
    removed_comps = np.zeros(0, int)
    HEPwide = _wide_dataset(EEG, W)
    has_ica = _has_ica(EEG)
    raw_wide_data = W['data']
    if params.get('clean_eeg'):
        HEPwide, removed_trials, removed_comps = _clean_eeg_epochs(HEPwide, params, fs)
    elif do_ics and not has_ica:
        HEPwide = _run_ica(HEPwide, params)
    data_w = np.asarray(HEPwide['data'], float)
    if data_w.ndim == 2:
        data_w = data_w[:, :, None]
    beats_w = np.delete(wide_beats, removed_trials)

    # Crop to the analysis window (pop_select 'point')
    times_w = W['times']
    i_win = np.flatnonzero((times_w >= epoch_win[0]) & (times_w < epoch_win[1]))
    Cr = crop_points(data_w, W['xmin'], W['xmax'], fs, int(i_win[0]) + 1, int(i_win[-1]) + 1)
    hep_data, hep_times = Cr['data'], Cr['times']
    beat_idx = beats_w[Cr['kept']]
    hep_data = hep_data[:, :, :]
    beat_counts['bad_epochs'] = int(removed_trials.size)
    beat_counts['kept'] = int(hep_data.shape[2])
    hep_beats = Rpeaks[beat_idx].astype(np.int64)

    HEP = _hep_dataset(EEG, hep_data, hep_times, Cr, fs, beat_idx)
    if params.get('clean_eeg'):
        for f in ('icaweights', 'icasphere', 'icawinv', 'icachansind'):
            if f in HEPwide:
                HEP[f] = HEPwide[f]
    prep = HEP['brainbeats'].setdefault('preprocessings', {})
    prep['hep_window'] = epoch_win
    prep['hep_beats'] = beat_counts
    if params.get('clean_eeg'):
        prep['removed_eeg_trials'] = removed_trials
        prep['removed_eeg_components'] = removed_comps

    # Discontinuities; spans no surrogate window reaches (rejected epochs, data
    # before the first and after the last epoch)
    bnd = np.array([float(e['latency']) - 1 for e in EEG['event']
                    if str(e.get('type', '')) == 'boundary'])
    w_smp = round_int(epoch_win / 1000 * fs).astype(np.int64)
    excl = np.zeros((0, 2))
    if removed_trials.size:
        rb = wide_beats[removed_trials]
        excl = Rpeaks[rb][:, None] + w_smp[None, :]
    excl = np.vstack([excl, [0, Rpeaks[wide_beats.min()] + w_smp[0] - 1],
                      [Rpeaks[wide_beats.max()] + w_smp[1] + 1, n_pts - 1]])

    # Continuous data with the same linear cleaning as the epochs
    Xc = X
    if (do_chans or do_ics) and params.get('clean_eeg'):
        kept_tr = np.setdiff1d(np.arange(raw_wide_data.shape[2]), removed_trials)
        Xr = raw_wide_data[:, :, kept_tr].reshape(raw_wide_data.shape[0], -1, order='F')
        Yc = data_w.reshape(data_w.shape[0], -1, order='F')
        T = np.linalg.lstsq(Xr.T, Yc.T, rcond=None)[0].T          # minimum-norm least squares
        err = np.linalg.norm(Yc - T @ Xr) / np.linalg.norm(Yc)
        if err > 1e-3:
            warnings.warn('The EEG cleaning of the epochs is not reproduced exactly on the continuous '
                          f'data (relative error {err:.1e}).')
        before = cfa_amplitude(Xc, hep_beats, fs)
        Xc = T @ Xc
        prep.update(cfa_report(before, cfa_amplitude(Xc, hep_beats, fs), 'EEG cleaning'))

    # 5. Independent components
    tf_opts = {'freqs': tf_freqs, 'nSurr': n_surr, 'allBeats': all_beats, 'boundaries': bnd,
               'exclude': excl, 'hep_times': hep_times, 'stat': surr_stat}
    if do_ics:
        HEP['brainbeats']['ics'] = hep_all_ics(HEPwide, Xc, hep_beats, epoch_win, fs, tf_opts,
                                               removed_comps)

    # 6. Surface Laplacian
    if use_csd:
        from .csd_transform import csd_transform_data
        HEP['data'], C = csd_transform_data(HEP['data'], _labels(HEP))
        Xc = C @ Xc
        HEP['ref'] = 'csd-transform'
    unit = 'uV/cm^2' if str(HEP.get('ref', '')).lower() == 'csd-transform' else 'uV'
    beat_time = hep_beats / fs                       # s; sample 0 is t = 0

    # 7. QRS map of the cardiac field artifact
    if do_cfa and str(params.get('heart_signal', 'ecg')).lower() == 'ppg' and 'ppg_transit' not in pre_in:
        print('QRS map not computed: the epochs are time-locked to the PPG pulses without the pulse '
              'arrival time. ')
        do_cfa = False
    labels = _labels(HEP)
    if do_cfa:
        ref = _ref_text(HEP.get('ref'))
        if params.get('clean_eeg'):
            hr = 'none'
            if params.get('heart_removal'):
                hr = str(params['heart_removal'])
                if ((hr == 'ecg_regression' and 'heart_regression' not in pre_in)
                        or (hr == 'ssp' and 'heart_ssp' not in pre_in)):
                    hr = f'none ({hr} was not applied)'
            info = [f"Reference: {ref}. Heart-artifact removal: {hr}"
                    + ('' if hr.startswith('none') else ' (so this is the field left after the removal)')
                    + '.']
        else:
            info = [f'No EEG cleaning (reference of the input data: {ref}).']
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter('always')
                cfa = cfa_map(HEP['data'], hep_times, beat_time, {'info': info, 'unit': unit})
            for w in wl:
                warnings.warn(str(w.message))
            cfa['channels'] = labels
            HEP['brainbeats']['cfa'] = cfa
            print(f"QRS map (cardiac field artifact): {cfa['latency']:g} ms, GFP {cfa['gfp']:.2f} {unit}. "
                  f"{cfa['summary']} ")
            if cfa['changed']:
                warnings.warn(f"QRS map (cardiac field artifact) {cfa['summary']} See "
                              "HEP['brainbeats']['cfa']['notes'].")
        except Exception as exc:                   # MATLAB: try ... catch, warning
            warnings.warn(f'QRS map not computed: {exc}')
            do_cfa = False

    # 8. Each heartbeat's baseline voltage
    i_bl = (hep_times >= bl_win[0]) & (hep_times <= bl_win[1])
    if not i_bl.any():
        warnings.warn(f'The baseline window [{bl_win[0]:g} {bl_win[1]:g}] ms is outside the epochs: no '
                      'baseline values exported.')
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        baseline = HEP['data'][:, i_bl, :].mean(axis=1)
    prestim = {'baseline_window': bl_win, 'baseline': baseline, 'channels': labels,
               'beat_time': beat_time, 'ibi': IBI[beat_idx], 'unit': unit}

    # ROI (default frontocentral)
    roi_labels = list(_as_list(params.get('hep_roi'))) or _ROI
    low = [l.lower() for l in labels]
    roi_low = {str(r).lower() for r in roi_labels}
    roi = [i for i, l in enumerate(low) if l in roi_low]
    if not roi:
        cand = [i for i, l in enumerate(low) if l in ('fz', 'cz')]
        roi = [cand[0] if cand else 0]
        warnings.warn(f"None of the ROI channels ({' '.join(map(str, roi_labels))}) is in the data: "
                      f'using {labels[roi[0]]}.')
    prep['hep_roi'] = [labels[i] for i in roi]

    # 9. Channels: HRSP, HRPC and surrogates of the ROI average and of all channels
    if do_chans:
        sig = Xc[roi].mean(axis=0)
        if n_surr > 0:
            print(f'Surrogate heartbeat control ({n_surr:g} surrogates)... ')
        tf_main, surr_main = compute_hep_tf(sig, fs, hep_beats, epoch_win, tf_opts)
        HEP['brainbeats']['roi'] = {'channels': [labels[i] for i in roi], 'hep': tf_main['hep'],
                                    'hep_times': tf_main['hep_times'],
                                    'tf': {k: v for k, v in tf_main.items() if k != 'hep'},
                                    'surrogate': surr_main}
        print(f'Computing HRSP and HRPC on {Xc.shape[0]:g} channels... ')
        opts = dict(tf_opts)
        opts['prestim'] = {'win': [epoch_win[0], -50], 'bands': [[4, 8], [8, 13], [13, 31]],
                           'names': ['theta', 'alpha', 'beta']}
        tf, surr = compute_hep_tf(Xc, fs, hep_beats, epoch_win, opts)
        tf['channels'] = labels
        loc = {int(b): i for i, b in enumerate(tf['beats'])}
        P = np.full(tf['prestim']['power'].shape[:2] + (hep_beats.size,), np.nan)
        for e, b in enumerate(hep_beats):
            if int(b) in loc:
                P[:, :, e] = tf['prestim']['power'][:, :, loc[int(b)]]
        prestim.update(power_window=tf['prestim']['win'], bands=tf['prestim']['names'],
                       band_limits=tf['prestim']['bands'], power=P)
        HEP['brainbeats']['hrsp'] = {k: v for k, v in tf.items() if k not in ('hep', 'prestim')}
        if surr is not None:
            surr.update(channels=labels, times=tf['times'], hep_times=tf['hep_times'], freqs=tf['freqs'])
            surr['hep']['real'] = tf['hep']
            HEP['brainbeats']['surrogate'] = surr
            nT = int((surr['hep']['p_tfce'] < .05).sum()) if 'p_tfce' in surr['hep'] else float('nan')
            print(f"Surrogate control ({surr['nSurrHep']} surrogate HEPs): "
                  f"{int((surr['hep']['p_' + surr_stat] < .05).sum())}/{surr['hep']['p_fdr'].size} HEP "
                  'points (channels x latencies) differ from the surrogates (p < .05; max statistic: '
                  f"{int((surr['hep']['p_tmax'] < .05).sum())}, FDR: {int((surr['hep']['p_fdr'] < .05).sum())}"
                  f', TFCE: {nT:g}). ')
    prestim['notes'] = [
        'Values of each heartbeat before its QRS, for group-level or single-trial models; not used to '
        'correct the HEP (within one recording, a regressor centered on its mean cannot change the '
        'average HEP).',
        f'baseline: mean voltage at {bl_win[0]:g} to {bl_win[1]:g} ms ({unit}, channels x heartbeats): '
        'the regressor of a regression-based baseline correction (Alday, 2019).',
        'power: induced power (the HEP subtracted from each heartbeat) averaged over the latencies of '
        f'power_window and the frequencies of each band (({unit})^2, channels x bands x heartbeats; '
        'Morlet wavelets of 5 cycles: theta is smeared over the cardiac cycle). NaN: band outside '
        'hep_tf_freqs, or heartbeat too close to a data edge.',
        'beat_time: time of each heartbeat in the recording (s); ibi: interval to the next heartbeat (ms).']
    HEP['brainbeats']['prestim'] = prestim

    # 10. Heart channel(s), filtered like the EEG, epoched at the same heartbeats
    if params.get('keep_heart') and CARDIO is not None:
        C = _filter_heart(CARDIO, params)
        hep_idx = round_int(hep_times / 1000 * fs).astype(np.int64)
        Hd = C[:, hep_beats[:, None] + hep_idx[None, :]].transpose(0, 2, 1)
        HEP['data'] = np.concatenate([HEP['data'], Hd], axis=0)
        HEP['nbchan'] = HEP['data'].shape[0]
        names = heart_labels or _labels(CARDIO)
        HEP['chanlocs'] = list(HEP['chanlocs']) + [{'labels': str(n)} for n in names[:Hd.shape[0]]]

    # 11. Save
    if params.get('save'):
        _save(HEP, EEG, roi, do_cfa)
    return HEP


# --------------------------------------------------------------- epoching
def epoch_points(X, events, fs, lim, etype):
    """pop_epoch(EEG, {etype}, lim) of continuous data X, with EEGLAB's
    arithmetic: L = lim * srate points; [round(L1), round(L2 - 1)] around
    pos0 = floor(latency); epochs outside the data dropped; events with
    latency in [pos0 + L1, pos0 + L2) belong to the epoch; epochs holding a
    'boundary' event dropped. events: EEGLAB events (1-based latencies),
    sorted by latency. Returns data (channels x points x epochs), xmin, xmax,
    times (ms, MATLAB linspace), beats (the 'beat' field of each time-locking
    event) and index (the time-locking event of each epoch)."""
    lat = np.array([float(e['latency']) for e in events])
    L = np.asarray(lim, float) * fs
    r0, r1 = int(round_int(L[0])), int(round_int(L[1] - 1))
    n_pts = X.shape[1]
    sel = [i for i, e in enumerate(events) if str(e.get('type', '')) == etype]
    is_bnd = np.array([str(e.get('type', '')) == 'boundary' for e in events])
    segs, beats, index = [], [], []
    for i in sel:
        pos0 = math.floor(lat[i])
        a, b = pos0 + r0, pos0 + r1                           # 1-based, inclusive
        if a < 1 or b > n_pts:
            continue
        inside = (lat >= pos0 + L[0]) & (lat < pos0 + L[1])
        if (inside & is_bnd).any():
            continue
        segs.append(X[:, a - 1:b])
        beats.append(int(events[i].get('beat', -1)))
        index.append(i)
    data = np.stack(segs, axis=2) if segs else np.zeros((X.shape[0], r1 - r0 + 1, 0))
    xmin, xmax = r0 / fs, r1 / fs
    return {'data': data, 'xmin': xmin, 'xmax': xmax,
            'times': linspace(xmin * 1000, xmax * 1000, r1 - r0 + 1),
            'beats': np.array(beats, np.int64), 'index': np.array(index, np.int64)}


def crop_points(data, xmin, xmax, fs, p1, p2):
    """pop_select(EEG, 'point', [p1 p2]) of epoched data (1-based points):
    times from eeg_point2lat, clamped to [xmin xmax], then epoch() around
    each epoch's time 0 (pos0 = floor of MATLAB linspace(1 - xmin*srate,
    ...)). Returns data, xmin, xmax, times and kept (epochs inside)."""
    n_ch, pnts, trials = data.shape
    t = [(p - 1) / fs + xmin for p in (p1, p2)]
    t = [min(max(v, xmin), xmax) for v in t]
    L = np.array(t) * fs
    r0, r1 = int(round_int(L[0])), int(round_int(L[1] - 1))
    a0 = 1 - (xmin * fs)
    lat0 = linspace(a0, pnts * (trials - 1) + a0, trials)
    flat = data.reshape(n_ch, -1, order='F')
    width = pnts * trials
    segs, kept = [], []
    for e in range(trials):
        pos0 = math.floor(lat0[e])
        a, b = pos0 + r0, pos0 + r1
        if (a - 1) // pnts == (b - 1) // pnts and a >= 1 and b <= width:
            segs.append(flat[:, a - 1:b])
            kept.append(e)
    xmn, xmx = r0 / fs, r1 / fs
    out = np.stack(segs, axis=2) if segs else np.zeros((n_ch, r1 - r0 + 1, 0))
    return {'data': out, 'xmin': xmn, 'xmax': xmx,
            'times': linspace(xmn * 1000, xmx * 1000, r1 - r0 + 1), 'kept': np.array(kept, np.int64)}


# -------------------------------------------------------------- components
def hep_all_ics(HEPwide, Xc, hep_beats, epoch_win, fs, opts, removed=()):
    """HEP, HRSP, HRPC and surrogates of the ICs left after the cleaning,
    from their activations on the continuous (cleaned) data; polarity: the
    largest map value positive. removed: 0-based IC numbers removed by the
    cleaning. ic: 0-based IC numbers of the decomposition."""
    if not _has_ica(HEPwide):
        warnings.warn("No ICA decomposition: the IC measures need one ('clean_eeg' or an ICA in the "
                      'dataset).')
        return None
    ch_idx = np.asarray(HEPwide['icachansind'], int).ravel()
    if ch_idx.size and ch_idx.min() >= 1 and ch_idx.max() >= Xc.shape[0]:
        ch_idx = ch_idx - 1                                  # stored 1-based (EEGLAB)
    W = np.atleast_2d(np.asarray(HEPwide['icaweights'], float)) @ np.atleast_2d(
        np.asarray(HEPwide['icasphere'], float))
    maps = np.atleast_2d(np.asarray(HEPwide['icawinv'], float))
    probs = None
    try:
        probs = HEPwide['etc']['ic_classification']['ICLabel']['classifications']
    except (KeyError, TypeError):
        probs = None
    if probs is None or np.asarray(probs).shape[0] != W.shape[0]:
        try:
            import eegprep
            tmp = dict(HEPwide)
            tmp['etc'] = dict(tmp.get('etc') or {})
            tmp = eegprep.pop_iclabel(tmp, 'default')
            tmp = tmp[0] if isinstance(tmp, tuple) else tmp
            probs = tmp['etc']['ic_classification']['ICLabel']['classifications']
        except Exception:
            probs = None
    i_max = np.argmax(np.abs(maps), axis=0)
    sgn = np.sign(maps[i_max, np.arange(maps.shape[1])])
    A = (W @ Xc[ch_idx]) * sgn[:, None]
    print(f'Computing HEP, HRSP and HRPC of {A.shape[0]} independent components... ')
    tf, surr = compute_hep_tf(A, fs, hep_beats, epoch_win, opts)
    removed = np.asarray(removed, int).ravel()
    return {'ic': np.setdiff1d(np.arange(A.shape[0] + removed.size), removed),
            'removed_ics': removed, 'maps': maps * sgn[None, :], 'polarity': sgn,
            'chanlocs': [_as_list(HEPwide['chanlocs'])[i] for i in ch_idx], 'iclabel': probs,
            'iclabel_classes': ['Brain', 'Muscle', 'Eye', 'Heart', 'Line Noise', 'Channel Noise', 'Other'],
            'hep': tf['hep'], 'hep_times': tf['hep_times'],
            'tf': {k: v for k, v in tf.items() if k != 'hep'}, 'surrogate': surr}


# ---------------------------------------------------------------- PPG shift
def ppg_transit_shift(params, CARDIO, X, fs, Rpeaks):
    """Shift PPG beats back to the heartbeats by the pulse arrival time, only
    when chosen, as brainbeats_process.m (main): 'ppg_transit'
      'off'     - (default) no shift: the HEP is locked to the pulses (warning);
                  with params['analysis'] 'coupling', the default is 'default'
      'auto'    - estimated from the first ECG/EKG channel of CARDIO (stops
                  without one);
      a label   - estimated from that channel of CARDIO (stops if missing);
      a number  - that delay (ms);
      'default' - default_pat: 113 ms to the pulse onsets, 252 ms to the
                  upslopes, 407 ms to the systolic peaks
                  (params['ppg_detect_mode']), the medians of the ds003838
                  recordings at the finger (warning for the HEP);
      'eeg'     - estimated from the cardiac field artifact of the EEG X (stops
                  when the artifact is not clear enough).
    The ECG is resampled to fs when CARDIO['srate'] differs. Rpeaks: 0-based
    PPG beat samples. Returns (Rpeaks shifted, info); info is empty with
    'off', and holds the shift in samples ('shift') when applied. A NaN
    estimate from the ECG (no beat paired) leaves the beats unshifted, as
    MATLAB."""
    import numbers
    from .default_pat import default_pat
    coup = str(params.get('analysis')).lower() == 'coupling'
    val = params.get('ppg_transit')
    if val is None or (isinstance(val, str) and not val):
        val = 'default' if coup else 'off'
    Rpeaks = np.asarray(Rpeaks, float)
    pat_def, default = default_pat(params.get('ppg_detect_mode'))
    choices = ("set 'ppg_transit' to the delay in ms (e.g. measured with an ECG on the same "
               f"device and sensor site), or to 'default' for {pat_def:.0f} ms "
               f"({default['source']}).")
    if isinstance(val, numbers.Real) and not isinstance(val, bool):
        pat, info = float(val), {'median': float(val), 'method': 'user'}
    else:
        mode = str(val).lower()
        if mode == 'off' and coup:
            warnings.warn('Coupling on the PPG pulses, which follow the heartbeats by ~110 ms (onsets) '
                          'to ~410 ms (systolic peaks): lags read as EEG-first by that delay.')
            return Rpeaks, {}
        if mode == 'off':
            warnings.warn('HEP time-locked to the PPG pulses, which follow the heartbeats by '
                          '~110 ms (onsets) to ~410 ms (systolic peaks) at the finger (pulse '
                          "arrival time): 'ppg_transit' is 'off' (the default). To time-lock it "
                          "to the heartbeats, set 'ppg_transit' to 'auto' (measured from an ECG "
                          f"channel), a delay in ms, 'default' ({pat_def:.0f} ms here) or 'eeg'.")
            return Rpeaks, {}
        if mode == 'default':
            pat = pat_def
            info = {k: v for k, v in default.items() if k != 'note'}
            if coup:      # a constant shift of the slow series: an error of tens of ms barely matters
                print('Coupling: ' + default['note'])
            else:
                warnings.warn('Default pulse arrival time: ' + default['note'])
            mode = None
        ecg = None
        if mode not in (None, 'eeg'):
            labels = _labels(CARDIO)
            if mode == 'auto':
                idx = [i for i, lab in enumerate(labels)
                       if 'ecg' in lab.lower() or 'ekg' in lab.lower()]
                if not idx:
                    raise ValueError(
                        "No ECG channel to measure the PPG pulse arrival time ('ppg_transit' "
                        f"'auto'): {choices} 'eeg' estimates it from the cardiac field artifact "
                        "of the EEG (check it), and 'off' keeps the pulse times.")
            else:
                idx = [i for i, lab in enumerate(labels) if lab.lower() == mode]
                if not idx:
                    raise ValueError(f"ECG channel '{val}' ('ppg_transit') not found.")
            ecg = np.asarray(CARDIO['data'], float)[idx[0]]
            label = labels[idx[0]]
            ecg_fs = float(CARDIO.get('srate', fs) or fs)
        if ecg is not None:
            if ecg_fs != fs:
                from fractions import Fraction
                from scipy.signal import resample_poly
                q = Fraction(fs / ecg_fs).limit_denominator(1000)
                ecg = resample_poly(ecg, q.numerator, q.denominator)
            from .get_rr import get_rr
            from .estimate_pat import estimate_pat
            ecg_params = dict(params)
            ecg_params.update(fs=fs, heart_signal='ecg')
            print(f'Estimating the PPG pulse arrival time from ECG channel {label}...')
            r_ecg = get_rr(ecg, np.arange(ecg.size) / fs * 1000.0, ecg_params)[2]
            pat, _, info = estimate_pat(r_ecg, Rpeaks, fs)
            info['method'] = f'estimated from ECG channel {label}'
        elif mode == 'eeg':
            from .estimate_pat_eeg import estimate_pat_eeg
            pat, info = estimate_pat_eeg(X, fs, Rpeaks + 1)            # 1-based inside (v1.6 port)
            info['method'] = 'estimated from the EEG cardiac field artifact'
            if np.isnan(pat):
                raise ValueError(
                    'The cardiac field artifact of the EEG is not clear enough to estimate '
                    f"the PPG pulse arrival time (peak/median GFP = {info.get('ratio', np.nan):.1f}, "
                    f'2 needed): {choices}')
            warnings.warn(f'Pulse arrival time from the EEG cardiac field artifact: {pat:.0f} ms '
                          f"(peak/median GFP {info.get('ratio', np.nan):.1f}). This estimate was "
                          'wrong on 1 of 6 test subjects.')
    if not np.isnan(pat):
        shift = float(matlab_round(pat / 1000.0 * fs))                # halves away from 0
        Rpeaks = Rpeaks - shift
        Rpeaks = Rpeaks[Rpeaks >= 0]
        info['shift'] = shift
        print(f'PPG beats shifted by -{pat:.0f} ms to estimate the heartbeat times '
              f"({info.get('method', 'user')}).")
    return Rpeaks, info


def pop_run_hep(EEG, **options):
    """brainbeats_process(EEG, 'analysis','hep', ...) for an EEGLAB dataset
    (dict, as eegprep's pop_loadset gives) holding the EEG and the heart
    channel(s): the heart channels (options['heart_channels'], default the
    first ECG/EKG channel, or PPG with heart_signal='ppg') go through
    process_heart (beats, signal quality, RR cleaning); every channel whose
    label contains ECG, EKG or PPG is taken out of the EEG and kept for the
    pulse arrival time of a PPG ('ppg_transit' 'auto'); with clean_eeg (the
    default), the EEG is filtered, re-referenced to the average and its bad
    channels removed (clean_eeg_continuous, clean_eeg.m step 0); then run_hep,
    with the detected beats. Options: those of run_hep and process_heart
    (MATLAB names). Returns the HEP dataset; HEP['brainbeats']['heart'] holds
    the output of process_heart."""
    from .process_heart import process_heart
    params = dict(options)
    params.setdefault('heart_signal', 'ecg')
    params['analysis'] = 'hep'
    kind = str(params['heart_signal']).lower()
    labels = _labels(EEG)
    want = [str(w) for w in _as_list(params.get('heart_channels'))]
    if not want:
        names = ('PPG',) if kind == 'ppg' else ('ECG', 'EKG')
        want = [lab for lab in labels if lab.upper() in names][:1]
    missing = [w for w in want if w not in labels]
    if not want or missing:
        raise ValueError(f"Heart channel(s) not found: {' '.join(missing) or kind.upper()} "
                         "('heart_channels').")
    params['heart_channels'] = want
    cardio = [lab for lab in labels if lab in want
              or any(k in lab.upper() for k in ('ECG', 'EKG', 'PPG'))]
    CARDIO, E = _split_channels(EEG, cardio)
    fs = float(EEG['srate'])
    hrows = [_labels(CARDIO).index(w) for w in want]
    heart = process_heart(np.asarray(CARDIO['data'], float)[hrows], want, fs, params)
    params['detected_beats'] = heart['detected_beats']
    params.setdefault('clean_eeg', True)
    removed = None
    if params['clean_eeg']:
        from .clean_eeg import clean_eeg_continuous
        E, removed = clean_eeg_continuous(E, params)
    HEP = run_hep(E, CARDIO, params, heart['hep_beats'])
    HEP['brainbeats']['heart'] = heart
    if removed is not None:
        HEP['brainbeats'].setdefault('preprocessings', {})['removed_eeg_channels'] = removed
    return HEP


def _split_channels(EEG, names):
    """(dataset of the channels `names`, dataset of the others), with eegprep's
    pop_select when installed (it keeps an ICA of the remaining channels)."""
    try:
        import eegprep
    except ImportError:
        eegprep = None
    if eegprep is not None:
        return eegprep.pop_select(EEG, channel=list(names)), eegprep.pop_select(EEG, nochannel=list(names))
    labels = _labels(EEG)
    out = []
    for keep in ([i for i, lab in enumerate(labels) if lab in names],
                 [i for i, lab in enumerate(labels) if lab not in names]):
        D = {k: v for k, v in EEG.items() if not k.startswith('ica')}
        D['data'] = np.asarray(EEG['data'])[keep]
        D['chanlocs'] = [_as_list(EEG['chanlocs'])[i] for i in keep]
        D['nbchan'] = len(keep)
        out.append(D)
    return out[0], out[1]


# ----------------------------------------------------------------- helpers
def _as_list(v):
    if v is None:
        return []
    if isinstance(v, dict):
        return [v]
    if isinstance(v, str):
        return [v]
    return list(np.asarray(v, dtype=object).ravel()) if isinstance(v, np.ndarray) else list(v)


def _labels(D):
    if D is None or 'chanlocs' not in D:
        return []
    return [str(c['labels']) for c in _as_list(D['chanlocs'])]


def _ref_text(ref):
    if ref is None:
        return ''
    if isinstance(ref, (list, tuple, np.ndarray)):
        return ' '.join(str(r) for r in np.ravel(ref))
    return str(ref)


def _nanmedian(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return median(x) if x.size else float('nan')


def _has_ica(D):
    w = D.get('icaweights')
    return w is not None and np.size(w) > 0


def _ica_checkset(D):
    """The ICA fields as eeg_checkset leaves them (run_HEP's pop_epoch calls
    it): icachansind 0-based (eegprep; a 1-based full set, 1..nbchan, is
    converted) and, when icawinv is the pseudo-inverse of icaweights *
    icasphere, the components scaled to RMS microvolt (icaweights times the
    RMS of each icawinv column, icawinv recomputed). Changes D in place."""
    if not _has_ica(D):
        return D
    W = np.atleast_2d(np.asarray(D['icaweights'], float))
    sph = np.atleast_2d(np.asarray(D['icasphere'], float))
    ch = np.asarray(D.get('icachansind', np.arange(W.shape[1])), int).ravel()
    n_chan = np.asarray(D['data']).shape[0]
    if ch.size and ch.min() >= 1 and ch.max() == n_chan:
        ch = ch - 1                                          # stored 1-based (EEGLAB)
    D['icachansind'] = ch
    winv = D.get('icawinv')
    if winv is None or np.size(winv) == 0:
        D['icawinv'] = np.linalg.pinv(W @ sph)
    else:
        winv = np.atleast_2d(np.asarray(winv, float))
        if np.mean(np.abs(np.linalg.pinv(W @ sph) - winv)) < 1e-4:
            scaling = np.sqrt(np.mean(winv ** 2, axis=0))
            W = W * scaling[:, None]
            winv = np.linalg.pinv(W @ sph)
        D['icaweights'], D['icawinv'] = W, winv
    D['icasphere'] = sph
    return D


def _wide_dataset(EEG, W):
    """The padded epochs as an EEGLAB dataset dict (for eegprep)."""
    D = {k: v for k, v in EEG.items() if k not in ('data', 'event', 'epoch', 'icaact', 'brainbeats')}
    D['etc'] = dict(EEG.get('etc') or {})           # eegprep's ICLabel writes there
    D.update(data=W['data'], pnts=W['data'].shape[1], trials=W['data'].shape[2],
             nbchan=W['data'].shape[0], xmin=W['xmin'], xmax=W['xmax'], times=W['times'],
             srate=EEG['srate'])
    D['event'] = [{'type': 'R-peak', 'latency': float(-W['xmin'] * EEG['srate'] + 1 + D['pnts'] * e),
                   'duration': 0.0, 'epoch': e + 1, 'beat': int(b)}
                  for e, b in enumerate(W['beats'])]
    D['epoch'] = [{'event': e + 1, 'eventlatency': 0.0, 'eventtype': 'R-peak'}
                  for e in range(D['trials'])]
    return D


def _hep_dataset(EEG, data, times, Cr, fs, beat_idx):
    """The HEP epochs as an EEGLAB dataset dict: one R-peak event per epoch
    (field 'beat': 0-based heartbeat number)."""
    H = {k: v for k, v in EEG.items() if k not in ('data', 'event', 'epoch', 'icaact')}
    n = data.shape[2]
    H.update(data=data, nbchan=data.shape[0], pnts=data.shape[1], trials=n, srate=fs,
             xmin=Cr['xmin'], xmax=Cr['xmax'], times=times,
             event=[{'type': 'R-peak', 'latency': float(-Cr['xmin'] * fs + 1 + data.shape[1] * e),
                     'duration': 0.0, 'epoch': e + 1, 'beat': int(b)} for e, b in enumerate(beat_idx)],
             epoch=[{'event': e + 1, 'eventlatency': 0.0, 'eventtype': 'R-peak'} for e in range(n)],
             chanlocs=list(_as_list(EEG.get('chanlocs'))))
    H['brainbeats'] = copy.deepcopy(EEG.get('brainbeats') or {})
    return H


def _filter_heart(CARDIO, params):
    """Heart channel(s) filtered like the EEG (pop_eegfiltnew; a 0.5-Hz
    high-pass when the EEG is not cleaned)."""
    import eegprep
    causal = str(params.get('filttype', '')).lower() == 'causal'
    C = dict(CARDIO)
    C['data'] = np.asarray(C['data'], float)
    if params.get('clean_eeg'):
        out = eegprep.pop_eegfiltnew(C, locutoff=params['highpass'], hicutoff=params['lowpass'],
                                     minphase=causal)
    else:
        out = eegprep.pop_eegfiltnew(C, locutoff=0.5, minphase=causal)
    out = out[0] if isinstance(out, tuple) else out
    return np.atleast_2d(np.asarray(out['data'], float))


def _run_ica(HEPwide, params):
    """No cleaning: ICA (Picard, eegprep) for the IC-level analysis only."""
    import eegprep
    data = np.asarray(HEPwide['data'], float)
    flat = data.reshape(data.shape[0], -1)
    s = np.linalg.svd(flat - flat.mean(axis=1, keepdims=True), compute_uv=False)
    rank = int((s > s[0] * data.shape[0] * np.finfo(np.float32).eps).sum())
    out = eegprep.pop_runica(dict(HEPwide), icatype='picard', maxiter=400, mode='standard', pca=rank)
    out = out[0] if isinstance(out, tuple) else out
    for f in ('icaweights', 'icasphere', 'icawinv', 'icachansind'):
        HEPwide[f] = out[f]
    return HEPwide


def _clean_eeg_epochs(HEPwide, params, fs):
    """Bad epochs (find_badTrials), ICA (1-Hz high-passed copy when the data
    were high-passed below 1 Hz), ICLabel and removal of the artifact
    components, with eegprep. Returns (HEPwide, removed epochs (0-based),
    removed components (0-based))."""
    import eegprep
    hp = params.get('highpass', 0.5)
    icamethod = params.get('icamethod', 2)
    bad = _find_bad_trials(HEPwide, params.get('detectMethod', 'grubbs'))
    if bad.size:
        out = eegprep.pop_rejepoch(dict(HEPwide), bad + 1, 0)
        HEPwide = out[0] if isinstance(out, tuple) else out
    print(f'find_badTrials: {bad.size} bad epochs removed.')
    if not _has_ica(HEPwide):
        src = HEPwide
        if hp is not None and hp < 1:
            out = eegprep.pop_eegfiltnew(dict(HEPwide), locutoff=1.0,
                                         minphase=params.get('filttype') == 'causal')
            src = out[0] if isinstance(out, tuple) else out
            print('ICA fitted on a 1-Hz high-passed copy of the data.')
        data = np.asarray(src['data'], float)
        flat = data.reshape(data.shape[0], -1)
        s = np.linalg.svd(flat - flat.mean(axis=1, keepdims=True), compute_uv=False)
        rank = int((s > s[0] * data.shape[0] * np.finfo(np.float32).eps).sum())
        if icamethod == 1:
            kw = dict(icatype='picard', maxiter=400, mode='standard', pca=rank)
        elif icamethod == 2:
            kw = dict(icatype='runica', extended=1, pca=rank)
        else:
            kw = dict(icatype='runica', extended=1, pca=rank, lrate=1e-5, maxsteps=2000)
        ica = eegprep.pop_runica(dict(src), **kw)
        ica = ica[0] if isinstance(ica, tuple) else ica
        for f in ('icaweights', 'icasphere', 'icawinv', 'icachansind'):
            HEPwide[f] = ica[f]
        HEPwide = eegprep.eeg_checkset(HEPwide)
    out = eegprep.pop_iclabel(dict(HEPwide), 'default')
    HEPwide = out[0] if isinstance(out, tuple) else out
    conf = params.get('conf_thresh', 0.75)
    if str(params.get('heart_removal', 'none')).lower() != 'ica':
        conf = np.nan          # heart components kept: the cardiac field is handled otherwise
    thr = np.array([[np.nan, np.nan], [0.99, 1.], [0.9, 1.], [conf, 1.],
                    [0.99, 1.], [0.99, 1.], [np.nan, np.nan]])
    out = eegprep.pop_icflag(dict(HEPwide), thr)
    HEPwide = out[0] if isinstance(out, tuple) else out
    bad_comp = np.flatnonzero(np.asarray(HEPwide['reject']['gcompreject']))
    if bad_comp.size:
        print(f'Removing {bad_comp.size} bad component(s).')
        out = eegprep.pop_subcomp(dict(HEPwide), (bad_comp + 1).tolist(), 0)
        HEPwide = out[0] if isinstance(out, tuple) else out
    return HEPwide, bad, bad_comp


def _find_bad_trials(EEG, method='grubbs'):
    """find_badTrials.m: amplitude (RMS over channels of per-channel RMS) and
    high-frequency noise (RMS of the MAD of the data minus its 45-Hz
    low-passed version) outliers (Grubbs). Returns 0-based epochs."""
    from scipy.signal import filtfilt, firwin
    data = np.asarray(EEG['data'], float)
    n_trials = data.shape[2]
    b = firwin(101, 45.0 / (EEG['srate'] / 2.0), pass_zero=True)
    sig_amp = np.empty(n_trials)
    sig_snr = np.empty(n_trials)
    for i in range(n_trials):
        ep = data[:, :, i]
        sig_amp[i] = np.sqrt((np.sqrt((ep ** 2).mean(axis=1)) ** 2).mean())
        lp = filtfilt(b, 1.0, ep, axis=1, padlen=min(3 * (b.size - 1), ep.shape[1] - 1))
        sig_snr[i] = np.sqrt((np.abs(ep - lp).mean(axis=1) ** 2).mean())
    bad = grubbs_outliers(sig_amp, 0.05) | grubbs_outliers(sig_snr, 0.05)
    return np.flatnonzero(bad)


def _save(HEP, EEG, roi, do_cfa):
    """<name>_HEP.set (eegprep, with the brainbeats struct re-attached),
    <name>_HEP_beats.csv and <name>_HEP_CFA.txt next to the input file."""
    import eegprep
    import scipy.io as sio
    fdir = EEG.get('filepath') or '.'
    fname = str(EEG.get('filename') or 'dataset.set')
    newname = os.path.join(fdir, fname[:-4] + '_HEP.set')
    base = newname[:-4]
    try:
        P = HEP['brainbeats']['prestim']
        sfx = '_uV' if P['unit'] == 'uV' else '_uVcm2'
        cols = {'heartbeat': np.arange(1, HEP['trials'] + 1), 'time_s': P['beat_time'],
                'ibi_ms': P['ibi'], 'baseline_roi' + sfx: P['baseline'][roi].mean(axis=0)}
        if 'power' in P:
            for b, name in enumerate(P['bands']):
                cols[f'{name}_roi{sfx}_sq'] = P['power'][roi, b, :].mean(axis=0)
        with open(base + '_beats.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(list(cols))
            for row in zip(*cols.values()):
                w.writerow([f'{v:.15g}' for v in row])
    except Exception as exc:
        warnings.warn(f'Heartbeat table not saved: {exc}')
    if do_cfa and 'cfa' in HEP['brainbeats']:
        with open(base + '_CFA.txt', 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(HEP['brainbeats']['cfa']['notes']) + '\n')
    eegprep.pop_saveset(HEP, newname)
    try:                                   # eegprep drops custom fields: re-attach brainbeats
        def _safe(o):
            if o is None:
                return np.zeros(0)
            if isinstance(o, dict):
                return {str(k): _safe(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return np.asarray([_safe(v) for v in o], dtype=object)
            return o
        with open(newname, 'rb') as fh:
            hdr = sio.loadmat(fh, struct_as_record=True, squeeze_me=False)
        hdr = {k: v for k, v in hdr.items() if not k.startswith('__')}
        hdr['brainbeats'] = _safe(HEP['brainbeats'])
        with open(newname, 'wb') as fh:
            sio.savemat(fh, hdr, oned_as='row')
    except Exception as exc:
        warnings.warn(f'Could not attach the brainbeats struct to the saved file ({exc}).')
