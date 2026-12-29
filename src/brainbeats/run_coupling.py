"""run_coupling - Brain-heart coupling driver (brainbeats_process mode 3).

Python port of the 'coupling' branch of brainbeats_process.m: series of EEG band
power, heart period and respiration (get_coupling_series), direction by Granger
causality (compute_coupling), strength by comodulation coherence (compute_comod),
and the interpretation in sentences (report_coupling).

    pop_run_coupling   from an EEGLAB dataset (dict) holding the EEG and the heart
                       channel(s)
    run_coupling       from arrays (EEG, heartbeats)

Not ported: the second step of clean_eeg (ASR, ICA, ICLabel: clean the artifacts
before; removed samples can be given as NaN), the figures, the interactive page
and the saved .mat file.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import warnings

import numpy as np

from .compute_comod import compute_comod
from .compute_coupling import compute_coupling
from .get_coupling_series import BANDS, get_coupling_series
from .get_rr import get_rr
from .matlab_utils import matlab_round
from .report_coupling import report_coupling

__all__ = ['run_coupling', 'pop_run_coupling']

DEFAULTS = dict(coupling_resp='auto', coupling_regions='auto', coupling_bands=BANDS, coupling_cfa='evoked',
                coupling_grid='beat', coupling_fs=2, coupling_window=300, coupling_maxlag=5,
                coupling_nboot=200, coupling_vascular=(), coupling_ppg='auto', coupling_comod=True,
                coupling_comod_nnull=500, coupling_comod_seglen='auto')
_AUX = ('ecg', 'ekg', 'ppg', 'aux', 'gsr', 'eda', 'eog', 'emg')


def run_coupling(X, fs, beats=None, NN_t=None, NN=None, chanlocs=None, resp=None, ppg=None, ecg=None,
                 synthetic=None, heart_signal='ecg', band_names=None, verbose=True, ppg_shift=None, **options):
    """Brain-heart coupling from arrays.

    X          (channels, samples) EEG (uV), filtered and cleaned; NaN where samples
               were removed
    fs         sampling rate (Hz)
    beats      sample indices of the heartbeats (0-based; real beats only); without
               NN, the intervals between them are taken as clean
    NN_t, NN   times (s) of the beats closing the NN intervals, and intervals (s)
    chanlocs   list of dicts: 'labels', 'theta', 'radius' (EEGLAB); None: one region
               with all channels
    resp       respiration: an array (a respiration channel, one value per sample),
               or the dict(s) of get_coupling_series; None: none
    ppg        PPG pulses (get_coupling_series: onsets, raw, sig, window)
    ecg        ECG channel (samples), for the reference of the comodulation coherence
    synthetic  per NN interval: synthetic beats inserted by clean_rr
    heart_signal  'ecg', 'ppg' or 'rr': a PPG's beats follow the QRS
    ppg_shift  pulse arrival time (s) already taken off beats and NN_t (PPG); None:
               the beats are the pulses, so the lags read as EEG-first by that delay
    options    brainbeats_process' names: coupling_regions, coupling_bands,
               coupling_cfa, coupling_grid, coupling_fs, coupling_window,
               coupling_maxlag, coupling_nboot, coupling_vascular, coupling_comod,
               coupling_comod_nnull, coupling_comod_seglen

    Returns the fields of EEG.brainbeats.coupling in MATLAB, as a dict: those of
    compute_coupling (table, freqs, spectra, models, windows, warnings, ...),
    series (get_coupling_series), comod (compute_comod, with chanlocs) and report
    (sentences). Tables are lists of dicts: pandas.DataFrame(out['table'])."""
    p = coupling_params(options)
    X = np.atleast_2d(np.asarray(X, float))
    fs = float(fs)
    if NN is None:
        if beats is None:
            raise ValueError('run_coupling: give the heartbeats (beats), or NN and NN_t.')
        b = np.asarray(beats, float).ravel()
        NN, NN_t = np.diff(b) / fs, b[1:] / fs
    if beats is None:
        beats = matlab_round(np.asarray(NN_t, float) * fs)
        if synthetic is not None:
            beats = beats[~np.asarray(synthetic, bool)]
    if resp is None:
        resp = []
    elif isinstance(resp, dict):
        resp = [resp]
    elif not (isinstance(resp, (list, tuple)) and resp and isinstance(resp[0], dict)):
        resp = [{'source': 'channel', 'signal': np.asarray(resp, float).ravel()}]
    bands = np.atleast_2d(np.asarray(p['coupling_bands'], float))
    band_names = list(band_names) if band_names is not None else band_labels(bands)
    sopt = dict(grid=p['coupling_grid'], fs_out=p['coupling_fs'], bands=bands, band_names=band_names,
                regions='all' if chanlocs is None and p['coupling_regions'] == 'auto' else p['coupling_regions'],
                cfa=p['coupling_cfa'], ppg=ppg, vascular=p['coupling_vascular'],
                # pulse beats not shifted back follow the QRS by 0.1-0.4 s
                cfa_window=(-0.6, 0.6) if str(heart_signal).lower() == 'ppg' and ppg_shift is None else (-0.3, 0.7))
    S, Xc = get_coupling_series(X, fs, chanlocs, beats, NN_t, NN, resp, sopt, broadband=True)
    out = compute_coupling(S, dict(window=p['coupling_window'], maxlag=p['coupling_maxlag'],
                                   nboot=p['coupling_nboot']))          # direction: Granger causality
    out['series'] = S

    # Strength: comodulation coherence of each channel's EEG envelopes with the
    # heart period, given respiration (respiration channel: the signal, breath
    # amplitude and rate; otherwise the derived proxies)
    if p['coupling_comod']:
        if verbose:
            print('Computing brain-heart comodulation coherence...')
        chan = [r for r in resp if str(r.get('source')).lower() == 'channel']
        cr = {}
        if chan:
            cr = {'signal': chan[0]['signal']}
        elif S['resp'] is not None:
            cr = {'series': S['resp'], 't': S['t'], 'names': S['resp_source'].split('+')}
        mopt = dict(regions=S['regions'], bands=bands, band_names=band_names, synthetic=synthetic,
                    nnull=p['coupling_comod_nnull'], seglen=p['coupling_comod_seglen'], ecg=ecg)
        try:
            out['comod'] = compute_comod(Xc, fs, NN_t, NN, cr, mopt)
            out['comod']['chanlocs'] = None if chanlocs is None else list(chanlocs)
            out['warnings'] = out['warnings'] + out['comod']['warnings']
        except ValueError as err:            # e.g. too little clean data: keep the Granger results
            out['warnings'] = out['warnings'] + [f'Comodulation coherence not computed: {err}']
            warnings.warn(out['warnings'][-1])
    out['report'] = report_coupling(out, S, verbose)
    return out


def pop_run_coupling(EEG, heart_signal='ecg', heart_channels=None, beat_latencies=None, clean_eeg=False,
                     verbose=True, **options):
    """brainbeats_process(EEG, 'analysis','coupling', ...) for an EEGLAB dataset
    (dict, as eegprep's pop_loadset gives) holding the EEG and the heart channel(s).

    heart_signal    'ecg', 'ppg', or 'rr' with beat_latencies (s)
    heart_channels  label(s) of the heart channel(s) (default: the first ECG/EKG, or
                    PPG, channel); beats, signal quality and RR cleaning by
                    process_heart (its options are accepted: ectopic_rule,
                    ecg_peakthresh, ...)
    clean_eeg       False (default): the EEG is taken as filtered and cleaned (NaN:
                    samples removed). True: filters, average reference and bad
                    channels (clean_eeg_continuous; MATLAB's ASR and ICA of this step
                    are not ported)
    coupling_resp   respiration: the label of a respiration channel, 'ecg' (derived
                    from the R-S amplitude of each QRS), 'ppg' (from the pulse foot
                    and amplitude), 'none', several of these in a list, or 'auto'
                    (default: a channel labelled resp/rsp/breath if any, else 'ecg'
                    with an ECG, else 'ppg' with a PPG)
    coupling_vascular  'pat' (pulse arrival time; ECG + PPG), 'pamp' (pulse
                    amplitude) or both: PPG series modelled with the heart period
    coupling_ppg    label of the PPG channel used next to an ECG (default 'auto')
    ppg_detect_mode  PPG beat times: 'upslope' (default: steepest point of each
                    pulse's rise), 'valleys' (onsets) or 'peaks' (get_rr)
    ppg_transit     PPG: pulse arrival time taken off the beats, so that the beat grid
                    sits on the heartbeats (ppg_transit_shift): 'default' (default:
                    252 ms for the upslopes, 113 for the onsets, 407 for the peaks),
                    'auto' (measured on an ECG channel of the file) or its label, a
                    delay in ms, 'eeg' or 'off'
    and the other coupling_* options of run_coupling.

    Returns the coupling dict (see run_coupling), also stored in
    EEG['brainbeats']['coupling']; the heart outputs go to
    EEG['brainbeats']['preprocessings']."""
    p = coupling_params(options)
    kind = str(heart_signal).lower()
    if kind not in ('ecg', 'ppg', 'rr'):
        raise ValueError("pop_run_coupling: 'heart_signal' must be 'ecg', 'ppg' or 'rr'.")
    fs = float(EEG['srate'])
    data = np.asarray(EEG['data'], float)
    if data.ndim != 2:
        raise ValueError('pop_run_coupling: the coupling analysis needs continuous data.')
    locs = list(np.asarray(EEG['chanlocs'], dtype=object).ravel())
    labels = [str(c['labels']) for c in locs]
    left = list(range(len(labels)))                       # channels not taken out of the EEG yet

    def take(i):
        left.remove(i)
        return data[i]

    def find(words):
        return [i for i in left if any(w in labels[i].lower() for w in words)]

    def named(label):
        return next((i for i in left if labels[i].lower() == str(label).lower()), None)

    # Heart channel(s)
    want = [] if heart_channels is None else [str(w) for w in np.atleast_1d(heart_channels)]
    if kind == 'rr':
        if beat_latencies is None:
            raise ValueError("pop_run_coupling: 'heart_signal' 'rr' needs 'beat_latencies' (s).")
        want = []
    elif not want:
        names = ('PPG',) if kind == 'ppg' else ('ECG', 'EKG')
        want = [lab for lab in labels if lab.upper() in names][:1]
        if not want:
            raise ValueError(f"Heart channel not found: {kind.upper()} ('heart_channels').")
    missing = [w for w in want if w not in labels]
    if missing:
        raise ValueError(f"Heart channel(s) not found: {' '.join(missing)} ('heart_channels').")
    cardio = np.array([take(labels.index(w)) for w in want]) if want else None

    # ECG channel measuring the pulse arrival time of a PPG ('ppg_transit')
    transit, ecg_ref = options.get('ppg_transit'), None
    if transit is not None and kind != 'ppg':
        raise ValueError("'ppg_transit' only applies to 'heart_signal' 'ppg'.")
    if isinstance(transit, str) and transit.lower() not in ('', 'off', 'default', 'eeg'):
        i = next(iter(find(('ecg', 'ekg'))), None) if transit.lower() == 'auto' else named(transit)
        if i is not None:                                 # missing: ppg_transit_shift stops
            ecg_ref = {'chanlocs': [locs[i]], 'data': take(i)[None], 'srate': fs}

    # Respiration channel, and PPG next to an ECG
    rc = p['coupling_resp']
    rc = [rc] if isinstance(rc, str) else [str(r) for r in rc]
    if [r.lower() for r in rc] == ['auto']:
        hit = find(('resp', 'rsp', 'breath'))
        rc = [labels[hit[0]]] if hit else [{'ecg': 'ecg', 'ppg': 'ppg', 'rr': 'none'}[kind]]
    if kind != 'ecg' and 'ecg' in [r.lower() for r in rc]:
        raise ValueError("'coupling_resp' 'ecg' needs an ECG ('heart_signal' 'ecg'): give a respiration channel, "
                         "'ppg' or 'none'.")
    sources, signals = [], []
    for r in rc:
        if r.lower() in ('ecg', 'ppg', 'none'):
            sources.append(r.lower())
            continue
        i = named(r)
        if i is None:
            raise ValueError(f"Respiration channel '{r}' ('coupling_resp') not found.")
        if verbose:
            print(f'Respiration channel: {labels[i]}')
        signals.append(take(i))
        sources.append('channel')
    ppg_raw = None
    if ('ppg' in sources or p['coupling_vascular']) and kind == 'ecg':
        hit = find(('ppg', 'pleth')) if p['coupling_ppg'].lower() == 'auto' else [named(p['coupling_ppg'])]
        if not hit or hit[0] is None:
            raise ValueError("No PPG channel found for 'coupling_resp' 'ppg' or 'coupling_vascular': set "
                             "'coupling_ppg' to its label.")
        if verbose:
            print(f'PPG channel for the coupling analysis: {labels[hit[0]]}')
        ppg_raw = take(hit[0])
    if 'pat' in p['coupling_vascular'] and kind != 'ecg':
        raise ValueError("'coupling_vascular' 'pat' (pulse arrival time) needs an ECG ('heart_signal' 'ecg') and "
                         'a PPG.')
    aux = find(_AUX)
    if aux:
        print('Removing channels that may not be EEG or ECG/PPG: ' + ' '.join(labels[i] for i in aux))
        left = [i for i in left if i not in aux]
    if not left:
        raise ValueError('pop_run_coupling: no EEG channel.')

    # Heartbeats
    from .process_heart import process_heart
    hp = {**options, 'heart_signal': kind, 'heart_channels': want, 'analysis': 'coupling'}
    if kind == 'rr':
        hp['beat_latencies'] = beat_latencies
    if kind == 'ppg' and not hp.get('ppg_detect_mode'):
        hp['ppg_detect_mode'] = 'upslope'
    heart = process_heart(data[:1] if cardio is None else cardio, want, fs, hp, verbose=verbose)
    beats = np.asarray(heart['hep_beats'], float).astype(int)

    # EEG: filters, reference and bad channels
    X, xlocs = data[left], [locs[i] for i in left]
    bb = EEG.setdefault('brainbeats', {})
    pre = bb.setdefault('preprocessings', {})
    pre.update(heart['preprocessings'])

    # PPG: beats shifted back to the heartbeats by the pulse arrival time
    NN_t, pulses, shift = heart['NN_t'], beats, None
    pre.pop('ppg_transit', None)                          # of an earlier run
    if kind == 'ppg':
        from .run_hep import ppg_transit_shift
        moved, info = ppg_transit_shift(hp, ecg_ref, X, fs, beats)
        if 'shift' in info:
            beats, shift = moved.astype(int), float(info.get('median', info.get('pat'))) / 1000
            NN_t = NN_t - shift
            pre['ppg_transit'] = info

    if clean_eeg:
        from .clean_eeg import clean_eeg_continuous
        warnings.warn("clean_eeg for the coupling analysis: filters, average reference and bad channels only; "
                      "MATLAB's ASR and ICA of this step are not ported (clean the artifacts before, e.g. with "
                      "eegprep's clean_artifacts).")
        E = {k: v for k, v in EEG.items() if not str(k).startswith('ica') and k != 'brainbeats'}
        E.update(data=X, chanlocs=xlocs, nbchan=len(left))
        E, pre['removed_eeg_channels'] = clean_eeg_continuous(E, {**options, 'analysis': 'coupling'}, verbose)
        X = np.asarray(E['data'], float)
        xlocs = list(np.asarray(E['chanlocs'], dtype=object).ravel())

    # PPG pulses: a PPG channel next to the ECG, or the heart signal itself
    ppg = None
    if ppg_raw is not None:
        _, _, onsets, sig, *_ = get_rr(ppg_raw, np.arange(ppg_raw.size) / fs * 1000,
                                       {'fs': fs, 'heart_signal': 'ppg'})
        ppg = {'onsets': onsets, 'raw': ppg_raw, 'sig': sig, 'window': (0.04, 0.5)}
    elif kind == 'ppg':
        raw, lo, hi = cardio[heart['channel']], -0.02, 0.05        # onset from the beat (s): the beat itself
        if str(hp['ppg_detect_mode']).lower() == 'upslope':
            # Pulse amplitude and baseline are measured from the onsets: those of
            # the clean beats, up to 0.3 s before each upslope
            on = get_rr(raw, np.arange(raw.size) / fs * 1000, {**hp, 'fs': fs, 'ppg_detect_mode': 'valleys'})[2]
            after = np.append(pulses, np.inf)[np.searchsorted(pulses, on)]
            pulses, lo, hi = on[after <= on + 0.3 * fs], -0.32, 0.02
        ppg = {'onsets': pulses, 'raw': raw, 'sig': heart['sig'], 'window': (lo + (shift or 0), hi + (shift or 0))}

    # Respiration: one or several proxies, all exogenous inputs
    resp = []
    for s in sources:
        if s == 'channel':                       # several channels: the last one, as in MATLAB
            resp.append({'source': 'channel', 'signal': signals[-1]})
        elif s == 'ecg':                         # R-S amplitude of each QRS
            sig, w = np.asarray(heart['sig'], float), int(matlab_round(0.06 * fs))
            resp.append({'source': 'ecg', 't': beats / fs,
                         'amp': np.array([sig[b] - sig[b:b + w + 1].min() for b in beats])})
        elif s == 'ppg':                         # pulse foot (intensity) and amplitude
            resp += [{'source': 'ppg_riiv'}, {'source': 'ppg_riav'}]

    syn = heart.get('idx_interp')
    if syn is not None and np.size(syn) != np.size(heart['NN']):
        syn = None
    if verbose:
        print('Computing brain-heart coupling...')
    out = run_coupling(X, fs, beats, NN_t, heart['NN'], xlocs, resp, ppg,
                       ecg=cardio[heart['channel']] if kind == 'ecg' else None,
                       synthetic=syn, heart_signal=kind, verbose=verbose, ppg_shift=shift,
                       **{k: v for k, v in options.items() if k in DEFAULTS})
    bb['coupling'] = out
    return out


# ------------------------------------------------------------------ helpers
def coupling_params(options):
    """The coupling_* options with their defaults, checked (getparams_cmd.m)."""
    unknown = [k for k in options if k.startswith('coupling_') and k not in DEFAULTS]
    if unknown:
        raise ValueError(f"Unknown option(s): {', '.join(unknown)}.")
    p = {k: options.get(k) if options.get(k) is not None else v for k, v in DEFAULTS.items()}
    v = p['coupling_vascular']
    p['coupling_vascular'] = [str(s).lower() for s in ([v] if isinstance(v, str) else v) if s]
    if not set(p['coupling_vascular']) <= {'pat', 'pamp'}:
        raise ValueError("'coupling_vascular' must be (), 'pat' (pulse arrival time, ECG + PPG), 'pamp' (pulse "
                         "amplitude) or both.")
    b = np.asarray(p['coupling_bands'], float)
    if b.ndim != 2 or b.shape[1] != 2 or np.any(np.diff(b, axis=1) <= 0):
        raise ValueError("'coupling_bands' must be an n x 2 array of band limits in Hz.")
    for k, ok in (('coupling_grid', ('beat', 'uniform')), ('coupling_cfa', ('evoked', 'ssp', 'both', 'none'))):
        p[k] = str(p[k]).lower()
        if p[k] not in ok:
            raise ValueError(f"'{k}' must be one of {', '.join(ok)}.")
    if isinstance(p['coupling_regions'], str):
        p['coupling_regions'] = p['coupling_regions'].lower()
        if p['coupling_regions'] not in ('auto', 'all', 'channels'):
            raise ValueError("'coupling_regions' must be 'auto', 'all', 'channels' or {name: labels, ...}.")
    for k in ('coupling_fs', 'coupling_window', 'coupling_maxlag'):
        if not np.isscalar(p[k]) or not np.isfinite(p[k]) or p[k] <= 0:
            raise ValueError(f"'{k}' must be a positive number.")
    if not np.isfinite(p['coupling_nboot']) or p['coupling_nboot'] < 0 or p['coupling_nboot'] != round(p['coupling_nboot']):
        raise ValueError("'coupling_nboot' must be the number of bootstrap samples (0 for F-tests only).")
    if (not np.isfinite(p['coupling_comod_nnull']) or p['coupling_comod_nnull'] < 20
            or p['coupling_comod_nnull'] != round(p['coupling_comod_nnull'])):
        raise ValueError("'coupling_comod_nnull' must be the number of circular shifts (at least 20).")
    s = p['coupling_comod_seglen']
    if not (s.lower() == 'auto' if isinstance(s, str) else s >= 20):
        raise ValueError("'coupling_comod_seglen' must be 'auto' or a segment length in s (at least 20).")
    return p


def band_labels(bands):
    """Names of the EEG bands (band_labels of brainbeats_process.m)."""
    std5 = {(1, 4): 'delta', (4, 8): 'theta', (8, 13): 'alpha', (13, 30): 'beta', (30, 40): 'gamma'}
    return [std5.get((lo, hi), f'{lo:g}-{hi:g}Hz') for lo, hi in np.asarray(bands, float).tolist()]
