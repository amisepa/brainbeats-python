"""run_features - HRV + EEG features mode driver (BrainBeats mode 2/3).

Mirrors the brainbeats_process.m features branch: given raw signals (ECG
for HRV, EEG for the EEG features), clean the NN series and compute the
HRV/EEG features, then optionally gather them into tables. Also exposes
the pop_ function expected by the eegprep-style plugin shell.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-10.
"""
from __future__ import annotations

import numpy as np

from .get_eeg_features import get_eeg_features
from .get_hrv_features import get_hrv_features
from .mlmath import round_dec

__all__ = ['run_features', 'pop_run_features']


def run_features(ECG=None, EEG=None, NN=None, NN_times=None, params=None):
    """Compute HRV and/or EEG features.

    ECG: (n_channels x n) heart signal(s), ECG or PPG ('heart_signal',
         default 'ecg'): beats, SQI and RR cleaning as brainbeats_process
         (process_heart; the channel with the fewest abnormal beats is kept).
         PPG beats are timed at the steepest point of each pulse's rise
         unless 'ppg_detect_mode' is set (get_rr).
    NN/NN_times: NN intervals and their times (s) instead, taken as clean
         (as 'heart_signal' 'rr' in MATLAB: no cleaning).
    EEG: (nEEG x n) data uV; params: dict with keys:
      fs (REQUIRED), chanlocs (for EEG asymmetry), hrv_time, hrv_frequency,
      hrv_nonlinear, hrv_spec ('LombScargle_norm'/'LombScargle'/'welch'/
      'fft'), hrv_norm, hrv_overlap, eeg_time, eeg_frequency, eeg_nonlinear,
      eeg_frange, eeg_wintype, eeg_winlen, eeg_winoverlap, eeg_freqbounds
      ('conventional'/'individualized'), eeg_norm, asy_norm.
    Returns (Features, params): Features = {'HRV':..., 'EEG':...} with only
    the requested domains present.
    """
    params = dict(params) if params else {}
    from_beats = str(params.get('heart_signal', '')).lower() == 'rr'
    if ECG is None and NN is None and EEG is None and not from_beats:
        raise ValueError("run_features: provide ECG/NN and/or EEG signals, or "
                         "'heart_signal' 'rr' with 'beat_latencies'.")

    Features = {}
    if (params.get('hrv_time') or params.get('hrv_frequency')
            or params.get('hrv_nonlinear')):
        if NN is None:
            hp = dict(params)
            hp.setdefault('heart_signal', 'ecg')
            from_beats = str(hp['heart_signal']).lower() == 'rr'
            if str(hp['heart_signal']).lower() == 'ppg' and not hp.get('ppg_detect_mode'):
                hp['ppg_detect_mode'] = params['ppg_detect_mode'] = 'upslope'
            if ECG is None and not from_beats:
                raise ValueError('run_features: HRV needs a heart signal, NN input or '
                                 "'heart_signal' 'rr' with 'beat_latencies'.")
            fs = params.get('ecg_fs') or params.get('fs')
            if not fs:
                raise ValueError("run_features: params['fs'] is required.")
            from .process_heart import process_heart
            if ECG is not None:
                ECG = np.atleast_2d(np.asarray(ECG, float))
                labels = params.get('heart_channels')
                if labels is None or np.size(labels) != ECG.shape[0]:
                    labels = [f'heart{i + 1}' for i in range(ECG.shape[0])]
            else:
                labels = []
            heart = process_heart(ECG, list(np.atleast_1d(labels)), float(fs), hp)
            Features['heart'] = heart['preprocessings']
            NN, NN_times = heart['NN'], heart['NN_t']
            synthetic = heart.get('idx_interp')     # as brainbeats_process
        else:
            synthetic = None
        NN = np.asarray(NN, float).ravel()
        NN_times = np.asarray(NN_times, float).ravel()
        HRV, params = get_hrv_features(NN, NN_times, params, synthetic)
        if 'time' in HRV:       # as brainbeats_process: mean of 60 ./ NN (bpm)
            HRV['time']['heart_rate'] = round_dec(np.nanmean(60.0 / NN), 1)
        Features['HRV'] = HRV

    if params.get('eeg_time') or params.get('eeg_frequency') \
            or params.get('eeg_nonlinear'):
        if EEG is None:
            raise ValueError('run_features: EEG features need EEG input.')
        if not params.get('fs'):
            raise ValueError("run_features: params['fs'] is required.")
        EEGf, params = get_eeg_features(np.asarray(EEG, float), params)
        Features['EEG'] = EEGf

    return Features, params


def pop_run_features(EEG, *args, **kwargs):
    """eegprep-style entry: compute features on EEG.data / ECG channel and
    store them in EEG['brainbeats']['features'] (the channel locations of the
    EEG features in EEG['brainbeats']['eeg_chanlocs']). With clean_eeg=True
    (default False here), the EEG is first filtered, re-referenced and its bad
    channels removed (clean_eeg_continuous: clean_eeg.m step 0, without its
    ASR and ICA)."""
    opts = kwargs.get('options') or kwargs
    data = EEG['data']
    fs = float(EEG['srate'])
    params = {**opts, 'fs': fs} if isinstance(opts, dict) else {'fs': fs}
    ECG = None
    chanlocs = EEG.get('chanlocs')
    if chanlocs is not None:            # eegprep's pop_loadset gives an object array
        chanlocs = list(np.asarray(chanlocs, dtype=object).ravel())
    params.setdefault('chanlocs', chanlocs)
    # heart channel(s): 'heart_channels' if given, else the first ECG/EKG
    # (or PPG with 'heart_signal' 'ppg') channel
    labels = [str(c.get('labels', '')) if isinstance(c, dict) else ''
              for c in (chanlocs or [])]
    want = params.get('heart_channels')
    if want is None:
        names = ('PPG',) if str(params.get('heart_signal', 'ecg')).lower() == 'ppg' else ('ECG', 'EKG')
        want = [lab for lab in labels if lab.upper() in names][:1]
    want = [w for w in np.atleast_1d(want) if w in labels]
    if want:
        ECG = data[[labels.index(w) for w in want]]
        params['heart_channels'] = want
        keep = [i for i, lab in enumerate(labels) if lab not in want]
        data = data[keep]                 # the EEG features without the heart channels
        params['chanlocs'] = [chanlocs[i] for i in keep]
    if params.get('clean_eeg') and params.get('eeg', True) is not False:
        # clean_eeg.m step 0: filters, average reference, bad channels (not its
        # step 1 for the features, ASR and ICA)
        from .clean_eeg import clean_eeg_continuous
        import warnings
        warnings.warn("clean_eeg for the EEG features: filters, average reference and bad channels "
                      "only; MATLAB's ASR and ICA of this step are not ported (clean the artifacts "
                      "before, e.g. with eegprep's clean_artifacts).")
        E = {k: v for k, v in EEG.items() if not str(k).startswith('ica')}
        E.update(data=np.asarray(data), chanlocs=params['chanlocs'], nbchan=np.shape(data)[0])
        E, removed = clean_eeg_continuous(E, {**params, 'analysis': 'features'})
        data = np.asarray(E['data'], float)
        params['chanlocs'] = list(np.asarray(E['chanlocs'], dtype=object).ravel())
        params['removed_eeg_channels'] = removed
    params.setdefault('hrv_time', True)
    params.setdefault('hrv_frequency', True)
    params.setdefault('hrv_nonlinear', True)
    params.setdefault('eeg_time', True)
    params.setdefault('eeg_frequency', True)
    params.setdefault('eeg_nonlinear', True)
    params['eeg'] = params.get('eeg', True) and True
    Features, params = run_features(ECG=ECG, EEG=data, params=params)
    bb = EEG.setdefault('brainbeats', {})
    bb['features'] = Features
    bb['eeg_chanlocs'] = params.get('chanlocs')      # channels of the EEG features
    if 'removed_eeg_channels' in params:
        bb.setdefault('preprocessings', {})['removed_eeg_channels'] = params['removed_eeg_channels']
    print('run_features OK: %d domain(s) computed.' % len(Features))
    return EEG, Features