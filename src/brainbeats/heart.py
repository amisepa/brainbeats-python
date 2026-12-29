"""analyze_heart - Beats, signal quality, NN intervals and HRV features of an ECG or PPG.

The part of the Python port checked against MATLAB: the heart block of
brainbeats_process (process_heart: get_rr, SQI, clean_rr, rr_alternation,
rpeak_qa) followed by get_hrv_features, as BrainBeats' features mode computes
them ('analysis' 'features', EEG off). On BrainBeats' sample recording the
result equals MATLAB's (tests/test_analyze_heart.py).

Example::

    import numpy as np
    from brainbeats import analyze_heart

    res = analyze_heart(ecg, fs=250)            # ecg: 1-D array, or (n_channels, n)
    res.nn                                      # NN intervals (s)
    res.hrv['time']['RMSSD']                    # ms
    res.hrv['frequency']['coherence']['score']  # heart rhythm coherence

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field

import numpy as np

from .get_hrv_features import get_hrv_features
from .mlmath import round_dec
from .process_heart import process_heart

__all__ = ['analyze_heart', 'HeartResult']

# options passed to get_rr and clean_rr, with their MATLAB names
RR_OPTIONS = ('ecg_bandpass', 'ecg_peakthresh', 'ecg_searchback', 'ecg_refperiod',
              'ecg_polarity', 'ecg_adaptive_pol', 'ecg_flip_signal', 'ppg_polarity',
              'ppg_bandpass', 'ppg_detect_mode', 'ppg_height_method', 'ectopic_rule')
# options passed to get_hrv_features
HRV_OPTIONS = ('hrv_spec', 'hrv_norm', 'hrv_overlap', 'prsa_thresh')
DOMAINS = ('time', 'frequency', 'nonlinear')


@dataclass
class HeartResult:
    """Output of analyze_heart. Sample indices are 0-based, times in s."""

    channel: str
    """Label of the heart channel used (with several: fewest abnormal beats, then best SQI)."""
    beats: np.ndarray
    """Sample indices of the detected beats, the first left out (each closes an RR interval)."""
    rr: np.ndarray
    """RR intervals before cleaning (s), from sub-sample beat times."""
    rr_times: np.ndarray
    """Time of the beat closing each RR interval (s)."""
    polarity: float | None
    """ECG: median amplitude of the R-peaks of the signal get_rr used (after any
    flip); PPG: 1 or -1 (-1: light-intensity PPG, flipped); None when no beat was found."""
    sqi: np.ndarray
    """ECG: bSQI of each 10-s window (0-1); PPG: SQI of each beat (0-1)."""
    sqi_mean: float
    """Mean SQI (0.9 is the minimum recommended, Vest et al., 2018)."""
    sqi_bad_percent: float
    """ECG: % of windows below 0.9; PPG: % of beats of poor quality."""
    nn: np.ndarray
    """NN intervals (s): RR after removal of artifacts and ectopic beats, gaps filled."""
    nn_times: np.ndarray
    """Time of each NN interval (s)."""
    nn_beats: np.ndarray
    """Sample index of the beat closing each NN interval (float; synthetic beats included)."""
    interpolated: np.ndarray
    """True for the NN intervals clean_rr made up to fill a gap (synthetic beats)."""
    bad: np.ndarray
    """True for the gaps clean_rr flagged but did not fill (NN interval still too long)."""
    abnormal_percent: float
    """Removed + synthetic + unfilled intervals, % of the RR intervals."""
    rr_alternation: float
    """% of beats alternating short-long after cleaning (> 10: ectopy or arrhythmia)."""
    rpeak_qa: dict | None
    """ECG: R-peak QA report (beats on the wrong wave); None for a PPG."""
    hrv: dict = field(default_factory=dict)
    """HRV features by domain: 'time' (SDNN, RMSSD, pNN50, heart_rate), 'frequency'
    (ulf/vlf/lf/hf band powers, lfhf, spectrum, 'coherence'), 'nonlinear'
    (Poincare, fuzzy entropy, fractal dimension, PRSA); the domains computed."""
    params: dict = field(default_factory=dict)
    """Settings used (the options given, with get_hrv_features' defaults added)."""


def analyze_heart(signal, fs, heart_signal='ecg', *, labels=None, hrv=True, verbose=False,
                  **options) -> HeartResult:
    """Beats, signal quality, NN intervals and HRV features of an ECG or PPG.

    signal       - 1-D array (one channel) or (n_channels, n_samples): ECG or PPG
                   in any unit. With several channels the one with the fewest
                   abnormal beats (then the best mean SQI) is used.
    fs           - sampling rate (Hz)
    heart_signal - 'ecg' or 'ppg'
    labels       - channel names (default 'ECG'/'PPG', numbered with several)
    hrv          - True (all domains), False (none), or a subset of
                   ('time', 'frequency', 'nonlinear')
    verbose      - print the progress messages of the MATLAB functions
    options      - BrainBeats options by their MATLAB names:
                   beat detection: ecg_peakthresh (0.35), ecg_searchback (True),
                   ecg_refperiod (0.25 s), ecg_polarity (None: detected),
                   ecg_adaptive_pol (False), ecg_flip_signal (True), ecg_bandpass,
                   ppg_polarity (None: detected), ppg_bandpass (True),
                   ppg_detect_mode ('upslope': steepest point of each pulse's
                   rise, intervals closest to the ECG's | 'valleys': pulse
                   onsets | 'peaks': systolic peaks), ppg_height_method
                   ('prominence' | 'mad' | 'std' | 'trimmean');
                   RR cleaning: ectopic_rule ('adaptive' | 'ratio' | 'none');
                   HRV: hrv_spec ('LombScargle' | 'LombScargle_norm' | 'welch' |
                   'fft'), hrv_norm (False), hrv_overlap (0.25), prsa_thresh (20 %).

    Warnings (poor SQI, many abnormal beats, alternation, R-peak QA) are
    issued as in MATLAB. Returns a HeartResult.
    """
    kind = str(heart_signal).lower()
    if kind not in ('ecg', 'ppg'):
        raise ValueError("analyze_heart: heart_signal must be 'ecg' or 'ppg' (for beat "
                         "times, use run_features with heart_signal='rr').")
    unknown = sorted(set(options) - set(RR_OPTIONS) - set(HRV_OPTIONS))
    if unknown:
        raise TypeError(f'analyze_heart: unknown option(s) {unknown}; known: '
                        f'{", ".join(RR_OPTIONS + HRV_OPTIONS)}.')
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('analyze_heart: fs must be a positive sampling rate (Hz).')
    data = np.asarray(signal, dtype=float)
    if data.ndim not in (1, 2) or data.size == 0:
        raise ValueError('analyze_heart: signal must be a 1-D array or (n_channels, n_samples).')
    data = np.atleast_2d(data)              # (n_channels, n_samples)
    if labels is None:
        labels = ([kind.upper()] if data.shape[0] == 1
                  else [f'{kind.upper()}{i + 1}' for i in range(data.shape[0])])
    labels = [str(lab) for lab in np.atleast_1d(labels)]
    if len(labels) != data.shape[0]:
        raise ValueError(f'analyze_heart: {len(labels)} labels for {data.shape[0]} channels.')
    if hrv is True:
        domains = DOMAINS
    elif hrv is False or hrv is None:
        domains = ()
    else:
        domains = tuple(str(d).lower() for d in np.atleast_1d(hrv))
        bad = sorted(set(domains) - set(DOMAINS))
        if bad:
            raise ValueError(f'analyze_heart: unknown HRV domain(s) {bad}; use {DOMAINS}.')

    params = {'heart_signal': kind, 'analysis': 'features', **options}
    if kind == 'ppg' and not params.get('ppg_detect_mode'):
        params['ppg_detect_mode'] = 'upslope'
    # get_rr and get_hrv_features print as the MATLAB functions do, whatever verbose
    quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    features = {}
    with quiet:
        h = process_heart(data, labels, fs, params, verbose=verbose)
        if domains:
            hp = {**{f'hrv_{d}': d in domains for d in DOMAINS},
                  **{k: v for k, v in options.items() if k in HRV_OPTIONS}}
            features, used = get_hrv_features(h['NN'], h['NN_t'], hp, h['idx_interp'])
            if 'time' in features:      # as brainbeats_process: mean of 60 ./ NN (bpm)
                features['time']['heart_rate'] = round_dec(np.nanmean(60.0 / h['NN']), 1)
            params.update(used)

    pre = h['preprocessings']
    return HeartResult(
        channel=pre['heart_channel_used'], beats=np.asarray(h['peaks']),
        rr=np.asarray(h['RR'], float), rr_times=np.asarray(h['RR_t'], float),
        polarity=h['polarity'], sqi=np.asarray(h['sqi'], float), sqi_mean=h['SQI_mu'],
        sqi_bad_percent=h['SQI_badRatio'], nn=np.asarray(h['NN'], float),
        nn_times=np.asarray(h['NN_t'], float), nn_beats=np.asarray(h['Npeaks'], float),
        interpolated=np.asarray(h['idx_interp'], bool), bad=np.asarray(h['idx_bad'], bool),
        abnormal_percent=pre['abnormal_heartbeats_percent'],
        rr_alternation=pre['rr_alternation'], rpeak_qa=pre.get('rpeak_qa'),
        hrv=features, params=params)
