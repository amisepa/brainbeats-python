"""process_heart - Heartbeats, signal quality and NN series of the heart channels.

Python port of the heart block of BrainBeats brainbeats_process.m (main, v1.7
in development; section "Heartbeats: RR, SQI, NN"), for the HEP and features
analyses:

  for each heart channel: get_rr; SQI (ECG: get_sqi_ecg on the raw ECG, bad =
  windows below .9; PPG: get_sqi_ppg on the filtered PPG, bad = beats labeled
  'Q'); clean_rr (gaps filled with beats placed on the signal, 'ectopic_rule'
  passed on); share of abnormal beats = removed + synthetic + unfilled gaps.
  The channel kept has the fewest abnormal beats, then the best mean SQI.
  Then rr_alternation (warning above 10%) and, for an ECG, rpeak_qa.
  'heart_signal' 'rr': pre-detected beat latencies (s), taken as clean.

Returns a dict with the beats of the channel kept and, under
'preprocessings', the fields brainbeats_process stores in
EEG.brainbeats.preprocessings. Sample indices are 0-based (MATLAB's minus
one): 'peaks' (every detected beat but the first), 'Npeaks' (after cleaning,
synthetic beats included, float), 'hep_beats' (the beats the HEP is locked to:
Npeaks without the synthetic ones). Checked against brainbeats_process on the
sample data (tests/test_heart_parity.py, e2e cases).

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import warnings

import numpy as np

from .clean_rr import clean_rr
from .get_rr import get_rr
from .matlab_utils import matlab_round
from .mlmath import round_dec
from .rr_alternation import rr_alternation

__all__ = ['process_heart']

SQI_THRESH = 0.9    # minimum SQI recommended (Vest et al., 2018)
MAX_BAD = 20.0      # maximum % of bad windows or abnormal beats recommended


def _div(a, b) -> float:
    """MATLAB division of counts: 0/0 is NaN (Python raises)."""
    return float(a) / b if b else np.nan


def _round(x, n):
    """MATLAB round(x, n)."""
    return float(round_dec(x, n))


def process_heart(data, labels, fs, params, times=None, verbose=True):
    """Beats and NN series of the best heart channel.

    data   - (n_channels, n_samples) heart signals (CARDIO.data), or 1-D;
             for 'rr', any array with the samples of the data on its last
             axis (beats after its end are dropped), or None
    labels - channel names
    fs     - sampling rate (Hz)
    params - dict: 'heart_signal' ('ecg', 'ppg' or 'rr'), optional get_rr
             options, 'ectopic_rule', 'beat_latencies' (s, for 'rr')
    times  - time axis in ms (default (0:n-1)/fs*1000, as EEG.times)
    """
    kind = str(params['heart_signal']).lower()
    if kind == 'rr':
        n = None if data is None else int(np.shape(data)[-1])
        return _from_latencies(params['beat_latencies'], fs, n)
    data = np.atleast_2d(np.asarray(data, float))
    labels = [str(lab) for lab in np.atleast_1d(labels)]
    n = data.shape[1]
    if times is None:
        times = np.arange(n) / fs * 1000.0
    gp = dict(params)
    gp['fs'] = fs
    gp['heart_signal'] = kind
    rr_opts = {}
    if params.get('ectopic_rule') is not None:
        rr_opts['ectopic_rule'] = params['ectopic_rule']

    per = []
    for ch in range(data.shape[0]):
        if verbose:
            print(f'Detecting R peaks from cardiovascular time series {ch + 1} ({labels[ch]})...')
        RR, RR_t, peaks, sig, sig_t, pol, _ = get_rr(data[ch], times, gp)
        if kind == 'ecg':
            from .get_sqi_ecg import get_sqi_ecg
            sqi = np.asarray(get_sqi_ecg(peaks, data[ch], fs)[0], float).ravel()
            bad_ratio = _div(np.sum(sqi < SQI_THRESH), sqi.size) * 100
        elif kind == 'ppg':
            from .get_sqi_ppg import get_sqi_ppg
            sqi, _, annot = get_sqi_ppg(peaks, sig, fs)
            sqi = np.asarray(sqi, float).ravel()
            bad_ratio = _div(sum(a == 'Q' for a in annot), len(annot)) * 100
        else:
            raise ValueError("Heart channel should be either 'ECG' or 'PPG'")
        sqi_mu = _round(np.nanmean(sqi), 2)
        sqi_bad = _round(bad_ratio, 1)
        if sqi_mu < SQI_THRESH:
            warnings.warn(f'Mean signal quality index (SQI): {sqi_mu:g}. Minimum recommended '
                          f'SQI = .9 (Vest et al., 2018).')
        if sqi_bad > MAX_BAD:
            warnings.warn(f'{sqi_bad:g}% of the {kind.upper()} windows or beats are of poor '
                          f'quality, before correction of RR artifacts. Maximum recommended: '
                          f'{MAX_BAD:g}%.')
        nn, nn_t, npk, idx_bad, idx_interp = clean_rr(
            RR_t, RR, sig[peaks], peaks, interpolate_missing=True, ecg_signal=sig,
            sig_t=sig_t, fs=fs, verbose=verbose, **rr_opts)
        n_removed = RR.size - (nn.size - idx_interp.sum())
        n_flagged = int(n_removed + idx_interp.sum() + idx_bad.sum())
        per.append(dict(RR=RR, RR_t=RR_t, peaks=peaks, sig=sig, sig_t=sig_t, polarity=pol,
                        NN=nn, NN_t=nn_t, Npeaks=npk, idx_bad=idx_bad, idx_interp=idx_interp,
                        sqi=sqi, SQI_mu=sqi_mu, SQI_badRatio=sqi_bad, nFlagged=n_flagged,
                        flaggedRatio=_div(n_flagged, RR.size) * 100))

    # fewest abnormal beats, then best mean SQI (first on ties); NaN (a channel
    # without beats) skipped, as MATLAB's min and max skip it
    fr = np.array([p['flaggedRatio'] for p in per], float)
    sq = np.array([p['SQI_mu'] for p in per], float)
    if np.all(np.isnan(fr)):
        raise ValueError('process_heart: no heartbeat detected on any heart channel.')
    cand = np.flatnonzero(fr == np.nanmin(fr))
    best = int(cand[0] if np.all(np.isnan(sq[cand])) else cand[np.nanargmax(sq[cand])])
    h = per[best]
    if verbose and len(per) > 1:
        print(f'Using heart channel {labels[best]} (fewest abnormal heartbeats, then best SQI).')
    h['HR'] = 60.0 / h['NN']
    if h['flaggedRatio'] > MAX_BAD:
        warnings.warn(f"{h['flaggedRatio']:.2f}% of the RR series on the best electrode was "
                      f'flagged as artifact and corrected. Maximum recommendation is 20%.')
    alt = 100 * rr_alternation(h['NN'])
    if alt > 10:
        what = ('HEP epochs include ectopic beats' if params.get('analysis') == 'hep'
                else 'HRV measures are unreliable')
        warnings.warn(f'{alt:.1f}% of the heartbeats alternate between short and long '
                      f'intervals after RR cleaning: frequent ectopic beats, or an arrhythmia '
                      f'such as atrial fibrillation. RR cleaning corrects only occasional '
                      f'ectopic beats, so {what}.')
    pre = {'heart_channel_used': labels[best], 'rr_alternation': alt}
    if kind == 'ecg':
        from .rpeak_qa import rpeak_qa
        qa = rpeak_qa(h['sig'], h['peaks'], fs)
        pre['rpeak_qa'] = qa
        if qa['flag'] not in ('ok', 'too-few-beats'):
            warnings.warn(f"R-peak QA flagged \"{qa['flag']}\": some beats may be detected on "
                          f'the wrong wave (e.g. T-wave).')
    pre.update(bad_heartbeats=h['idx_bad'], interpolated_heartbeats=h['idx_interp'],
               abnormal_heartbeats_percent=h['flaggedRatio'], heart_SQI_mean=h['SQI_mu'],
               heart_SQI_badportion=h['SQI_badRatio'], NN=h['NN'], NN_times=h['NN_t'])
    h['preprocessings'] = pre
    h['hep_beats'] = h['Npeaks'][~h['idx_interp']]
    h['detected_beats'] = h['peaks']
    h['channel'] = best
    return h


def _from_latencies(beat_latencies, fs, n=None):
    """'heart_signal' 'rr': beats in s, taken as clean (no SQI, no clean_rr).
    n: number of samples of the data (beats after it are dropped); None
    when there is no data (features from the beats alone)."""
    sec = np.asarray(beat_latencies, float).ravel()
    bad = ~np.isfinite(sec)
    if bad.any():
        warnings.warn(f'{int(bad.sum())} beat latencies are not finite and were left out.')
        sec = sec[~bad]
    pk = matlab_round(sec * fs)                      # 0-based (MATLAB: + 1)
    keep = pk >= 0 if n is None else (pk >= 0) & (pk <= n - 1)
    pk = pk[keep].astype(int)
    nn = np.diff(pk) / fs
    nn_t = pk[1:] / fs
    return {'peaks': pk, 'NN': nn, 'NN_t': nn_t, 'HR': 60.0 / nn, 'hep_beats': pk,
            'detected_beats': pk, 'preprocessings': {'NN': nn, 'NN_times': nn_t}}
