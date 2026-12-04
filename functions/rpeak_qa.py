"""rpeak_qa - Check R-peak detections for T-wave or S-wave locking on one ECG
recording. Report only: nothing is removed.

Python port of BrainBeats functions/rpeak_qa.m (from the Heartbeam project).
A beat detected on the wrong deflection is still cardiac-timed, so it passes
the SQI and the RR cleaning, but it jitters the HEP epoch alignment. Three
checks on the beats whose [-200 400] ms epoch lies inside the recording:
  1. template correlation: Pearson r of each beat epoch with the median beat
     (flag 'shape' if more than 10 % have r < 0.7);
  2. R amplitude: peak-to-peak within +-25 ms of the peak below half the
     median (flag 'amp' if more than 10 %);
  3. RR alternation: lag-1 autocorrelation of the RR series, NaN for 10
     intervals or fewer (flag 'altRR' if < -0.3);
plus the median RR (flag 'rate' if < 500 or > 1500 ms). Fewer than 20 usable
beats: flag 'too-few-beats' and every other field NaN.

Sample indices are 0-based here (MATLAB 1-based); the edge rule is applied to
the 1-based index, so the same beats are kept. Checked 2026-12 against MATLAB
R2026a on 123 ECG recordings: flags identical, numbers within 5e-15 relative.

Copyright (C) Cedric Cannard, 2026 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import numpy as np

from .matlab_utils import matlab_round

__all__ = ['rpeak_qa']

_EPS = np.finfo(float).eps


def _getdef(opts, name, default):
    v = opts.get(name) if opts else None
    if v is None or (np.size(v) == 0):
        return default
    return v


def _linspace(d1, d2, n):
    """MATLAB linspace(d1, d2, n) for d1 ~= -d2: d1 + (k*(d2-d1))/(n-1), ends
    exact (bit-identical to the builtin; numpy's differs in the last bit,
    which moves a +-25 ms mask edge when it falls on a sample)."""
    n = int(np.floor(n))
    if n < 1:
        return np.zeros(0)
    y = np.empty(n)
    y[-1] = d2
    if n >= 2:
        y[0] = d1
        if n >= 3:
            k = np.arange(1, n - 1, dtype=float)
            if d1 == -d2:                      # symmetric case
                y[1:-1] = (2 * (k + 1) - n - 1) * (d2 / (n - 1))
                if n % 2:
                    y[n // 2] = 0.0
            else:
                y[1:-1] = d1 + (k * (d2 - d1)) / (n - 1)
    return y


def rpeak_qa(ecg, peaks, fs, opts=None):
    """R-peak misdetection report (dict with the MATLAB field names).

    ecg   : ECG signal (vector), ideally the filtered, positive-polarity signal
            from get_rr
    peaks : R-peak sample indices (0-based; NaN and beats too close to the
            edges are ignored)
    fs    : sampling rate (Hz)
    opts  : optional dict: 'win_ms' (default [-200, 400]), 'amp_win_ms'
            (default [-25, 25]), 'r_thresh' (default 0.7)

    Returns {'NBeats', 'MedCorr', 'FracLowCorr', 'FracLowAmp', 'RRlag1',
    'MedRR', 'flag'}.
    """
    opts = opts or {}
    win_ms = np.asarray(_getdef(opts, 'win_ms', [-200.0, 400.0]), float).ravel()
    amp_win_ms = np.asarray(_getdef(opts, 'amp_win_ms', [-25.0, 25.0]), float).ravel()
    r_thresh = float(_getdef(opts, 'r_thresh', 0.7))
    fs = float(fs)

    qa = {'NBeats': np.nan, 'MedCorr': np.nan, 'FracLowCorr': np.nan,
          'FracLowAmp': np.nan, 'RRlag1': np.nan, 'MedRR': np.nan,
          'flag': 'too-few-beats'}

    sig = np.asarray(ecg, dtype=float).ravel()
    npts = sig.size
    pre = int(matlab_round(abs(win_ms[0]) / 1000 * fs))
    post = int(matlab_round(win_ms[1] / 1000 * fs))
    rp = matlab_round(np.asarray(peaks, dtype=float).ravel() + 1)    # 1-based
    rp = rp[~np.isnan(rp) & (rp > pre) & (rp <= npts - post)]
    if rp.size < 20:
        return qa

    # beat epochs (n_beats, n_times)
    E = sig[rp.astype(np.int64)[:, None] - 1 + np.arange(-pre, post + 1)]
    ok = np.all(np.isfinite(E), axis=1)
    if ok.sum() < 20:
        return qa
    E = E[ok]
    qa['NBeats'] = int(E.shape[0])

    # 1. template correlation (Pearson r of each beat with the median beat)
    tmpl = np.median(E, axis=0)
    Ec = E - E.mean(axis=1, keepdims=True)
    tc = tmpl - tmpl.mean()
    r = (Ec @ tc) / np.maximum(np.sqrt(np.sum(Ec ** 2, axis=1) * np.sum(tc ** 2)), _EPS)
    qa['MedCorr'] = float(np.median(r))
    qa['FracLowCorr'] = float(np.mean(r < r_thresh))

    # 2. R amplitude: peak-to-peak within amp_win_ms around t = 0
    t_ms = _linspace(win_ms[0], win_ms[1], E.shape[1])
    amask = (t_ms >= amp_win_ms[0]) & (t_ms <= amp_win_ms[1])
    amp = E[:, amask].max(axis=1) - E[:, amask].min(axis=1)
    qa['FracLowAmp'] = float(np.mean(amp < 0.5 * np.median(amp)))

    # 3. RR alternation (RR in ms, from all in-bounds peaks)
    rr = np.diff(rp) / fs * 1000
    qa['MedRR'] = float(np.median(rr))
    if rr.size > 10:
        x = rr - rr.mean()
        qa['RRlag1'] = float((x[:-1] @ x[1:]) / max(np.sum(x ** 2), _EPS))

    # triage (thresholds from Heartbeam); NaN comparisons are False, as MATLAB
    f = []
    if qa['FracLowCorr'] > 0.10:
        f.append('shape')
    if qa['FracLowAmp'] > 0.10:
        f.append('amp')
    if qa['RRlag1'] < -0.3:
        f.append('altRR')
    if qa['MedRR'] < 500 or qa['MedRR'] > 1500:
        f.append('rate')
    qa['flag'] = 'ok' if not f else '+'.join(f)
    return qa
