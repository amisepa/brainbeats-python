"""get_sqi_ecg - ECG signal quality index (bSQI) in sliding windows.

Python port of BrainBeats functions/get_sqi_ecg.m (run_sqi by J. Behar,
PCinCC2014, GPL). The R-peaks to evaluate are compared with those of a second,
independent detector (get_rwave3) run on the raw ECG: in each 10-s window
(1-s steps) the SQI is the F1 agreement of the two (0-1), beats within 2 s of
the window edges ignored, two beats matching when they are less than 0.1 s
apart (nearest neighbour, dsearchn). Windows where a detector finds no beat
inside the margins, or where none match, get 0. Windows with SQI < 0.9 should
not be analysed (Vest et al., 2018, Physiol. Meas. 39(10), 105004).

Sample indices are 0-based here. MATLAB converts its 1-based samples to
seconds (qrs1./fs); this port uses (idx + 1) / fs, so every time, window
boundary and distance is the same double as in MATLAB.

NaN or Inf samples of the ECG are interpolated (pchip; the nearest finite
value at the ends) before get_rwave3, as in MATLAB (filtfilt requires finite
data); an ECG with fewer than two finite samples raises ValueError.

Checked 2026-12 against MATLAB R2026a on 123 recordings (sample data at
128-500 Hz, one with 40 NaN samples; 64 ds003838 at 1000 Hz; 48 MIT-BIH at
360 Hz; 103 843 windows): sqi and t_sqi identical.

Copyright (C) Cedric Cannard, 2022 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import warnings

import numpy as np

from .get_rwave3 import get_rwave3
from .mlsignal import pchip_fill

__all__ = ['get_sqi_ecg']


def _colon_last(a, d, b):
    """Last element of the MATLAB range a:d:b (d > 0), None if empty.

    MATLAB's rule (colon.m, codegen version, checked against the builtin):
    the end point snaps to b when a + n*d is within 2*eps*max(|a|,|b|) of it.
    """
    if not d > 0 or b < a:
        return None
    if np.floor(a) == a and np.floor(d) == d:
        n = np.floor((b - a) / d)
        return a + n * d
    ndbl = np.floor((b - a) / d + 0.5)
    apnd = a + ndbl * d
    cdiff = apnd - b
    if abs(cdiff) < 2 * np.finfo(float).eps * max(abs(a), abs(b)):
        return b
    if cdiff > 0:
        return a + (ndbl - 1) * d if ndbl >= 1 else None
    return apnd


def _dsearchn_1d(x, xi):
    """MATLAB dsearchn(x, xi) for 1-D points: index (0-based) of the nearest x
    for each xi (first one on ties) and the distance sqrt(min squared diff)."""
    d2 = (x[None, :] - xi[:, None]) ** 2
    k = np.argmin(d2, axis=1)
    return k, np.sqrt(d2[np.arange(xi.size), k])


def _run_sqi(refqrs, testqrs, thres, margin, windowlen, fs):
    """F1 of the match of testqrs to refqrs (times in s within the window),
    or None where MATLAB's run_sqi returns [] (no reference beat inside the
    margins, or an error caught by its try/catch)."""
    start = margin * fs
    stop = (windowlen - margin) * fs
    refqrs = refqrs * fs
    testqrs = testqrs * fs
    refqrs = refqrs[(refqrs > start) & (refqrs < stop)]
    testqrs = testqrs[(testqrs > start) & (testqrs < stop)]
    if refqrs.size == 0:
        return None
    nb_ref = refqrs.size
    nb_test = testqrs.size
    thr = thres * fs

    # border beats (never present with margin > thres, kept for fidelity)
    indbord = np.flatnonzero((refqrs < thres * fs) | (refqrs > (windowlen - thres) * fs))
    if indbord.size:
        if testqrs.size == 0:
            return None                       # dsearchn errors -> catch
        _, dist = _dsearchn_1d(testqrs, refqrs[indbord])
        below = dist < thr
        if not below.any():
            refqrs = np.delete(refqrs, indbord)
        elif below.sum() < indbord.size:
            refqrs = np.delete(refqrs, indbord[~below])
    indbord = np.flatnonzero((testqrs < thres * fs) | (testqrs > (windowlen - thres) * fs))
    if indbord.size:
        if refqrs.size == 0:
            return None
        _, dist = _dsearchn_1d(refqrs, testqrs[indbord])
        below = dist < thr
        if not below.any():
            testqrs = np.delete(testqrs, indbord)
        elif below.sum() < indbord.size:
            testqrs = np.delete(testqrs, indbord[~below])

    if refqrs.size == 0:
        return None                           # dsearchn on an empty set errors
    ind, dist = _dsearchn_1d(refqrs, testqrs)
    tp = np.unique(ind[dist < thr]).size
    fn = nb_ref - tp
    fp = nb_test - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        se = np.float64(tp) / (tp + fn)
        ppv = np.float64(tp) / (fp + tp)
        f1 = 2 * se * ppv / (se + ppv)
    return float(f1)


def get_sqi_ecg(qrs1, raw_ecg, fs, verbose=True):
    """SQI of each 10-s window and the window start times (s).

    qrs1    : R-peak sample indices to evaluate (0-based, e.g. from get_rr)
    raw_ecg : raw ECG signal (vector)
    fs      : sampling rate (Hz)
    verbose : print MATLAB's progress line (default True)

    Returns (sqi, t_sqi): 1-D arrays of the same length. sqi is NaN (and t_sqi
    empty) when qrs1 is empty.
    """
    if verbose:
        print('Calculating signal quality index (SQI) for a ECG time series...')
    fs = float(fs)
    raw_ecg = np.asarray(raw_ecg, dtype=float).ravel()

    # Second, independent R-peak detector. Non-finite samples are filled first
    # (pchip, the nearest finite value at the ends), as get_rr does: filtfilt
    # stops on NaN. With fewer than two finite samples the ECG is left as is
    # (filtfilt then raises ValueError), as in MATLAB.
    bad = ~np.isfinite(raw_ecg)
    if bad.any() and np.count_nonzero(~bad) >= 2:
        raw_ecg = pchip_fill(raw_ecg)
    qrs2 = get_rwave3(raw_ecg, fs)

    windowlength = 10.0   # window length (s)
    increment = 1.0       # window step (s)
    threshold = 0.1       # max distance between matching beats (s)
    margin = 2.0          # window edges ignored in the comparison (s)

    qrs1 = np.asarray(qrs1, dtype=float).ravel()
    if qrs1.size == 0:
        warnings.warn('get_sqi_ecg: no beats to evaluate.')
        return np.array([np.nan]), np.zeros(0)
    qrs1 = (qrs1 + 1) / fs          # 1-based samples -> s, as MATLAB qrs1./fs
    qrs2 = (qrs2.astype(float) + 1) / fs   # [] here where MATLAB has -1/fs

    # max([qrs1(end), qrs2(end)]): MATLAB's max ignores NaN (np.fmax)
    endtime = qrs1[-1] if qrs2.size == 0 else float(np.fmax(qrs1[-1], qrs2[-1]))
    t_end = _colon_last(1 / fs, 1 / fs, endtime)    # t = (1/fs):(1/fs):endtime
    if t_end is None:
        raise ValueError('get_sqi_ecg: no beat after the first sample (MATLAB '
                         'indexes an empty time vector).')
    nx = np.floor(t_end)
    overlap = windowlength - increment
    nwinds = int(np.fix((nx - overlap) / (windowlength - overlap)))
    t_sqi = np.arange(max(nwinds, 0), dtype=float) * (windowlength - overlap)

    sqi = np.full(t_sqi.size, np.nan)
    for k, t0 in enumerate(t_sqi):
        idx = (qrs1 >= t0) & (qrs1 < t0 + windowlength)
        a1 = qrs1[idx] - t0
        a2 = qrs2 - t0
        f1 = _run_sqi(a1, a2, threshold, margin, windowlength, fs)
        if f1 is not None:
            sqi[k] = f1
    # no beat from a detector, or F1 = 0/0: a failed window, not a missing one
    sqi[np.isnan(sqi)] = 0
    return sqi, t_sqi
