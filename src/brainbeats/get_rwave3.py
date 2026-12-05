"""get_rwave3 - Fast R-peak detector: the independent second detector of the
ECG signal quality index (get_sqi_ecg).

Python port of BrainBeats functions/get_rwave3.m (adapted from HEPLAB's
heplab_fastdetect). Method: ~17.5 Hz resonant filter (bilinear, zero-phase),
first difference, 8th-order 30-Hz Butterworth low-pass (causal), normalised and
squared, 150-ms moving average. The energy is scanned in 10-ms steps; a mark is
set where it exceeds 15 % of the maximum of the next 2 s (of the last 2 s near
the end), and the scan then jumps 350 ms. Each mark is moved back 30 ms and the
R-peak is the largest |deflection| of the 1-Hz high-passed ECG (4th-order
Butterworth, zero-phase) within the next 70 ms. Polarity-independent.

Sample indices are 0-based here (MATLAB returns 1-based). When no QRS is found
MATLAB returns the sentinel -1; this port returns an empty array instead (for
get_sqi_ecg both mean "no beat").

The MATLAB filters are reproduced: filtfilt with MATLAB's padding (odd
reflection of 3 x filter order samples) and initial conditions; butter and
bilinear from scipy (coefficients within 1.3e-14 relative of MATLAB R2026a's
at 128-1000 Hz). Checked 2026-12: the peaks are identical to MATLAB's on the
sample ECG (128, 250, 500 Hz), sub-047, MIT-BIH 100, 105, 203, 207 and
ds003838 sub-033, sub-040.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import bilinear, butter, lfilter

from .matlab_utils import matlab_round

__all__ = ['get_rwave3']


def _filtfilt_matlab(b, a, x):
    """MATLAB filtfilt(b, a, x) for a vector x (R2026a, default options).

    Edge transient length 3 x filter order (order = last nonzero coefficient),
    'linear' (odd) reflection padding, initial states zi * first sample, as
    filtfilt.m. Raises ValueError where MATLAB errors (non-finite data, data
    shorter than the transient).
    """
    b = np.atleast_1d(np.asarray(b, float))
    a = np.atleast_1d(np.asarray(a, float))
    x = np.asarray(x, float).ravel()
    if not np.all(np.isfinite(x)):
        # filtfilt's argument validation: "Invalid argument at position 3.
        # Value must be finite."
        raise ValueError('filtfilt: the signal must be finite (MATLAB: '
                         '"Invalid argument at position 3. Value must be finite.")')
    m = max(b.size, a.size)
    bb = np.zeros(m)
    aa = np.zeros(m)
    bb[:b.size] = b / a[0]
    aa[:a.size] = a / a[0]

    def eff_len(c):
        mx = np.max(np.abs(c))
        if mx != 0:
            c = c / mx
        nz = np.flatnonzero(c != 0)
        return nz[-1] + 1 if nz.size else 0

    order = max(eff_len(b), eff_len(a)) - 1
    lp = max(1, 3 * order)
    lx = x.size
    if lx < lp:
        raise ValueError(f'filtfilt: data length must be at least {lp} samples '
                         f'(3 x filter order {order}).')
    if m > 1:
        # (I - companion) zi = b(2:m) - b(1) a(2:m), as filtfilt's sparse solve
        k = m - 1
        A = np.eye(k)
        A[:, 0] += aa[1:]
        A[np.arange(k - 1), np.arange(1, k)] -= 1.0
        zi = np.linalg.solve(A, bb[1:] - bb[0] * aa[1:])
    else:
        zi = np.zeros(0)
    # 'linear' padding (2*x(1) - reflected start, 2*x(end) - reflected end),
    # segment by segment when the signal is shorter than the padding
    lpad = lx + 2 * lp
    xp = np.zeros(lpad)
    if lx == 1:
        xp[:] = x[0]
    else:
        lead = trail = lp
        xp[lead:lead + lx] = x
        while lead > 0 or trail > 0:
            lrem = lpad - trail - lead - 1
            if lead > 0:
                seg = min(lrem, lead)
                # 2*xp(lead+1) - xp(lead+seg+1:-1:lead+2) into xp(lead-seg+1:lead)
                xp[lead - seg:lead] = 2 * xp[lead] - xp[np.arange(lead + seg, lead, -1)]
                lead -= seg
            if trail > 0:
                seg = min(lrem, trail)
                e = lpad - trail          # 1-based index of the last filled sample
                # 2*xp(e) - xp(e-1:-1:e-seg) into xp(e+1:e+seg)
                xp[e:e + seg] = 2 * xp[e - 1] - xp[np.arange(e - 2, e - 2 - seg, -1)]
                trail -= seg
    y = lfilter(bb, aa, xp, zi=zi * xp[0])[0]
    y = y[::-1]
    y = lfilter(bb, aa, y, zi=zi * y[0])[0]
    return y[lpad - 1 - lp:lp - 1:-1]     # ytemp(end-Lp:-1:Lp+1)


def get_rwave3(signal, srate):
    """R-peak sample indices (0-based, int64) of a raw ECG; empty if none.

    signal : raw ECG (vector); srate : sampling rate (Hz, > 60).
    """
    signal = np.asarray(signal, dtype=float).ravel()
    fs = float(srate)

    # Resonant filter at ~17.5 Hz (QRS energy), then first difference
    Q = 3.0
    gain = 1.2
    w0 = 17.5625 * 2 * np.pi
    num = gain * w0 ** 2
    den = [1.0, w0 / Q, w0 ** 2]
    B, A = bilinear([num], den, fs)
    ecg_flt = _filtfilt_matlab(B, A, signal)
    ecg_flt = lfilter([1.0, -1.0], [1.0], ecg_flt)

    # 30-Hz low-pass (causal), normalise and square
    B, A = butter(8, 30 / (fs / 2))
    ecg_flt = lfilter(B, A, ecg_flt)
    ecg_flt = ecg_flt / np.max(np.abs(ecg_flt))
    ecg_flt = ecg_flt ** 2

    # moving-average integration over 150 ms
    N = int(matlab_round(0.150 * fs))
    ecg_flt = (1 / N) * lfilter(np.ones(N), [1.0], ecg_flt)

    area = int(matlab_round(0.070 * fs))      # R search window after a mark
    gain = 0.15                               # fraction of the local maximum
    comp = int(matlab_round(2 * fs))          # local-maximum window (2 s)
    step = int(matlab_round(0.350 * fs))      # minimum interval between marks
    step_10ms = int(matlab_round(0.01 * fs))  # scan step
    ret = int(matlab_round(0.030 * fs))       # marks moved back (filter delay)

    sz = signal.size
    if sz - comp < 1:
        # MATLAB indexes ecg_flt(sz-comp:sz) with a non-positive start
        raise ValueError(f'get_rwave3: the ECG ({sz} samples) must be longer than '
                         f'2 s ({comp} samples).')
    if step_10ms < 1:
        raise ValueError('get_rwave3: srate too low (10-ms scan step of 0 samples).')
    absf = np.abs(ecg_flt)
    # max(|ecg_flt(n:n+comp)|) for every 1-based n with n+comp <= sz (exact)
    w = comp + 1
    head = maximum_filter1d(absf, size=w, origin=-(w // 2), mode='nearest')
    lmt_head = (gain * head[:sz - comp]).tolist()   # 0-based n-1, n = 1..sz-comp
    lmt_tail = gain * np.max(absf[sz - comp - 1:sz])
    e = ecg_flt.tolist()

    # scan the energy for threshold crossings (1-based n, as MATLAB)
    marks = []
    n = 1
    while n < sz:
        lmt = lmt_head[n - 1] if n + comp <= sz else lmt_tail
        if e[n - 1] > lmt and n < sz:
            marks.append(n)
            n += step
        else:
            n += step_10ms

    # zero-phase 1-Hz high-pass of the raw ECG, to locate the peaks
    B, A = butter(4, 1 / (fs / 2), 'high')
    ecg_hp = np.abs(_filtfilt_matlab(B, A, signal))

    if not marks:
        return np.zeros(0, dtype=np.int64)

    marks = np.asarray(marks, dtype=np.int64) - ret
    if marks[0] < 1:
        marks[0] = 1
    rwave = np.empty(marks.size, dtype=np.int64)
    for i, m1 in enumerate(marks):
        stop = m1 + area if sz >= m1 + area else sz     # 1-based, inclusive
        seg = ecg_hp[m1 - 1:stop]
        rwave[i] = m1 - 1 + int(np.argmax(seg))       # first maximum, 0-based
    return rwave
