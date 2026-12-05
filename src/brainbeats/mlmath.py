"""MATLAB-semantics numeric and spectral helpers used by the HRV features
(get_hrv_features, resample_NN, bb_fuzzy_fractal).

Each one reproduces the MATLAB function it is named after, including the
details that change results:

- colon(a, d, b): MATLAB's a:d:b, a + k*d in the first half and
  last - k*d in the second (the last point snaps to b within
  2*eps*max(|a|,|b|); middle point a + (last - a)/2), not numpy.arange's
  a + k*d throughout; the point count can differ from arange's too. Checked
  bit for bit on 505 grids against R2026a.
- round_dec(x, n), round_sig(x, n): MATLAB round(x, n) and
  round(x, n, 'significant'). MATLAB scales by 10^n and rounds half away
  from zero, but also rounds away a scaled value within one ulp below the
  half (e.g. round(-19766.649999999998, 1) = -19766.7); checked on 47,000
  values against R2026a.
- plomb(x, t, f, 'psd' | 'normalized'): Lomb-Scargle periodogram on a given
  frequency vector (Signal Processing Toolbox plomb.m: mean removed, time
  offset tau per frequency, sinpi/cospi, 'psd' divided by the mean sampling
  rate (n-1)/T, 'normalized' times 1/(2 var(x))).
- pwelch_1seg(x, fs): pwelch(x, length(x), [], [], fs), i.e. one symmetric
  Hamming-tapered segment, nfft = max(256, 2^nextpow2(n)), one-sided PSD.
- median, prctile (exact method), movmedian / movmad with
  'Endpoints','shrink'.

Copyright (C) Cedric Cannard, 2026.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ['colon', 'round_int', 'round_dec', 'round_sig', 'nextpow2', 'sinpi', 'cospi',
           'hamming', 'plomb', 'pwelch_1seg', 'median', 'prctile', 'iqr',
           'movmedian', 'movmad', 'mean', 'std']

_EPS = np.finfo(float).eps


# ------------------------------------------------------------------ colon
def round_int(x):
    """MATLAB round(x): nearest integer, halves away from zero (exact: no
    x + 0.5 rounding error). Scalar in, float out; array in, array out."""
    xa = np.asarray(x, dtype=float)
    a = np.abs(xa)
    fl = np.floor(a)
    with np.errstate(invalid='ignore'):
        out = np.where(np.isfinite(xa), np.copysign(fl + (a - fl >= 0.5), xa), xa)
    return float(out) if out.ndim == 0 else out


def colon(a, d, b) -> np.ndarray:
    """MATLAB a:d:b (row as a 1-D array)."""
    a, d, b = float(a), float(d), float(b)
    if math.isinf(d) and math.isfinite(a) and math.isfinite(b):
        # a:Inf:b is a alone when b lies in the direction of d
        return np.array([a]) if (b - a) * d >= 0 else np.empty(0)
    if not (math.isfinite(a) and math.isfinite(d) and math.isfinite(b)):
        return np.array([np.nan])
    if d == 0 or (a < b and d < 0) or (b < a and d > 0):
        return np.empty(0)
    tol = 2.0 * _EPS * max(abs(a), abs(b))
    sig = math.copysign(1.0, d)
    # number of intervals
    if a == math.floor(a) and d == 1:
        n = math.floor(b) - a
    elif a == math.floor(a) and d == math.floor(d):
        q = math.floor(a / d)
        r = a - q * d
        n = math.floor((b - r) / d) - q
    else:
        n = round_int((b - a) / d)
        if sig * (a + n * d - b) > tol:
            n -= 1
    n = int(n)
    last = a + n * d
    if sig * (last - b) > -tol:
        last = b
    # symmetric about the mid-point: a + k*d in the first half, last - k*d in
    # the second; for an even n the middle point is a + (last - a)/2, or
    # (a + last)/2 when the ends differ in sign
    v = np.empty(n + 1)
    h = n // 2
    v[:h + 1] = a + np.arange(h + 1, dtype=float) * d
    v[h + 1:] = last - np.arange(n - h - 1, -1, -1, dtype=float) * d
    if n % 2 == 0:
        v[h] = (a + last) / 2 if (a < 0) != (last < 0) else a + (last - a) / 2
    return v


# ----------------------------------------------------------------- rounding
def _round_int(y):
    """MATLAB rounding of a scaled value: half away from zero, and a value
    within one ulp below the half rounds away too."""
    p = np.abs(y)
    fl = np.floor(p)
    frac = p - fl
    up = (frac >= 0.5) | ((0.5 - frac) <= np.spacing(p))
    return np.copysign(fl + up, y)


def round_dec(x, n):
    """MATLAB round(x, n): n decimals (n < 0 rounds to tens, hundreds...).
    Scalars in, Python float out; arrays in, arrays out. NaN/Inf unchanged."""
    xa = np.asarray(x, dtype=float)
    na = np.asarray(n)
    s = 10.0 ** np.abs(na)
    with np.errstate(invalid='ignore', over='ignore'):
        out = np.where(na >= 0, _round_int(xa * s) / s, _round_int(xa / s) * s)
        out = np.where(np.isfinite(xa), out, xa)
    return float(out) if out.ndim == 0 else out


def round_sig(x, n):
    """MATLAB round(x, n, 'significant')."""
    xa = np.asarray(x, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        e = np.floor(np.log10(np.abs(xa)))
    e = np.where(np.isfinite(e), e, 0.0)
    out = round_dec(xa, (n - 1 - e).astype(int))
    out = np.where((xa == 0) | ~np.isfinite(xa), xa, out)
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------- basics
def nextpow2(n) -> int:
    """MATLAB nextpow2 for a scalar: smallest p with 2^p >= |n|."""
    n = abs(float(n))
    if n == 0:
        return 0
    f, p = math.frexp(n)
    return p - 1 if f == 0.5 else p


def mean(x) -> float:
    """MATLAB mean of a vector (NaN for an empty one, without a warning)."""
    x = np.asarray(x, float).ravel()
    return float(np.sum(x) / x.size) if x.size else np.nan


def std(x) -> float:
    """MATLAB std of a vector (n-1; 0 for one value, NaN for none)."""
    x = np.asarray(x, float).ravel()
    if x.size == 0:
        return np.nan
    if x.size == 1:
        return 0.0 if np.isfinite(x[0]) else np.nan
    mu = np.sum(x) / x.size
    return float(np.sqrt(np.sum(np.abs(x - mu) ** 2) / (x.size - 1)))


def _meanof(a, b):
    """Average of the two middle values of an even-length median, as
    MATLAB's built-in medians compute it: (a + b)/2 when the signs differ,
    otherwise s + (l - s)/2 from the value s of smaller magnitude (checked
    bit for bit on movmedian/movmad outputs of R2026a)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    swap = np.abs(a) > np.abs(b)
    s = np.where(swap, b, a)
    big = np.where(swap, a, b)
    k = (np.sign(a) != np.sign(b)) | np.isinf(a) | np.isinf(b)
    return np.where(k, (a + b) / 2, s + (big - s) / 2)


def median(x) -> float:
    """MATLAB median of a vector (NaN if any NaN or empty). For an even length,
    the two middle values a <= b average as a + (b - a)/2, or (a + b)/2 when
    their signs differ or one is infinite (anchored on the smaller value, not
    on the smaller magnitude as movmedian)."""
    x = np.sort(np.asarray(x, float).ravel())
    n = x.size
    if n == 0 or np.isnan(x[-1]):
        return np.nan
    half = n // 2
    if 2 * half == n:
        a, b = float(x[half - 1]), float(x[half])
        if np.sign(a) != np.sign(b) or math.isinf(a) or math.isinf(b):
            return (a + b) / 2
        return a + (b - a) / 2
    return float(x[half])


def prctile(x, p):
    """MATLAB prctile(x, p) of a vector, default ('exact') method."""
    x = np.sort(np.asarray(x, float).ravel())
    x = x[~np.isnan(x)] if np.isnan(x).any() else x
    n = max(x.size, 1)
    p = np.atleast_1d(np.asarray(p, float))
    if p.size == 1 and p[0] == 50:
        return np.array([median(x)])
    r = (p / 100) * n + 0.5
    k = np.floor(r)
    kp1 = np.minimum(k + 1, n)
    r = r - k
    k = np.where(k < 1, 1, k)
    k = k.astype(int) - 1
    kp1 = kp1.astype(int) - 1
    y = r * x[kp1] + (1 - r) * x[k]
    copy = (r == 0) | (x[k] == x[kp1])
    return np.where(copy, x[k], y)


def iqr(x) -> float:
    """MATLAB iqr of a vector: prctile 75 minus prctile 25."""
    q = prctile(x, [25, 75])
    return float(q[1] - q[0])


def _shrink_windows(n: int, k: int):
    """Start/stop (exclusive) of MATLAB's k-point moving windows with
    'Endpoints','shrink': centred for odd k; for even k, k/2 before and
    k/2 - 1 after the current sample."""
    kb = k // 2 if k % 2 == 0 else (k - 1) // 2
    kf = k // 2 - 1 if k % 2 == 0 else (k - 1) // 2
    i = np.arange(n)
    return np.maximum(i - kb, 0), np.minimum(i + kf, n - 1) + 1


def _rows_median(W, cnt):
    """Median of each row of W (valid values first, NaN padding after,
    rows sorted), cnt valid values per row."""
    half = cnt // 2
    r = np.arange(W.shape[0])
    hi = W[r, half]
    lo = W[r, np.maximum(half - 1, 0)]
    return np.where(cnt % 2 == 0, _meanof(lo, hi), hi)


_WIN_ELEMS = 1 << 21    # values per block of windows (16 MB of float64)


def _windows(x, k):
    """Blocks of rows of the window matrix: (rows, W, cnt), W padded with
    NaN after each window's valid values. Built a block at a time so that
    long series (24-h recordings) never hold the whole n x k matrix."""
    n = x.size
    start, stop = _shrink_windows(n, k)
    width = int((stop - start).max()) if n else 0
    step = max(1, _WIN_ELEMS // max(width, 1))
    for r0 in range(0, n, step):
        r = slice(r0, min(n, r0 + step))
        idx = start[r, None] + np.arange(width)[None, :]
        valid = idx < stop[r, None]
        W = np.where(valid, x[np.minimum(idx, n - 1)], np.nan)
        yield r, W, valid.sum(1)


def movmedian(x, k):
    """MATLAB movmedian(x, k, 'Endpoints', 'shrink') of a vector (no NaN)."""
    x = np.asarray(x, float).ravel()
    out = np.empty_like(x)
    for r, W, cnt in _windows(x, int(k)):
        W.sort(axis=1)                   # NaN padding goes last
        out[r] = _rows_median(W, cnt)
    return out


def movmad(x, k):
    """MATLAB movmad(x, k, 'Endpoints', 'shrink') of a vector (no NaN):
    median absolute deviation from the median of each window."""
    x = np.asarray(x, float).ravel()
    out = np.empty_like(x)
    for r, W, cnt in _windows(x, int(k)):
        med = _rows_median(np.sort(W, axis=1), cnt)
        D = np.abs(W - med[:, None])
        D.sort(axis=1)
        out[r] = _rows_median(D, cnt)
    return out


# ------------------------------------------------------- sinpi / cospi
def _reduce2(x):
    """x - 2*round(x/2), exact, in [-1, 1]."""
    return x - 2.0 * np.round(x / 2.0)


def sinpi(x):
    """sin(pi*x) with exact argument reduction (MATLAB sinpi)."""
    r = _reduce2(np.asarray(x, float))
    a = np.abs(r)
    out = np.where(a <= 0.25, np.sin(np.pi * a),
                   np.where(a <= 0.75, np.cos(np.pi * (0.5 - a)),
                            np.sin(np.pi * (1.0 - a))))
    return np.copysign(out, r)


def cospi(x):
    """cos(pi*x) with exact argument reduction (MATLAB cospi)."""
    a = np.abs(_reduce2(np.asarray(x, float)))
    return np.where(a <= 0.25, np.cos(np.pi * a),
                    np.where(a <= 0.75, np.sin(np.pi * (0.5 - a)),
                             -np.cos(np.pi * (1.0 - a))))


# ---------------------------------------------------------- windows / PSD
def hamming(L: int) -> np.ndarray:
    """MATLAB hamming(L), symmetric."""
    L = int(L)
    if L <= 0:
        return np.empty(0)
    if L == 1:
        return np.ones(1)
    odd = L % 2
    twoX = 2 * np.arange((L + odd) // 2, dtype=float) / (L - 1)
    w = 0.54 - 0.46 * cospi(twoX)
    return np.concatenate([w, w[len(w) - 1 - odd::-1]])


def pwelch_1seg(x, fs):
    """MATLAB [P, f] = pwelch(x, length(x), [], [], fs) for a real vector:
    one Hamming-tapered segment spanning x, nfft = max(256,
    2^nextpow2(length(x))) (zero-padded), one-sided PSD (units^2/Hz)."""
    x = np.asarray(x, float).ravel()
    L = x.size
    if L < 2:
        raise ValueError('pwelch: the signal needs at least 2 samples.')
    win = hamming(L)
    nfft = max(256, 2 ** nextpow2(L))
    X = np.fft.fft(x * win, nfft)
    U = float(win @ win)
    P = (X.real * X.real + X.imag * X.imag) / U
    if nfft % 2:
        sel = (nfft + 1) // 2
        P = P[:sel]
        P[1:] = 2 * P[1:]
    else:
        sel = nfft // 2 + 1
        P = P[:sel]
        P[1:-1] = 2 * P[1:-1]
    # psdfreqvec: k*Fs/nfft, Nyquist set exactly
    freq_res = fs / nfft
    w = freq_res * np.arange(nfft, dtype=float)
    if nfft % 2:
        w[sel - 1] = fs / 2 - freq_res / 2
    else:
        w[sel - 1] = fs / 2
    return P / fs, w[:sel]


def plomb(x, t, f, spectrumtype='psd'):
    """MATLAB [P, f] = plomb(x, t, fvec, spectrumtype) with a time vector t
    (s) and a frequency vector fvec (Hz); spectrumtype 'psd' or
    'normalized'. Missing (NaN) samples are left out; repeated times keep
    their first sample."""
    x = np.asarray(x, float).ravel()
    t = np.asarray(t, float).ravel()
    f = np.sort(np.asarray(f, float).ravel())
    if x.size != t.size:
        raise ValueError('plomb: the signal and time vectors must have the same length.')
    tt = t[~np.isnan(t)]
    if tt.size == 0:
        raise ValueError('plomb: not enough data points.')
    if np.any(np.diff(tt) <= 0):
        raise ValueError('plomb: the time vector must be increasing.')
    n = tt.size
    Fs = (n - 1) / (tt[-1] - tt[0]) if n > 1 else np.nan
    keep = ~(np.isnan(x) | np.isnan(t))
    sig = x[keep]
    tout = t[keep]
    if sig.size == 0:
        raise ValueError('plomb: not enough data points.')
    sig_mean = np.sum(sig) / sig.size
    sig_var = (float(np.sum(np.abs(sig - sig_mean) ** 2) / (sig.size - 1))
               if sig.size > 1 else 0.0)
    tout, iu = np.unique(tout, return_index=True)
    sig = sig[iu] - sig_mean
    P = _lombscargle(sig, f, tout)
    P[f == 0] = 0
    with np.errstate(divide='ignore', invalid='ignore'):
        if spectrumtype == 'psd':
            P = P / Fs
        elif spectrumtype == 'normalized':
            P = P * (np.float64(1.0) / (2 * sig_var))     # as plomb.m: times 1/(2 var)
        else:
            raise ValueError(f"plomb: spectrumtype '{spectrumtype}' not supported.")
    return P, f


def _lombscargle(x, f, t, block=None):
    """plomb.m's lombscargle subfunction, vectorised over blocks of
    frequencies: P(f) = (x'c)^2/(c'c) + (x's)^2/(s's), with c, s the cosine
    and sine of 2*pi*f*t shifted by the offset tau of each frequency.
    Blocks of at most 256 frequencies and about 2 million values per array
    (a 24-h series took 2.5 GB with 256 frequencies at a time)."""
    nf = f.size
    if block is None:
        block = int(min(256, max(1, (1 << 21) // max(t.size, 1))))
    P = np.zeros(nf)
    for i0 in range(0, nf, block):
        fb = f[i0:i0 + block]
        wt = (2 * fb)[:, None] * t[None, :]                 # (nfb, nt)
        swt = sinpi(wt)
        cwt = cospi(wt)
        Ss2wt = 2 * np.einsum('ij,ij->i', cwt, swt)
        Sc2wt = np.einsum('ij,ij->i', cwt - swt, cwt + swt)
        wtau = 0.5 * np.arctan2(Ss2wt, Sc2wt)
        swtau = np.sin(wtau)[:, None]
        cwtau = np.cos(wtau)[:, None]
        swttau = swt * cwtau - cwt * swtau
        cwttau = cwt * cwtau + swt * swtau
        swttauN = np.einsum('ij,ij->i', swttau, swttau)
        cwttauN = np.einsum('ij,ij->i', cwttau, cwttau)
        swttauN = np.where(np.abs(swttauN) < _EPS, swttauN + _EPS, swttauN)
        cwttauN = np.where(np.abs(cwttauN) < _EPS, cwttauN + _EPS, cwttauN)
        P[i0:i0 + block] = (cwttau @ x) ** 2 / cwttauN + (swttau @ x) ** 2 / swttauN
    return P
