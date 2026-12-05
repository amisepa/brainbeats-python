"""MATLAB-semantics signal helpers used by the heart functions (get_rr, clean_rr).

Each one reproduces the MATLAB function it is named after, including the
details that change results: fir1's even order for high-pass filters and its
scaling, filtfilt's edge padding (3 x (filter length - 1) samples, odd
reflection), findpeaks' plateau rule (first sample), inclusive MinPeakDistance
and stable ordering, movmax/movmin window placement for even windows,
prctile/quantile's midpoint plotting positions, mad's default (mean absolute
deviation), trimmean's rounding of the trimmed count, movmedian's shrinking
end windows. Checked against MATLAB R2026a outputs in tests/test_heart_parity.py.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as _sig
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .matlab_utils import matlab_round

__all__ = ['fir1', 'filtfilt', 'hann', 'butter', 'prctile', 'mad', 'trimmean',
           'findpeaks', 'movmax', 'movmin', 'movmedian', 'pchip_fill']


def fir1(order, wn, ftype='low'):
    """MATLAB fir1(order, wn, ftype) with its default (scaled, Hamming) window.

    wn is normalized to Nyquist. A high-pass filter needs an even order: MATLAB
    adds one to an odd order, and so does this function.
    """
    order = int(order)
    if ftype == 'high' and order % 2:
        order += 1
    return _sig.firwin(order + 1, wn, window='hamming', pass_zero=(ftype == 'low'),
                       scale=True)


def filtfilt(b, a, x):
    """MATLAB filtfilt: zero-phase filtering with 3 x (n - 1) samples of odd
    reflection at each end (n = max(len(a), len(b))) and steady-state initial
    conditions. scipy's default pads 3 x n."""
    b = np.atleast_1d(np.asarray(b, float))
    a = np.atleast_1d(np.asarray(a, float))
    nfilt = max(b.size, a.size)
    return _sig.filtfilt(b, a, np.asarray(x, float), padtype='odd',
                         padlen=max(1, 3 * (nfilt - 1)))


def hann(n):
    """MATLAB hann(n): symmetric Hann window."""
    return _sig.windows.hann(int(n), sym=True)


def butter(order, wn, btype=None):
    """MATLAB butter(order, wn): a 2-element wn gives a band-pass filter."""
    wn = np.atleast_1d(np.asarray(wn, float))
    if btype is None:
        btype = 'bandpass' if wn.size == 2 else 'low'
    return _sig.butter(order, wn if wn.size == 2 else wn[0], btype=btype)


def prctile(x, p):
    """MATLAB prctile / quantile (p in percent): linear interpolation between
    sorted values at plotting positions 100 x (i - 0.5) / n, clamped at the
    ends; NaN ignored."""
    x = np.asarray(x, float).ravel()
    x = np.sort(x[~np.isnan(x)])
    p = np.asarray(p, float)
    if x.size == 0:
        return np.full(p.shape, np.nan) if p.ndim else np.nan
    n = x.size
    pos = np.clip(p / 100.0 * n + 0.5, 1, n)      # 1-based
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n)
    out = x[lo - 1] + (pos - lo) * (x[hi - 1] - x[lo - 1])
    return float(out) if out.ndim == 0 else out


def mad(x, flag=0):
    """MATLAB mad(x, flag): flag 0 (default) mean absolute deviation from the
    mean, flag 1 median absolute deviation from the median (unscaled); NaN
    ignored."""
    x = np.asarray(x, float).ravel()
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    if flag:
        return float(np.median(np.abs(x - np.median(x))))
    return float(np.mean(np.abs(x - np.mean(x))))


def trimmean(x, percent):
    """MATLAB trimmean(x, percent), default 'round' option: NaN left out, then
    round(k - eps(k)) values trimmed at each end, k = n x percent / 200 (an
    exact half rounds down); NaN when nothing is left."""
    x = np.sort(np.asarray(x, float).ravel())
    x = x[~np.isnan(x)]
    n = x.size
    k = n * percent / 200.0
    k0 = int(matlab_round(k - np.spacing(k)))
    if n == 0 or k0 >= n / 2:
        return np.nan
    return float(np.mean(x[k0:n - k0]))


def _local_maxima(y):
    """findpeaks' findLocalMaxima: indices of local maxima (the first sample of
    a flat peak) and of every slope change, end samples excluded from maxima."""
    yt = np.concatenate(([np.nan], y, [np.nan]))
    it = np.arange(yt.size)
    fin = ~np.isnan(yt)
    neq = np.concatenate(([0], 1 + np.flatnonzero((yt[:-1] != yt[1:]) & (fin[:-1] | fin[1:]))))
    it = it[neq]
    with np.errstate(invalid='ignore'):
        s = np.sign(np.diff(yt[it]))
        imax = 1 + np.flatnonzero(np.diff(s) < 0)
    # s(1:end-1) ~= s(2:end) is true for NaN
    iany = 1 + np.flatnonzero(~(s[:-1] == s[1:]))
    return it[imax] - 1, it[iany] - 1


def findpeaks(y, min_peak_height=-np.inf, min_peak_distance=0, prominence=False):
    """MATLAB findpeaks(y, 'MinPeakHeight', h, 'MinPeakDistance', d) on a
    vector without +Inf values. Returns 0-based peak indices in ascending
    order, and with prominence=True also their prominences (as the 4th output
    of MATLAB's findpeaks).

    Peaks: local maxima (first sample of a plateau, never the end samples)
    higher than min_peak_height. MinPeakDistance (samples): from the highest
    peak down (ties in index order), each kept peak deletes the others within
    +/- d samples, inclusive. Prominence: height above the higher of the two
    minima between the peak and the nearest higher sample on each side (or
    the signal ends), computed on all peaks before the distance rule.
    """
    y = np.asarray(y, float).ravel()
    if np.any(np.isposinf(y)):
        raise ValueError('findpeaks: +Inf samples are not supported')
    ipk, _ = _local_maxima(y)
    ipk = ipk[y[ipk] > min_peak_height]
    prom = None
    if prominence:
        prom = _sig.peak_prominences(y, ipk)[0] if ipk.size else np.zeros(0)
    if ipk.size and min_peak_distance > 0:
        order = np.argsort(-y[ipk], kind='stable')          # sort(pks,'descend')
        deleted = np.zeros(ipk.size, bool)                   # in position order
        for k in order:
            if deleted[k]:
                continue
            lo = np.searchsorted(ipk, ipk[k] - min_peak_distance, 'left')
            hi = np.searchsorted(ipk, ipk[k] + min_peak_distance, 'right')
            deleted[lo:hi] = True
            deleted[k] = False
        keep = ~deleted
        ipk = ipk[keep]
        if prom is not None:
            prom = prom[keep]
    return (ipk, prom) if prominence else ipk


def movmax(x, k):
    """MATLAB movmax(x, k), shrinking windows at the ends; an even k spans k/2
    samples before and k/2 - 1 after. NaN left out (NaN for a window of NaN
    only), as MATLAB."""
    return _mov_ext(np.asarray(x, float), int(k), maximum_filter1d, -np.inf)


def movmin(x, k):
    """MATLAB movmin(x, k), as movmax."""
    return _mov_ext(np.asarray(x, float), int(k), minimum_filter1d, np.inf)


def _mov_ext(x, k, filt, fill):
    nan = np.isnan(x)
    if not nan.any():
        return filt(x, k, mode='constant', cval=fill)
    out = filt(np.where(nan, fill, x), k, mode='constant', cval=fill)
    out[maximum_filter1d((~nan).astype(np.int8), k, mode='constant', cval=0) == 0] = np.nan
    return out


def movmedian(x, k):
    """MATLAB movmedian(x, k) for odd k, shrinking windows at the ends (for
    short series: beats, not samples)."""
    x = np.asarray(x, float).ravel()
    n, h = x.size, (int(k) - 1) // 2
    if int(k) % 2 == 0:
        raise ValueError('movmedian: only odd windows are implemented')
    return np.array([np.median(x[max(0, i - h):min(n, i + h + 1)]) for i in range(n)])


def pchip_fill(x):
    """Non-finite samples: interp1(t(ok), x(ok), t(~ok), 'pchip') between
    finite samples, the nearest finite value before the first and after the
    last (get_RR.m fill_nonfinite, get_sqi_ecg.m); one finite sample: all
    set to it."""
    from scipy.interpolate import PchipInterpolator
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        good = np.flatnonzero(~bad)
        if good.size < 2:
            x[:] = x[good[0]]
            return x
        t = np.arange(x.size, dtype=float)
        x[bad] = PchipInterpolator(t[good], x[good], extrapolate=False)(t[bad])
        x[:good[0]] = x[good[0]]
        x[good[-1] + 1:] = x[good[-1]]
    return x
