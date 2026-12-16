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
           'findpeaks', 'movmax', 'movmin', 'movmedian', 'movmean', 'pchip_fill', 'interp1']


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


_FFT_MIN_TAPS = 200     # FIR filters this long or longer are applied by FFT


def filtfilt(b, a, x):
    """MATLAB filtfilt: zero-phase filtering with 3 x (n - 1) samples of odd
    reflection at each end (n = max(len(a), len(b))) and steady-state initial
    conditions. scipy's default pads 3 x n.

    Each row of x is filtered (a vector: the vector). Through an FIR filter of
    200 taps or more (a = 1: get_RR's high-pass filters), it is convolved by FFT (overlap-add) instead of scipy's
    direct convolution, with the steady-state initial conditions in closed form
    (the input before the first sample held at its value) instead of a dense
    (n - 1)-square solve. On 300-s synthetic ECGs at 130-1000 Hz the output was
    within 2e-15 of the signal's range of the direct filter's (with an offset of
    1e4 times the range, 1e-11: float64's resolution of the offset signal), 4x
    faster for the 1000-Hz ECG high-pass (1001 taps), 55x for the PPG's 0.5-Hz
    one (4001 taps); shorter filters were not faster by FFT."""
    b = np.atleast_1d(np.asarray(b, float))
    a = np.atleast_1d(np.asarray(a, float))
    x = np.asarray(x, float)
    nfilt = max(b.size, a.size)
    padlen = max(1, 3 * (nfilt - 1))
    if a.size == 1 and b.size >= _FFT_MIN_TAPS:
        if x.shape[-1] <= padlen:          # scipy's message
            raise ValueError('The length of the input vector x must be greater than '
                             f'padlen, which is {padlen}.')
        return _fir_filtfilt(b / a[0], x, padlen)
    return _sig.filtfilt(b, a, x, padtype='odd', padlen=padlen)


def filtfilt_sos(sos, g, x):
    """MATLAB filtfilt(sos, g, x) (R2026a): each second-order section in turn,
    forward and backward, with 3 x the whole filter's order of odd reflection
    at each end and steady-state initial conditions; the gain g scales the
    first section's numerator."""
    sos = np.array(sos, float, ndmin=2)
    sos[0, :3] *= g
    padlen = max(1, 3 * 2 * sos.shape[0])
    y = np.asarray(x, float)
    for s in sos:
        y = _sig.filtfilt(s[:3] / s[3], s[3:] / s[3], y, padtype='odd', padlen=padlen)
    return y


def _fir_filtfilt(b, x, padlen):
    """filtfilt of each row of x by the FIR filter b (a = 1), by FFT."""
    # center on the mid-range, so the FFT's rounding scales with the signal's
    # range, not its offset; a constant c comes out as c * sum(b)^2
    c = 0.5 * (x.min(axis=-1, keepdims=True) + x.max(axis=-1, keepdims=True))
    xc = x - c
    ext = np.concatenate((2 * xc[..., :1] - xc[..., padlen:0:-1], xc,
                          2 * xc[..., -1:] - xc[..., -2:-padlen - 2:-1]), axis=-1)      # odd reflection
    y = _fir_steady(b, ext)
    y = _fir_steady(b, y[..., ::-1])[..., ::-1]
    g = b.sum()
    return y[..., padlen:-padlen] + c * g * g


def _fir_steady(b, x):
    """lfilter(b, 1, x, zi=lfilter_zi(b, 1) * x[0]): the FIR filter's steady
    state for x[0] is the input before the first sample held at x[0]."""
    xx = np.concatenate((np.repeat(x[..., :1], b.size - 1, axis=-1), x), axis=-1)
    return _sig.oaconvolve(xx, b.reshape((1,) * (x.ndim - 1) + (-1,)), mode='valid', axes=-1)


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


def findpeaks(y, min_peak_height=-np.inf, min_peak_distance=0, prominence=False,
              min_peak_prominence=0):
    """MATLAB findpeaks(y, 'MinPeakHeight', h, 'MinPeakDistance', d,
    'MinPeakProminence', p) on a vector without +Inf values. Returns 0-based peak indices in ascending
    order, and with prominence=True also their prominences (as the 4th output
    of MATLAB's findpeaks).

    Peaks: local maxima (first sample of a plateau, never the end samples)
    higher than min_peak_height. MinPeakDistance (samples): from the highest
    peak down (ties in index order), each kept peak deletes the others within
    +/- d samples, inclusive. Prominence: height above the higher of the two
    minima between the peak and the nearest higher sample on each side (or
    the signal ends), computed on all peaks; peaks below min_peak_prominence
    are dropped before the distance rule.
    """
    y = np.asarray(y, float).ravel()
    if np.any(np.isposinf(y)):
        raise ValueError('findpeaks: +Inf samples are not supported')
    ipk, _ = _local_maxima(y)
    ipk = ipk[y[ipk] > min_peak_height]
    prom = None
    if prominence or min_peak_prominence > 0:
        prom = _sig.peak_prominences(y, ipk)[0] if ipk.size else np.zeros(0)
        keep = prom >= min_peak_prominence
        ipk, prom = ipk[keep], prom[keep]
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
    k = int(k)
    n, h = x.size, (k - 1) // 2
    if k % 2 == 0:
        raise ValueError('movmedian: only odd windows are implemented')
    out = np.empty(n)
    if n >= k:      # full windows at once, the shrinking ones at the ends one by one
        out[h:n - h] = np.median(np.lib.stride_tricks.sliding_window_view(x, k), axis=1)
        ends = [*range(h), *range(n - h, n)]
    else:
        ends = range(n)
    for i in ends:
        out[i] = np.median(x[max(0, i - h):min(n, i + h + 1)])
    return out


def movmean(x, k):
    """MATLAB movmean(x, k) of a vector, shrinking windows at the ends; an even k
    spans k/2 samples before and k/2 - 1 after."""
    x = np.asarray(x, float).ravel()
    k = int(k)
    i = np.arange(x.size)
    lo = np.maximum(i - k // 2, 0)
    hi = np.minimum(i + (k - 1) // 2 + 1, x.size)
    cs = np.concatenate(([0.0], np.cumsum(x)))
    return (cs[hi] - cs[lo]) / (hi - lo)


def interp1(x, v, xq, method='linear'):
    """MATLAB interp1(x, v, xq, method, NaN): 'linear', 'pchip', 'spline'
    (not-a-knot), 'next' or 'previous', NaN outside x (increasing). As MATLAB,
    NaN values of v are left out for pchip and spline."""
    x = np.asarray(x, float).ravel()
    v = np.asarray(v, float).ravel()
    xq = np.asarray(xq, float)
    out = np.full(xq.shape, np.nan)
    if method in ('pchip', 'spline'):
        ok = ~np.isnan(v)
        x, v = x[ok], v[ok]
    if x.size < 2:
        return out
    with np.errstate(invalid='ignore'):
        q = (xq >= x[0]) & (xq <= x[-1])
    if method == 'linear':
        out[q] = np.interp(xq[q], x, v)
    elif method == 'next':
        out[q] = v[np.searchsorted(x, xq[q], 'left')]
    elif method == 'previous':
        out[q] = v[np.searchsorted(x, xq[q], 'right') - 1]
    else:
        from scipy.interpolate import CubicSpline, PchipInterpolator
        out[q] = (PchipInterpolator if method == 'pchip' else CubicSpline)(x, v)(xq[q])
    return out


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
