"""resting_iaf - Individual alpha frequency (peak and centre of gravity) of
resting EEG, and get_freqBounds (the same method for any band).

Python port of restingIAF.m (Corcoran et al., 2018; the copy in BrainBeats
functions/, with its local findF1/findF2) and of BrainBeats get_freqBounds.m
with the standalone findF1.m/findF2.m (which return NaN when no bound is
found). Each channel: pwelch (Hamming window of tlen = 4*Fs samples, 50%
overlap, nfft max(256, 2^nextpow2(tlen))), truncated to the bins nearest
fRange, normalized by its mean; minPow = the polyfit(f, log10(pxx), 1) line
plus mpow times its prediction bound (polyval's delta); Savitzky-Golay
smoothing and derivatives (conv 'same', zero-padded ends); peak and bounds
from the derivatives' zero crossings. Bin indices are 1-based inside this
module, as in MATLAB.

Where MATLAB stops with an error (a bound search that finds no crossing in
restingIAF: its f1 or f2 is then 0 and f(0) fails; no inflection before or
after the peak: min1 or min2 undefined), this port raises.

Copyright (C) Andrew W. Corcoran 2016-2018 (restingIAF); BrainBeats
get_freqBounds Cedric Cannard 2023; Python port 2026.
"""
from __future__ import annotations

import math

import numpy as np

from .mlmath import nextpow2, round_int
from .mlspec import conv_same, dsearchn1, polyfit1_minpow, pwelch, sgolay_g, window

_trapezoid = getattr(np, 'trapezoid', None) or np.trapz   # NumPy < 2: trapz

__all__ = ['resting_iaf', 'get_freqBounds', 'findF1', 'findF2']


def _v(a, k):
    """MATLAB a(k), k 1-based."""
    return a[int(k) - 1]


def _sgf_diff(x, Fw, poly, Fs, tlen):
    """sgfDiff: smoothed signal and its first two derivatives."""
    G = sgolay_g(poly, Fw)
    dt = Fs / tlen
    return [conv_same(x, math.factorial(p) / (-dt) ** p * G[:, p]) for p in range(3)]


def _sortrows(rows, col, descending=False):
    """MATLAB sortrows(A, col) / sortrows(A, -col) (stable), col 0-based."""
    return sorted(rows, key=lambda r: -r[col] if descending else r[col])


def _less_than1(seg):
    if len(seg) < 2:
        raise ValueError('Length of 1st derivative segment < 2')
    return bool(np.all(np.abs(seg) < 1))


def _peak_search(d0, d1, f, lo, hi):
    """Downward zero crossings of d1 at bins lo..hi (1-based, inclusive):
    rows [count, bin, freq, power]."""
    rows = []
    for k in range(lo, hi + 1):
        if np.sign(_v(d1, k)) > np.sign(_v(d1, k + 1)):
            maxim = k if _v(d0, k) >= _v(d0, k + 1) else k + 1
            rows.append([len(rows) + 1, maxim, _v(f, maxim), _v(d0, maxim)])
    return rows


def _primary(rows, minPow, mdiff):
    """(peakF, peakBin, subBin) as restingIAF's peakBounds / get_freqBounds;
    rows are re-sorted by power when there are several (as MATLAB's negZ)."""
    if not rows:
        return np.nan, None, np.nan
    if len(rows) == 1:
        r = rows[0]
        if math.log10(r[3]) > _v(minPow, r[1]):
            return r[2], r[1], None
        return np.nan, None, np.nan
    rows[:] = _sortrows(rows, 3, descending=True)
    if math.log10(rows[0][3]) > _v(minPow, rows[0][1]):
        if rows[0][3] * (1 - mdiff) > rows[1][3]:
            return rows[0][2], rows[0][1], None
        return np.nan, None, rows[0][1]
    return np.nan, None, np.nan


def _neighbour(rows, d0, minPow, b, descending):
    """findF1/findF2's left-/right-most peak passing the relaxed criterion."""
    if len(rows) <= 1:
        return b
    srt = _sortrows(rows, 2, descending=descending)
    for z in srt:
        # minPow at the bin of the first sorted row (sic, as MATLAB)
        if math.log10(z[3]) > _v(minPow, srt[0][1]) or z[3] > 0.5 * _v(d0, b):
            return z[1]
    return b


def _min3(d0, k):
    vals = np.abs([_v(d0, k - 1), _v(d0, k), _v(d0, k + 1)])
    return k - 1 + int(np.argmin(vals))


def _find_f1(f, d0, d1, rows, minPow, slen, b, standalone):
    left = _neighbour(rows, d0, minPow, b, False)
    pos = []
    n = len(d1)
    for k in range(2, left):
        if np.sign(_v(d1, k)) < np.sign(_v(d1, k + 1)):
            m = _min3(d0, k)
            pos.append([len(pos) + 1, m, _v(f, m)])
        elif abs(_v(d1, k)) < 1:
            end = min(k + slen, n) if standalone else k + slen
            if _less_than1(d1[k:end]):
                pos.append([len(pos) + 1, k, _v(f, k)])
    if not pos:
        if standalone:
            return np.nan, np.nan
        return 0, 0.0                       # MATLAB: zeros(1,4) -> bin 0
    if len(pos) > 1:
        pos = _sortrows(pos, 2, descending=True)
    return pos[0][1], pos[0][2]


def _find_f2(f, d0, d1, rows, minPow, slen, b, standalone):
    right = _neighbour(rows, d0, minPow, b, True)
    pos = []
    n = len(d1)
    for k in range(right + 1, n - slen + 1):
        if np.sign(_v(d1, k)) < np.sign(_v(d1, k + 1)):
            m = _min3(d0, k)
            pos.append([len(pos) + 1, m, _v(f, m)])
        elif abs(_v(d1, k)) < 1 and _less_than1(d1[k:k + slen]):
            pos.append([len(pos) + 1, k, _v(f, k)])
    if not pos:
        if standalone:
            return np.nan, np.nan
        return 0, 0.0
    return pos[0][1], pos[0][2]


def findF1(f, d0, d1, negZ, minPow, slen, bin_):
    """Standalone findF1.m: (bin, frequency) of the lower bound (1-based bin;
    NaN when none)."""
    return _find_f1(np.asarray(f, float), np.asarray(d0, float), np.asarray(d1, float),
                    [list(r) for r in negZ], np.asarray(minPow, float), slen, bin_, True)


def findF2(f, d0, d1, negZ, minPow, slen, bin_):
    """Standalone findF2.m: (bin, frequency) of the upper bound (1-based bin;
    NaN when none)."""
    return _find_f2(np.asarray(f, float), np.asarray(d0, float), np.asarray(d1, float),
                    [list(r) for r in negZ], np.asarray(minPow, float), slen, bin_, True)


def _peak_bounds(d0, d1, d2, f, w, minPow, mdiff, fres):
    """restingIAF peakBounds: peakF, f1, f2 (1-based bins), Qf."""
    lo = int(np.argmin(np.abs(f - w[0]))) + 1
    hi = int(np.argmin(np.abs(f - w[1]))) + 1
    rows = _peak_search(d0, d1, f, lo - 1, hi + 1)
    peakF, peakBin, subBin = _primary(rows, minPow, mdiff)
    slen = int(round_int(1 / fres))
    if np.isnan(peakF) and np.isnan(subBin):
        return np.nan, np.nan, np.nan, np.nan
    if np.isnan(peakF):
        f1, _ = _find_f1(f, d0, d1, rows, minPow, slen, subBin, False)
        f2, _ = _find_f2(f, d0, d1, rows, minPow, slen, subBin, False)
        return np.nan, f1, f2, np.nan
    f1, _ = _find_f1(f, d0, d1, rows, minPow, slen, peakBin, False)
    f2, _ = _find_f2(f, d0, d1, rows, minPow, slen, peakBin, False)
    min1 = None
    for k in range(1, peakBin):
        if np.sign(_v(d2, k)) > np.sign(_v(d2, k + 1)):
            min1 = k if abs(_v(d2, k)) <= abs(_v(d2, k + 1)) else k + 1
    min2 = None
    for k in range(peakBin + 1, len(d2)):
        if np.sign(_v(d2, k)) < np.sign(_v(d2, k + 1)):
            min2 = k if abs(_v(d2, k)) <= abs(_v(d2, k + 1)) else k + 1
            break
    if min1 is None or min2 is None:
        raise ValueError('restingIAF: no inflection point on one side of the alpha peak '
                         "(MATLAB stops here: 'min1'/'min2' undefined).")
    seg = slice(min1 - 1, min2)
    Q = float(_trapezoid(d0[seg], f[seg]))
    return peakF, f1, f2, Q / (min2 - min1)


def resting_iaf(data, nchan, cmin, fRange, Fs, w, Fw, k, mpow=1, mdiff=0.20,
                taper='hamming', tlen=None, tover=None, nfft=None, norm=True):
    """MATLAB [pSum, pChans, f] = restingIAF(data, nchan, cmin, fRange, Fs, w,
    Fw, k). Returns (pSum, pChans, f): pSum with paf, pafStd, muSpec, cog,
    cogStd, pSel, gSel, iaw (1-based bins); pChans a dict of per-channel
    arrays (peaks, f1, f2 as 1-based bins, Qf, gravs, selP, selG, d0
    bins x channels, minPow)."""
    X = np.atleast_2d(np.asarray(data, float))
    if tlen is None:
        tlen = Fs * 4
    tlen = int(tlen)
    peaks, F1, F2, QF, D0, MP = [], [], [], [], [], []
    f = None
    for kx in range(int(nchan)):
        x = X[kx]
        if np.isnan(x).any():
            raise NotImplementedError('resting_iaf: channels with NaN are not supported.')
        pxx, ff = pwelch(x, window(taper, tlen), tover, nfft, Fs)
        frex = slice(dsearchn1(ff, fRange[0]), dsearchn1(ff, fRange[1]) + 1)
        f = ff[frex]
        pxx = pxx[frex]
        if norm:
            pxx = pxx / pxx.mean()
        minPow = polyfit1_minpow(f, np.log10(pxx), mpow)
        d0, d1, d2 = _sgf_diff(pxx, Fw, k, Fs, tlen)
        fres = Fs / 2.0 ** nextpow2(tlen)
        pk, f1, f2, qf = _peak_bounds(d0, d1, d2, f, w, minPow, mdiff, fres)
        peaks.append(pk); F1.append(f1); F2.append(f2); QF.append(qf)
        D0.append(d0); MP.append(minPow)
    peaks, F1, F2, QF = (np.asarray(v, float) for v in (peaks, F1, F2, QF))
    D0 = np.column_stack(D0)

    # chanGravs
    t1 = F1[~np.isnan(F1)]
    t2 = F2[~np.isnan(F2)]
    if np.any(t1 == 0) or np.any(t2 == 0):
        raise IndexError('restingIAF: a bound search found no crossing (index 0 in MATLAB).')
    if t1.size == 0 or t2.size == 0:
        gravs = np.full(D0.shape[1], np.nan)          # MATLAB: cogs NaN
        mf1 = mf2 = None
        if t1.size:
            mf1 = dsearchn1(f, np.mean(f[t1.astype(int) - 1])) + 1
        if t2.size:
            mf2 = dsearchn1(f, np.mean(f[t2.astype(int) - 1])) + 1
    else:
        mf1 = dsearchn1(f, np.mean(f[t1.astype(int) - 1])) + 1
        mf2 = dsearchn1(f, np.mean(f[t2.astype(int) - 1])) + 1
        seg = slice(mf1 - 1, mf2)
        gravs = np.nansum(D0[seg] * f[seg, None], axis=0) / D0[seg].sum(axis=0)
    selG = ~np.isnan(F1)

    # chanMeans
    selP = ~np.isnan(peaks)
    with np.errstate(invalid='ignore', divide='ignore'):
        wts = QF / np.nanmax(QF) if np.isfinite(QF).any() else QF * np.nan
    pSum = {}
    if selP.sum() < cmin:
        pSum.update(paf=np.nan, pafStd=np.nan, muSpec=np.nan)
    else:
        pSum['paf'] = np.nansum(peaks * wts) / np.nansum(wts)
        pSum['pafStd'] = np.nanstd(peaks, ddof=1)
        pSum['muSpec'] = np.nansum(D0 * wts[None, :], axis=1) / np.nansum(wts)
    if selG.sum() < cmin:
        pSum.update(cog=np.nan, cogStd=np.nan)
    else:
        pSum['cog'] = float(np.nanmean(gravs))
        pSum['cogStd'] = float(np.nanstd(gravs, ddof=1))
    pSum.update(pSel=int(selP.sum()), gSel=int(selG.sum()), iaw=(mf1, mf2))
    pChans = {'peaks': peaks, 'f1': F1, 'f2': F2, 'Qf': QF, 'gravs': gravs,
              'selP': selP, 'selG': selG, 'd0': D0, 'minPow': np.column_stack(MP)}
    return pSum, pChans, f


def get_freqBounds(pwr, f, fs, w, winSize, mpow):
    """BrainBeats get_freqBounds.m: ([lower upper] Hz, peak Hz) of a band
    from the spectrum's shape (NaN where not found)."""
    pwr = np.asarray(pwr, float).ravel()
    pwr = pwr / pwr.mean()
    f = np.asarray(f, float).ravel()
    fres = f[1] - f[0]
    Fw = 2 * math.floor(2.69 / fres / 2) + 1
    Fw = max(Fw, 5)
    k = min(5, Fw - 2)
    mdiff = .2
    minPow = polyfit1_minpow(f, np.log10(pwr), mpow)
    d0, d1, _ = _sgf_diff(pwr, Fw, k, fs, winSize)
    lo = int(np.argmin(np.abs(f - w[0]))) + 1
    hi = int(np.argmin(np.abs(f - w[1]))) + 1
    rows = _peak_search(d0, d1, f, max(lo - 1, 1), min(hi + 1, len(d1) - 1))
    peak, peakBin, subBin = _primary(rows, minPow, mdiff)
    slen = int(round_int(1 / fres))
    if np.isnan(peak) and np.isnan(subBin):
        return np.array([np.nan, np.nan]), peak
    b = subBin if np.isnan(peak) else peakBin
    _, pos1 = _find_f1(f, d0, d1, rows, minPow, slen, b, True)
    _, pos2 = _find_f2(f, d0, d1, rows, minPow, slen, b, True)
    return np.array([pos1, pos2], float), peak
