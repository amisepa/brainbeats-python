"""get_sqi_ppg - PPG signal quality index per beat, from beat-template correlation.

Python port of BrainBeats functions/get_sqi_ppg.m: Qiao Li's PPG_SQI_buf and
template_pleth (2011; PhysioNet Cardiovascular Signal Toolbox, edits by
A. Vest and G. Da Poian 2017; GNU GPL v3 or later).

The signal is processed in 30-s windows. In each window a beat template is
built (template_pleth: its length is the autocorrelation peak closest to the
median beat interval, valid between 0.2 and 3 s; a second template averages
the beats correlating > 0.8 with the first and replaces it when more than
half the beats do). Each beat is then scored 0-100 by
  1. direct correlation with the template (template-length samples),
  2. correlation after cubic-spline resampling of the beat to the template
     length,
  3. correlation after dynamic time warping (piecewise-linear approximation
     of template and beat, DTW of the segment slopes, spline redrawing),
  4. clipping: share of samples whose slope is above 5 % of the beat range
     per second.
A beat is 'E' (excellent) when all four are >= 90, 'A' (acceptable) when
three are >= 90, or the median of the first three >= 80 with the first >= 50
and the fourth >= 70, or all >= 70; otherwise 'Q'. If a window's template is
invalid, the previous window's template is used.

Outputs as MATLAB: sqi (beats, 0-1) = round(mean of measures 1-3)/100, NaN
for beats never scored; sqi_mu (windows) = mean of all four measures (0-100),
NaN for windows not scored; annot = one label per beat ('Q' by default). A
beat skipped inside a scored window (MATLAB leaves an empty cell, dropped when
the labels are concatenated) gets '' and sqi 0, as in MATLAB.

Sample indices are 0-based here (MATLAB 1-based); all index arithmetic is done
on the 1-based values, so window membership and segment bounds are MATLAB's.

MATLAB semantics reproduced where they decide the result: the colon operator
(mlmath.colon: element count, end-point snapping and values, used for every
resampling grid), int8 conversion (round half away from zero, NaN -> 0),
min/max ignoring NaN in the DTW, first-index ties, unique's first occurrence,
corrcoef's formula, detrend (linear) and xcorr (FFT on a 7-smooth length).
Splines are not-a-knot cubic splines with extrapolation (MATLAB spline,
griddedInterpolant and interp1 'spline'; 2 points linear, 3 a parabola).
Residual differences are rounding (~1e-15) in the correlations, which change
a 0-100 score only when c*100 falls within that of a .5 boundary. Checked
2026-12 against MATLAB R2026a on 75 recordings (sample data at 128-500 Hz,
64 ds003838 at 1000 Hz; 23 653 beats): labels, sqi and sqi_mu identical.

The piecewise linear approximation is vectorised over candidate line ends
(same arithmetic as the loop; the original rescans the tail after the last
breakpoint once per sample); a 3-min recording at 1000 Hz takes ~2 s.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.linalg import lapack

from .mlmath import colon

__all__ = ['get_sqi_ppg']



# --------------------------------------------------------------------------
# MATLAB semantics
# --------------------------------------------------------------------------

def _colon(a, d, b):
    """MATLAB a:d:b (mlmath.colon: count, end-point snapping and values as the
    builtin, checked on 3000 ranges of R2026a)."""
    return colon(a, d, b)


def _seg(x, i, j):
    """MATLAB x(i:j) for integer-valued i, j (1-based, inclusive); raises
    where MATLAB's indexing errors."""
    i = int(i)
    j = int(math.floor(j))
    if j < i:
        return x[0:0]
    if i < 1 or j > x.size:
        raise ValueError(f'get_sqi_ppg: index {i}:{j} out of bounds for {x.size} '
                         'samples (MATLAB: index exceeds the array).')
    return x[i - 1:j]


def _int8(v):
    """MATLAB int8(v) for a scalar double: round half away from zero,
    saturate, NaN -> 0. Returned as a float (sqimatrix is double)."""
    if math.isnan(v):
        return 0.0
    r = math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5)
    return float(min(127, max(-128, r)))


def _corrcoef(x, y):
    """corrcoef(x, y)(1,2) as MATLAB's correl: cov, then r./d./d', averaged
    with its transpose, clipped to [-1, 1]."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    if x.size != y.size:
        raise ValueError('get_sqi_ppg: corrcoef inputs differ in length (MATLAB: '
                         'X and Y must have the same number of elements).')
    m = x.size
    if m == 0:
        return np.nan
    X = np.column_stack((x, y))
    xc = X - X.sum(axis=0) / m
    c = (xc.T @ xc) / (m - 1 if m > 1 else m)
    d = np.sqrt(np.diag(c))
    with np.errstate(invalid='ignore', divide='ignore'):
        r12 = c[0, 1] / d[0] / d[1]
        r21 = c[1, 0] / d[1] / d[0]
    r = (r12 + r21) / 2
    if abs(r) > 1:
        r = math.copysign(1.0, r)
    return float(r)


def _spline(x, y, xq):
    """Not-a-knot cubic spline through (x, y), evaluated (and extrapolated)
    at xq: MATLAB spline / griddedInterpolant / interp1 'spline'."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.size < 2:
        raise ValueError('get_sqi_ppg: spline interpolation needs at least two '
                         'points (MATLAB errors).')
    if x.size != y.size:
        raise ValueError('get_sqi_ppg: spline grid and values differ in length '
                         '(MATLAB errors).')
    xq = np.asarray(xq, float)
    n = x.size
    dx = np.diff(x)
    divdif = np.diff(y) / dx
    if n == 2:                                   # straight line
        return (xq - x[0]) * divdif[0] + y[0]
    if n == 3:                                   # parabola (spline.m)
        c2 = (divdif[1] - divdif[0]) / (x[2] - x[0])
        c1 = divdif[0] - c2 * dx[0]
        xs = xq - x[0]
        return (xs * c2 + c1) * xs + y[0]
    # slopes from the not-a-knot tridiagonal system (spline.m), solved with
    # LAPACK's tridiagonal solver as MATLAB's sparse backslash
    b = np.empty(n)
    b[1:n - 1] = 3 * (dx[1:n - 1] * divdif[:n - 2] + dx[:n - 2] * divdif[1:n - 1])
    x31 = x[2] - x[0]
    xn = x[n - 1] - x[n - 3]
    b[0] = ((dx[0] + 2 * x31) * dx[1] * divdif[0] + dx[0] ** 2 * divdif[1]) / x31
    b[n - 1] = (dx[n - 2] ** 2 * divdif[n - 3]
                + (2 * xn + dx[n - 2]) * dx[n - 3] * divdif[n - 2]) / xn
    diag = np.empty(n)
    diag[0] = dx[1]
    diag[1:n - 1] = 2 * (dx[1:n - 1] + dx[:n - 2])
    diag[n - 1] = dx[n - 3]
    lower = np.append(dx[1:n - 1], xn)
    upper = np.insert(dx[:n - 2], 0, x31)
    s = lapack.dgtsv(lower, diag, upper, b[:, None])[3][:, 0]
    # piecewise cubic (pwch) evaluated as ppval, extrapolating at the ends
    dzzdx = (divdif - s[:-1]) / dx
    dzdxdx = (s[1:] - divdif) / dx
    c3 = (dzdxdx - dzzdx) / dx
    c2 = 2 * dzzdx - dzdxdx
    k = np.searchsorted(x[1:-1], xq, side='right')
    xs = xq - x[k]
    return ((xs * c3[k] + c2[k]) * xs + s[k]) * xs + y[k]


def _clip0(c):
    """c, or 0 if negative (NaN kept, as MATLAB's if c < 0, c = 0)."""
    return 0.0 if c < 0 else c


def _median3(v):
    return sorted(v)[1]


def _detrend(x):
    """MATLAB detrend(x) (linear): least-squares line on (0:N-1)/(N-1)."""
    n = x.size
    s = np.arange(n, dtype=float)
    a = s / s[-1] if n > 1 and s[-1] != 0 else s
    W = np.column_stack((a, np.ones(n)))
    p = np.linalg.lstsq(W, x, rcond=None)[0]
    return x - W @ p


def _xcorr_pos(x):
    """xcorr(x) at lags 0..N-1 as MATLAB computes it: FFT on the smallest
    2-3-5-7-smooth length >= 2N, inverse of |X|^2."""
    m = x.size
    m2 = 2 * m
    while True:
        r = m2
        for p in (2, 3, 5, 7):
            while r > 1 and r % p == 0:
                r //= p
        if r == 1:
            break
        m2 += 1
    X = np.fft.rfft(x, m2)
    return np.fft.irfft(np.abs(X) ** 2, m2)[:m]


# --------------------------------------------------------------------------
# Template (template_pleth)
# --------------------------------------------------------------------------

def _template_pleth(wave, anntime, temp_ahead, samp_freq):
    """[template, t2, valid] of template_pleth.m (1-based anntime). Templates
    are None where MATLAB returns []; valid is 0, 1 or 3."""
    bb_interval_min = samp_freq * 60 / 300
    bb_interval_max = samp_freq * 60 / 20
    normal_beat_percent_threshold = 0.5

    # autocorrelation peaks (lags 1..len-2), as the basic period candidates
    y = _xcorr_pos(_detrend(wave))
    ln = wave.size
    lena = anntime.size
    if ln >= 3:
        k = np.arange(1, ln - 1)
        peakp = k[(y[k] > y[k - 1]) & (y[k] > y[k + 1])]
    else:
        peakp = np.zeros(0, dtype=np.int64)
    if peakp.size < 1 or lena < 1:
        return None, None, 0

    p0 = 1
    i = anntime[p0 - 1]
    while i - temp_ahead < 1:
        p0 += 1
        if p0 > lena:
            # template_pleth returns without t2: the caller errors in MATLAB
            raise ValueError('get_sqi_ppg: no beat inside the window (MATLAB: '
                             'output argument t2 not assigned).')
        i = anntime[p0 - 1]
    if p0 + 1 >= lena:
        return None, None, 0

    median_bi = np.median(np.diff(anntime[p0 - 1:]))
    if np.isnan(median_bi):
        return None, None, 0
    i = int(np.argmin(np.abs(peakp - median_bi))) + 1   # index of the peak (1-based)
    cycle = int(peakp[i - 1])

    valid = 1
    if cycle > bb_interval_max or cycle < bb_interval_min:
        return np.zeros(cycle), np.zeros(cycle), 0

    n = 0
    invalidn = 0
    # (as the original: the first beat summed starts at the peak index i)
    if anntime[p0] - anntime[p0 - 1] > 0:
        d1 = _seg(wave, i - temp_ahead, i + cycle - 1).copy()
        n = 1
    else:
        invalidn += 1
        d1 = np.zeros(cycle + temp_ahead)
    p0 += 1
    if p0 < lena - 1:
        i = anntime[p0 - 1]
        n = 1
        invalidn = 0
        while i < ln - cycle and p0 < lena - 1:
            if anntime[p0] - anntime[p0 - 1] > 0:
                d1 = d1 + _seg(wave, i - temp_ahead, i + cycle - 1)
                n += 1
            else:
                invalidn += 1
            p0 += 1
            i = anntime[p0 - 1]
        d1 = d1 / n
        if n / (n + invalidn) < normal_beat_percent_threshold:
            valid = 0
    else:
        valid = 0

    # second template: beats correlating > 0.8 with the first
    d2 = np.float64(0.0)
    if valid:
        p0 = 2
        i = anntime[p0 - 1]
        n = 0
        while i < ln - cycle and p0 < lena - 1:
            beat = _seg(wave, i - temp_ahead, i + cycle - 1)
            if _corrcoef(d1, beat) > 0.8:
                d2 = d2 + beat
                n += 1
            p0 += 1
            i = anntime[p0 - 1]
        with np.errstate(invalid='ignore', divide='ignore'):
            d2 = d2 / np.float64(n)
        if n > lena * normal_beat_percent_threshold:
            valid = 3
    return d1, np.atleast_1d(d2), valid


# --------------------------------------------------------------------------
# Dynamic time warping (PLA, simmx_dtw, dp_dtw, draw_dtw)
# --------------------------------------------------------------------------

_PLA_SHORT = 12   # lines up to this length are scanned with a scalar loop


def _pla_break(x, xl, i, s, th):
    """End (1-based) of the PLA line starting at sample i, or None when it
    reaches the last sample without exceeding the threshold.

    PLA.m grows the line i -> e by s samples at a time (e = i+s, i+2s, ...,
    capped at n); each time it checks every sample j in (i, e] for
    |x(j) - x(i) - (x(e)-x(i))*(j-i)/(e-i)| > th. At the first sample j0
    that exceeds it, the line is cut at j0 and rescanned from i+1, until a
    scan is clean; that end is the breakpoint. Same arithmetic as PLA.m,
    vectorised over the candidate ends (blocks of growing size).
    """
    n = x.size
    xi = xl[i - 1]

    def first_exceed(e):
        """First j in (i, e] off the line i -> e by more than th (scalar
        loop, for short lines), or None."""
        distance = xl[e - 1] - xi
        for j in range(i + 1, e + 1):
            if abs(xl[j - 1] - xi - (distance * (j - i) / (e - i))) > th:
                return j
        return None

    # candidate ends i+s, i+2s, ... (< n), then n: short ones one by one
    hit = None
    e = i + s if i + s < n else n
    while True:
        if e - i > _PLA_SHORT:
            ends = np.append(np.arange(e, n, s), n)   # the rest, vectorised
            break
        hit = first_exceed(e)
        if hit is not None or e >= n:
            ends = np.zeros(0, dtype=np.int64)
            break
        e = e + s if e + s < n else n
    start = 0
    block = 32
    while hit is None and start < ends.size:
        E = ends[start:start + block]
        J = np.arange(i + 1, E[-1] + 1)
        dist = x[E - 1] - xi
        dc = (x[J - 1] - xi)[None, :] - (dist[:, None] * (J - i)[None, :]) / (E - i)[:, None]
        ex = (np.abs(dc) > th) & (J[None, :] <= E[:, None])
        rows = ex.any(axis=1)
        if rows.any():
            r = int(np.argmax(rows))
            hit = int(J[np.argmax(ex[r])])
            break
        start += block
        block *= 2
    if hit is None:
        return None
    e = hit
    while True:                       # cut at the first exceeding sample
        if e - i <= _PLA_SHORT:
            j = first_exceed(e)
            if j is None:
                return e
            e = j
            continue
        J = np.arange(i + 1, e + 1)
        dc = (x[J - 1] - xi) - ((x[e - 1] - xi) * (J - i)) / (e - i)
        ex = np.abs(dc) > th
        if not ex.any():
            return e
        e = int(J[np.argmax(ex)])


def _pla(inp, s=1, th=1):
    """Piecewise linear approximation (PLA.m, after Vullings): breakpoints
    (1-based). As the original, when a line reaches the end without a break
    the next line starts one sample later (not at the previous breakpoint)."""
    x = np.asarray(inp, dtype=float)
    xl = x.tolist()
    n = x.size
    pla = [1]
    i = 1
    while i < n:
        e = _pla_break(x, xl, i, s, th)
        if e is None:
            i += 1
        else:
            pla.append(e)
            i = e
    pla.append(n)
    return np.asarray(pla, dtype=np.int64)


def _segment_slopes(y, pla):
    slope = np.zeros(pla.size)
    slope[1:] = (y[pla[1:] - 1] - y[pla[:-1] - 1]) / (pla[1:] - pla[:-1])
    return slope


def _dp_dtw(M):
    """Min-cost path through M (Dan Ellis' dp.m): 1-based p, q.

    The recursion runs over anti-diagonals (each cell needs the three
    neighbours above-left, above and left); MATLAB's min ignores NaN and
    returns the first of equal minima, as here.
    """
    r, c = M.shape
    D = np.full((r + 1, c + 1), np.nan)
    D[0, 0] = 0.0
    D[1:, 1:] = M
    phi = np.zeros((r, c), dtype=np.int8)
    for s in range(2, r + c + 1):
        ii = np.arange(max(1, s - c), min(r, s - 1) + 1)
        jj = s - ii
        cand = np.stack((D[ii - 1, jj - 1], D[ii - 1, jj], D[ii, jj - 1]))
        isn = np.isnan(cand)
        cinf = np.where(isn, np.inf, cand)
        tb = np.argmin(cinf, axis=0)
        dmin = cinf[tb, np.arange(ii.size)]
        alln = isn.all(axis=0)
        dmin[alln] = np.nan
        tb[alln] = 0
        D[ii, jj] = D[ii, jj] + dmin
        phi[ii - 1, jj - 1] = tb + 1
    # traceback from the end
    i, j = r, c
    p = [i]
    q = [j]
    while i > 1 and j > 1:
        tbk = phi[i - 1, j - 1]
        if tbk == 1:
            i -= 1
            j -= 1
        elif tbk == 2:
            i -= 1
        elif tbk == 3:
            j -= 1
        else:
            raise ValueError('get_sqi_ppg: DTW traceback failed.')
        p.append(i)
        q.append(j)
    p.append(1)
    q.append(1)
    return np.asarray(p[::-1], dtype=np.int64), np.asarray(q[::-1], dtype=np.int64)


def _draw_dtw(y1, pla1, p, y2, pla2, q):
    """Beat y2 redrawn on the template's time axis along the DTW path
    (draw_dtw.m): the y2modify output, a row of len(y1) samples."""
    l = p.size
    i = 1
    j = 1
    la = pla1[p[0] - 1]
    lb = pla2[q[0] - 1]
    while p[i] == p[0]:          # MATLAB p(i+1) == p(1)
        i += 1
    while q[j] == q[0]:
        j += 1
    point = max(i, j) + 1
    outx = []
    outy = []
    while point <= l:
        while point + 1 <= l and (p[point] == p[point - 1] or q[point] == q[point - 1]):
            point += 1
        if point <= l:
            laold = la
            lbold = lb
            la = pla1[p[point - 1] - 1]
            lb = pla2[q[point - 1] - 1]
            intvb = (lb - lbold) / (la - laold) / 10
            xx = _colon(pla1[p[i - 1] - 1], intvb, pla1[p[point - 1] - 1])
            yy = _seg(y2, pla2[q[j - 1] - 1], pla2[q[point - 1] - 1])
            if xx.size == 0:
                raise ValueError('get_sqi_ppg: empty DTW segment (MATLAB: index '
                                 'exceeds the array).')
            with np.errstate(invalid='ignore', divide='ignore'):
                step = (xx[-1] - xx[0]) / np.float64(yy.size - 1)
            x1 = _colon(xx[0], step, xx[-1])
            if xx.size <= 1:
                yv = yy[-1:]
            else:
                yv = _spline(x1, yy, xx)
            outx.append(xx)
            outy.append(np.atleast_1d(yv))
            i = point
            j = point
        point += 1
    outputx = np.concatenate(outx)
    outputy = np.concatenate(outy)
    # one point per run of equal x among all but the last sample (the last
    # of each run), then the last sample, as the original's loop
    pre = outputx[:-1]
    keep = np.append(pre[:-1] != pre[1:], True) if pre.size else np.zeros(0, bool)
    keep = np.append(keep, True)
    oxx = outputx[keep]
    oyy = outputy[keep]
    _, uidx = np.unique(oxx, return_index=True)    # sorted, first occurrence
    xend = oxx[uidx.size - 1]                      # outputxx(length(outputxx(uidx)))
    xq = _colon(1, (xend - 1) / np.float64(y1.size - 1), xend)
    y = _spline(oxx[uidx], oyy[uidx], xq)
    y[np.isnan(y)] = 0
    if y.size != y1.size:
        raise ValueError('get_sqi_ppg: DTW redrawn beat and template differ in '
                         'length (MATLAB errors).')
    return y


# --------------------------------------------------------------------------
# Beat scoring (PPG_SQI_buf)
# --------------------------------------------------------------------------

def _ppg_sqi_buf(wave, anntime, template, windowlen, fs):
    """[annot, sqimatrix, template, valid] of PPG_SQI_buf for one window."""
    wl = int(min(windowlen, wave.size))
    t, t2, v = _template_pleth(wave[:wl], anntime[anntime < min(windowlen, wave.size)], 0, fs)

    if v < 1 and (template is None or template.size < 1):
        # current template invalid and no previous one
        return ['Q'] * anntime.size, np.zeros((0, 4)), None, v
    if v < 1:
        t = template                     # previous window's template
    if v > 1:
        t = t2

    # template normalised to 0-100 and its PLA, for the DTW
    with np.errstate(invalid='ignore', divide='ignore'):
        d1 = (t - np.nanmin(t)) / (np.nanmax(t) - np.nanmin(t)) * 100
    pla1 = _pla(d1, 1, 1)
    slope1 = _segment_slopes(d1, pla1)
    tlen = t.size
    nwave = wave.size

    nb = anntime.size - 1
    sqim = np.zeros((max(nb, 0), 4))
    labels = [''] * max(nb, 0)
    last = 0
    for j in range(1, nb + 1):
        beatbegin = anntime[j - 1]
        beatend = anntime[j]
        if beatend - beatbegin > 3 * fs:          # beats of at most 3 s
            beatend = beatbegin + 3 * fs
        if beatbegin + tlen - 1 > nwave or beatend > nwave or beatbegin < 1:
            continue
        last = j
        row = sqim[j - 1]

        # SQI1: direct comparison over the template length
        c1 = _corrcoef(t, _seg(wave, beatbegin, beatbegin + tlen - 1))
        row[0] = _int8(_clip0(c1) * 100)

        # SQI2: beat resampled to the template length (cubic spline)
        nbeat = beatend - beatbegin
        xq = _colon(1, (nbeat - 1) / np.float64(tlen - 1), nbeat)
        y = _spline(np.arange(1, int(nbeat) + 1, dtype=float),
                    _seg(wave, beatbegin, beatend - 1), xq)
        y[np.isnan(y)] = 0
        c2 = _corrcoef(t, y)
        row[1] = _int8(_clip0(c2) * 100)

        # SQI3: dynamic time warping
        d2 = _seg(wave, beatbegin, beatend - 1)
        if d2.size > d1.size * 10:                # beat too long
            c3 = 0.0
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                d2 = (d2 - np.nanmin(d2)) / (np.nanmax(d2) - np.nanmin(d2)) * 100
            pla2 = _pla(d2, 1, 1)
            slope2 = _segment_slopes(d2, pla2)
            w = np.abs(slope1[:, None] - slope2[None, :])
            p, q = _dp_dtw(w)
            ym2 = _draw_dtw(d1, pla1, p, d2, pla2, q)
            c3 = _corrcoef(d1, ym2)
        row[2] = _int8(_clip0(c3) * 100)

        # SQI4: clipping (share of samples with a slope above 5 % of the
        # beat's range per second)
        d2 = _seg(wave, beatbegin, beatend - 1)
        dy = np.diff(d2)
        clipthreshold = 0.05 * (np.nanmax(d2) - np.nanmin(d2)) / fs if d2.size else np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            row[3] = _int8(np.count_nonzero(np.abs(dy) > clipthreshold) / np.float64(dy.size) * 100)

        # combined label
        sb = row.tolist()
        if min(sb) >= 90:
            labels[j - 1] = 'E'
        elif (sum(v_ >= 90 for v_ in sb) >= 3
              or (_median3(sb[:3]) >= 80 and sb[0] >= 50 and sb[3] >= 70)
              or min(sb) >= 70):
            labels[j - 1] = 'A'
        else:
            labels[j - 1] = 'Q'
    return labels[:last], sqim[:last], t, v


# --------------------------------------------------------------------------
# Main function
# --------------------------------------------------------------------------

def get_sqi_ppg(beats, signal, fs):
    """PPG SQI per beat.

    beats  : pulse onset sample indices (0-based, e.g. from get_rr)
    signal : PPG signal (vector; get_rr's filtered signal in BrainBeats)
    fs     : sampling rate (Hz)

    Returns (sqi, sqi_mu, annot): sqi per beat (0-1, NaN if not scored),
    sqi_mu per 30-s window (0-100, NaN if not scored), annot a list of
    one-letter labels ('E', 'A', 'Q'; '' where MATLAB leaves an empty cell).
    """
    beats = np.asarray(beats, dtype=float).ravel() + 1     # 1-based, as MATLAB
    signal = np.asarray(signal, dtype=float).ravel()
    fs = float(fs)
    nbeats = beats.size
    nsig = signal.size

    winlength = 30 * fs
    template = None
    annot = ['Q'] * nbeats

    nwind = int(math.ceil(nsig / winlength))
    sqi_mu = np.full(nwind, np.nan)
    sqimatrix_all = None
    for j in range(1, nwind + 1):
        databegin = (j - 1) * winlength + 1
        dataend = min(nsig, j * winlength)
        # beats in this window, plus the first beat after it
        annf = np.flatnonzero(beats <= dataend) + 1
        if annf.size <= 1:
            continue
        if annf.size < nbeats:
            annf = np.append(annf, annf[-1] + 1)
        # positions within annf, used as beat indices (as MATLAB)
        annf = np.flatnonzero(beats[annf - 1] >= databegin) + 1
        if annf.size <= 1:
            continue
        anntime = beats[annf - 1]
        # data window prolonged by 3 s
        wave = _seg(signal, databegin, min(nsig, max(dataend, anntime[-1] + 3 * fs)))
        anntime = beats[annf - 1] - databegin + 1

        annot_win, sqimatrix, template, _ = _ppg_sqi_buf(wave, anntime, template,
                                                         winlength, fs)
        if sqimatrix.size:
            if sqimatrix_all is None:
                sqimatrix_all = np.full((nbeats, sqimatrix.shape[1]), np.nan)
            for k in range(len(annot_win)):
                annot[annf[k] - 1] = annot_win[k]
                sqimatrix_all[annf[k] - 1, :] = sqimatrix[k, :]
            sqi_mu[j - 1] = np.nanmean(np.nanmean(sqimatrix, axis=1))
        else:
            warnings.warn('PPG_SQI_buf failed for this window.')

    if sqimatrix_all is None:
        warnings.warn('get_sqi_ppg: no window could be scored.')
        return np.full(nbeats, np.nan), sqi_mu, annot
    # beat SQI: mean of the direct, resampling and DTW correlations, 0-1
    # (the clipping measure is left out)
    s = (sqimatrix_all[:, 0] + sqimatrix_all[:, 1] + sqimatrix_all[:, 2]) / 3
    sqi = np.where(s >= 0, np.floor(s + 0.5), np.ceil(s - 0.5)) / 100
    return sqi, sqi_mu, annot
