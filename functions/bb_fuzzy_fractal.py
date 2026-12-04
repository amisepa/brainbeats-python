"""bb_fuzzy_fractal - Fuzzy entropy and fractal dimension of each row of a
signal matrix, as the ASCENT EEGLAB plugin (version 2.2) computes them.

Python port of BrainBeats functions/bb_fuzzy_fractal.m and of the ASCENT
functions it calls (compute_FuzzEn -> fuzz_engine_raw ->
fuzzy_pairmean_cheby_exact; compute_FracDim -> its single-channel worker,
count_boxes_in_columns and theil_sen), with the options BrainBeats passes:

Fuzzy entropy (compute_FuzzEn, 'Mode' 'local', 'Kernel' 'exponential',
'Normalize' true): the signal (finite samples) is z-scored, embedded in
dimensions m and m+1 (N - (m-1)*tau and N - m*tau vectors), the mean of
each embedding vector is removed, and FuzzyEn = log(phi_m / phi_m+1), with
phi the mean over all pairs of vectors of exp(-d^n / r), d the Chebyshev
distance (Chen et al., 2007; 2009).

Fractal dimension (compute_FracDim, 'RejectBursts' true, 'RobustFit'
'theilsen', 'ScaleTrimIQR' true; defaults 'WinFrac' 0.02, 'ZThresh' 6,
'MinBoxesPerCol' 1, 'MinScales' 6): the signal is mapped to the unit
square, samples more than 6 moving MADs from the moving median are left out
(bursts), boxes are counted in dyadic columns, scales whose local slope is
more than IQR/2 from the median slope are trimmed, and the dimension is
minus the Theil-Sen slope of log(count) on log(box size) (OLS with fewer
than 6 scales).

Both are rounded to 3 decimals, as in bb_fuzzy_fractal.m. Up to BrainBeats
1.6, fuzzy entropy was computed without removing the vector means: values
are higher now and must not be pooled with results of older versions.

Copyright (C) Cedric Cannard, 2026 (MATLAB, BrainBeats and ASCENT); Python
port 2026-12.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from .mlmath import iqr, median, movmad, movmedian, round_dec, round_int, std

__all__ = ['bb_fuzzy_fractal', 'fuzzy_entropy', 'fractal_dimension',
           'ASCENT_VERSION']

ASCENT_VERSION = '2.2'      # ASCENT release whose computations are ported here

_EPS = np.finfo(float).eps
_PAIR_BLOCK = 2 ** 22       # pairwise distances per block (~32 MB of float64)


def bb_fuzzy_fractal(signals, m, r, n, tau, parallel=False):
    """Fuzzy entropy and fractal dimension of each row of `signals`.

    signals: one signal per row (a 1-D array is one signal); m, r, n, tau:
    fuzzy entropy embedding dimension, tolerance (fraction of the SD), fuzzy
    power and time lag. `parallel` is accepted for MATLAB compatibility and
    ignored. Returns (fe, fd, vers): arrays (rows,) rounded to 3 decimals,
    and the ASCENT version whose computations are ported.
    """
    X = np.asarray(signals, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.shape[0] > X.shape[1]:          # ASCENT: one signal per row
        X = X.T
    warnings.warn('Fuzzy entropy is computed as in the ASCENT plugin, as the original '
                  'FuzzyEn (each embedding vector minus its mean): values are higher '
                  'than with BrainBeats 1.6 and earlier, so do not pool them with '
                  'results of older versions.', UserWarning, stacklevel=2)
    fe = np.array([fuzzy_entropy(row, m, r, n, tau)[0] for row in X])
    fd = np.array([fractal_dimension(row) for row in X])
    return round_dec(fe, 3), round_dec(fd, 3), ASCENT_VERSION


# ------------------------------------------------------------ fuzzy entropy
def fuzzy_entropy(signal, m=2, r=0.15, n=2, tau=1, kernel='exponential',
                  normalize=True, mode='local'):
    """ASCENT fuzz_engine_raw: returns (fe, phi_m, phi_m+1), unrounded."""
    x = np.asarray(signal, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if normalize:
        sd = std(x)
        if not np.isfinite(sd) or sd == 0:
            x = np.zeros_like(x)
        else:
            x = (x - np.sum(x) / x.size) / sd
    N = x.size
    nvec_m = N - (m - 1) * tau
    nvec_m1 = N - m * tau
    if nvec_m < 2 or nvec_m1 < 2:
        return np.nan, np.nan, np.nan
    Xm = _embed(x, m, tau, nvec_m)
    Xm1 = _embed(x, m + 1, tau, nvec_m1)
    if mode == 'local':
        Xm = Xm - Xm.mean(axis=1, keepdims=True)
        Xm1 = Xm1 - Xm1.mean(axis=1, keepdims=True)
    elif mode != 'global':
        raise ValueError(f"fuzzy_entropy: unknown mode '{mode}'.")
    pm = _fuzzy_pairmean(Xm, r, n, kernel)
    pm1 = _fuzzy_pairmean(Xm1, r, n, kernel)
    if pm > 0 and pm1 > 0 and np.isfinite(pm) and np.isfinite(pm1):
        return math.log(pm / pm1), pm, pm1
    return np.nan, pm, pm1


def _embed(x, m, tau, nvec):
    # X: (nvec, m), column k = x[k*tau : k*tau + nvec]
    return np.stack([x[k * tau:k * tau + nvec] for k in range(m)], axis=1)


def _kernel(D, r, n, kernel):
    if kernel == 'exponential':
        return np.exp(-(D * D) / r) if n == 2 else np.exp(-(D ** n) / r)
    if kernel == 'gaussian':
        return np.exp(-(D * D) / (2 * r * r))
    raise ValueError(f"fuzzy_entropy: unknown kernel '{kernel}'.")


def _fuzzy_pairmean(V, r, n, kernel):
    """Mean kernel similarity over all pairs i < j of rows of V (Chebyshev
    distance): 2/(M(M-1)) * sum_{i<j} K(d_ij). Blocks of rows against the
    rows after them, so memory stays bounded."""
    M = V.shape[0]
    if M < 2:
        return np.nan
    total = 0.0
    rows = max(1, _PAIR_BLOCK // M)
    for i0 in range(0, M - 1, rows):
        i1 = min(i0 + rows, M - 1)
        Vi = V[i0:i1]                                  # rows i0..i1-1
        Vj = V[i0 + 1:]                                # rows after i0
        D = np.abs(Vi[:, None, 0] - Vj[None, :, 0])   # (nb, M-i0-1)
        for k in range(1, V.shape[1]):
            np.maximum(D, np.abs(Vi[:, None, k] - Vj[None, :, k]), out=D)
        K = _kernel(D, r, n, kernel)
        # keep j > i: row a (i = i0+a) pairs with columns c >= a (j = i0+1+c)
        upper = np.arange(Vj.shape[0])[None, :] >= np.arange(i1 - i0)[:, None]
        total += float(K[upper].sum())
    return total * 2 / (M * (M - 1))


# ------------------------------------------------------- fractal dimension
def fractal_dimension(signal, reject_bursts=True, win_frac=0.02, z_thresh=6,
                      robust_fit='theilsen', scale_trim_iqr=True,
                      min_boxes_per_col=1, min_j=None, max_j=None,
                      min_scales=6):
    """ASCENT compute_FracDim for one signal: box-counting dimension
    (unrounded; NaN for a constant or empty signal)."""
    sig = np.asarray(signal, dtype=float).ravel()
    N = sig.size
    x = np.arange(1, N + 1, dtype=float)
    y = sig.copy()
    bad = ~np.isfinite(y)
    if bad.any():
        y = y[~bad]
        x = x[~bad]
        N = y.size
    if N == 0:
        return np.nan

    # unit square
    x = (x - x.min()) / max(_EPS, x.max() - x.min())
    y = (y - y.min()) / max(_EPS, y.max() - y.min())
    if y.max() == y.min():
        return np.nan

    # burst rejection: |y - moving median| <= ZThresh moving MADs
    good = np.ones(N, dtype=bool)
    if reject_bursts:
        win = max(5, int(round_int(win_frac * N)))
        y_med = movmedian(y, win)
        y_mad = movmad(y, win)
        pos = y_mad[y_mad > 0]
        if pos.size == 0:
            # MATLAB: median([]) is NaN, so mad_eps stays NaN, max(y_mad, NaN)
            # is y_mad = 0 and every z is Inf or NaN: all samples rejected,
            # and the fallback below keeps them all
            good = np.zeros(N, dtype=bool)
        else:
            mad_eps = median(pos)
            if not mad_eps:
                mad_eps = 1e-6
            z = np.abs(y - y_med) / np.maximum(y_mad, mad_eps)
            good = z <= z_thresh
    xg = x[good]
    yg = y[good]
    order = np.argsort(xg, kind='stable')
    xg, yg = xg[order], yg[order]
    if xg.size < 10:                     # too much removed: keep everything
        xg, yg = x, y

    # dyadic scales
    dx = np.diff(xg)
    dx = dx[dx > 0]
    dxmin = dx.min() if dx.size else 1 / N
    minwidth = max(math.floor(abs(math.log2(max(_EPS, dxmin)))) - 1, 2)
    jmin = 1 if min_j is None else max(1, min_j)
    jmax = minwidth if max_j is None else min(max_j, minwidth)
    J = np.arange(jmin, jmax + 1)

    widths = 2.0 ** (-J.astype(float))
    counts = np.array([_count_boxes(xg, yg, w, min_boxes_per_col) for w in widths],
                      dtype=float)
    valid = (counts > 0) & (widths > 0) & np.isfinite(counts) & np.isfinite(widths)
    rv, nv = widths[valid], counts[valid]
    if rv.size < 2:
        return np.nan

    # trim scales whose local slope is far from the median slope
    if scale_trim_iqr and rv.size >= 5:
        s = -np.gradient(np.log(nv)) / np.gradient(np.log(rv))
        keep = np.abs(s - median(s)) <= iqr(s) / 2
        rv, nv = rv[keep], nv[keep]

    x2 = np.log(rv)
    y2 = np.log(nv)
    if x2.size == 0:
        return np.nan
    mx, sx = np.sum(x2) / x2.size, std(x2)
    my, sy = np.sum(y2) / y2.size, std(y2)
    if sx == 0:
        sx = 1.0
    if sy == 0:
        sy = 1.0
    xz = (x2 - mx) / sx
    yz = (y2 - my) / sy

    small = xz.size < min_scales or _rank(np.column_stack([np.ones(xz.size), xz])) < 2
    if robust_fit.lower() == 'ols' or small:
        X = np.column_stack([np.ones(x2.size), x2])
        beta = np.linalg.lstsq(X, y2, rcond=None)[0]
        slope = beta[1]
    else:
        slope = _theil_sen(xz, yz) * sy / sx
    return float(-slope)


def _count_boxes(xg, yg, width, min_boxes):
    """count_boxes_in_columns: boxes of height `width` needed in each
    x column of width `width` (xg sorted ascending)."""
    ncols = max(1, int(2.0 ** round(-math.log2(width))))
    col = np.minimum(np.floor(xg / width) + 1, ncols)
    # xg ascending -> each column's samples are contiguous
    starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    size = np.diff(np.r_[starts, col.size])
    ymax = np.maximum.reduceat(yg, starts)
    ymin = np.minimum.reduceat(yg, starts)
    raw = (ymax - ymin) / width + np.fmod(ymin, width)
    cnt = np.ceil(raw)
    multi = size > 1
    return float(np.sum(size == 1) + np.sum(cnt[multi & (cnt >= min_boxes)]))


def _theil_sen(x, y):
    """Median of the slopes of all pairs with distinct x."""
    N = x.size
    if N < 2:
        return 0.0
    i, j = np.triu_indices(N, k=1)
    dx = x[j] - x[i]
    dy = y[j] - y[i]
    k = (dx != 0) & np.isfinite(dx) & np.isfinite(dy)
    if not k.any():
        return (y[-1] - y[0]) / max(_EPS, x[-1] - x[0])
    return median(dy[k] / dx[k])


def _rank(A):
    """MATLAB rank: singular values above max(size) * eps(max singular value)."""
    s = np.linalg.svd(A, compute_uv=False)
    if s.size == 0:
        return 0
    return int(np.sum(s > max(A.shape) * np.spacing(s.max())))
