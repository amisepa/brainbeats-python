"""resample_NN - Resample an NN interval series on a regular time grid.

Python port of BrainBeats functions/resample_NN.m. The grid is MATLAB's
NN_times(1):1/sf:NN_times(end), built as MATLAB's colon builds it (same
points, same count: numpy.arange accumulates differently and can add or drop
the last point); interpolation 'cub'/'spline' = not-a-knot cubic spline
(MATLAB interp1 'spline'), 'lin'/'linear' = linear, 'pchip' =
shape-preserving cubic. As interp1, 'spline' and 'pchip' leave out NaN
intervals (MATLAB warns and strips them); 'linear' returns NaN next to them.

Copyright (C) Cedric Cannard, 2024 (MATLAB); Python port 2026-10.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d

from .mlmath import colon

__all__ = ['resample_NN']


def resample_NN(NN_times, NN, sf, interp_method):
    """Returns (NN_resamp, t_resamp) on the regular grid between the ends."""
    t = np.asarray(NN_times, float).ravel()
    x = np.asarray(NN, float).ravel()
    if t.size != x.size:
        raise ValueError('resample_NN: NN and NN_times must have the same length')
    m = interp_method.lower()
    if m not in ('cub', 'spline', 'lin', 'linear', 'pchip'):
        raise ValueError(f"resample_NN: unknown interp_method '{interp_method}'. "
                         "Use 'cub'/'spline', 'lin'/'linear' or 'pchip'.")
    t_resamp = colon(t[0], 1 / sf, t[-1])
    if m in ('cub', 'spline', 'pchip'):
        keep = ~np.isnan(x)                 # interp1 strips NaN for these
        t, x = t[keep], x[keep]
    if m in ('cub', 'spline'):
        f = CubicSpline(t, x, bc_type='not-a-knot')
    elif m in ('lin', 'linear'):
        f = interp1d(t, x, kind='linear')
    else:
        f = PchipInterpolator(t, x)
    return f(t_resamp), t_resamp
