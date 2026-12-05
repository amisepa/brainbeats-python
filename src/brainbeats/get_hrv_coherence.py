"""get_hrv_coherence - heart rhythm coherence (HeartMath coherence score and
coherence ratio) from an NN interval series. Port of get_hrv_coherence.m.

Heart rhythm coherence is a smooth, sine-wave-like heart rhythm: most of the
HRV power in one narrow peak between 0.04 and 0.26 Hz, as with slow, regular
breathing (resonance breathing) or positive emotional states.

As specified by HeartMath (McCraty et al., 2009; Balaji et al., 2025):
  - 64-s windows updated every 5 s;
  - the coherence peak is the highest peak between 0.04 and 0.26 Hz;
  - coherence score CS = ln(CR + 1), with CR = (peak power / power below the
    peak) * (peak power / power above it) (Balaji et al., 2025);
  - coherence ratio = peak power / (total power - peak power) (McCraty et
    al., 2009, after Childre & Martin, 1999).
Changed: the peak power is the integral over 0.0625 Hz centered on the peak
(the main lobe of the Hann-tapered 64-s window), never below 0.04 Hz;
HeartMath integrates 0.030 Hz, which kept 89% of a pure rhythm here.
Not specified, chosen here:
  - spectrum: the NN series resampled at 2 Hz (linear interpolation), each
    window linearly detrended and Hann-tapered (as in Balaji et al.'s offline
    analysis), zero-padded to 1024 points (steps of 0.00195 Hz);
  - a peak is a local maximum of the spectrum: a window without one between
    0.04 and 0.26 Hz scores 0;
  - total power over 0.0033-0.4 Hz (VLF to HF); below and above the peak
    within it, the peak's integral excluded;
  - session values: mean score and ratio over the windows; coherence
    frequency: median of the windows' peak frequencies.

Windows are left out (NaN) when real NN intervals cover less than 85% of them
(a gap clean_rr filled with synthetic beats, or non-finite intervals), and
when the NN are constant. Scores are not identical to HeartMath devices':
compare them within BrainBeats. See get_hrv_coherence.m for the measured
values.

References: McCraty, Atkinson, Tomasino & Bradley (2009), Integral Review
5(2), 10-115; Balaji et al. (2025), Scientific Reports 15, 3241; Childre &
Martin (1999), The HeartMath Solution.

Copyright (C) Cedric Cannard, 2026.
"""
from __future__ import annotations

import warnings

import numpy as np

from .mlmath import colon, round_dec

__all__ = ['get_hrv_coherence']

FS = 2                     # resampling rate (Hz)
WIN_LEN = 64               # window length (s)
STEP = 5                   # window step (s)
PEAK_RANGE = (0.04, 0.26)  # range of the coherence peak (Hz)
PEAK_WIDTH = 0.0625        # width of the peak integral (Hz): the Hann main lobe of a 64-s window
TOTAL_RANGE = (0.0033, 0.4)
NFFT = 1024                # zero-padded FFT length (steps of 0.00195 Hz at 2 Hz)
MIN_COVER = 0.85           # least fraction of a window covered by real NN intervals
MIN_SD = 1e-6              # windows with less variability (s) are constant


def get_hrv_coherence(NN, NN_times, synthetic=None) -> dict:
    """Coherence of the NN series (s) with the time of the beat ending each
    interval (s, finite and increasing). synthetic: optional booleans, true
    for the intervals clean_rr inserted in gaps (its idx_interp output).
    Returns a dict: score (mean coherence score over the windows), ratio
    (mean coherence ratio), freq (median peak frequency, Hz), times (window
    centers, s), scores, ratios, freqs (per window; NaN for windows left
    out), method (settings)."""
    coh = {'method': {'resampling_Hz': FS, 'window_s': WIN_LEN, 'step_s': STEP,
                      'peak_range_Hz': list(PEAK_RANGE), 'peak_width_Hz': PEAK_WIDTH,
                      'peak_integral_min_Hz': PEAK_RANGE[0],
                      'total_range_Hz': list(TOTAL_RANGE), 'taper': 'hann',
                      'detrend': 'linear', 'nfft': NFFT, 'min_coverage': MIN_COVER},
           'score': np.nan, 'ratio': np.nan, 'freq': np.nan,
           'times': np.zeros(0), 'scores': np.zeros(0), 'ratios': np.zeros(0),
           'freqs': np.zeros(0)}
    NN = np.asarray(NN, float).ravel()
    NN_times = np.asarray(NN_times, float).ravel()
    if synthetic is None or np.size(synthetic) == 0:
        synthetic = np.zeros(NN.size, bool)
    synthetic = np.asarray(synthetic, bool).ravel()
    if NN_times.size != NN.size or synthetic.size != NN.size:
        raise ValueError('get_hrv_coherence: NN, NN_times and synthetic must have the same length.')
    if not np.all(np.isfinite(NN_times)) or np.any(np.diff(NN_times) <= 0):
        raise ValueError('get_hrv_coherence: NN_times must be finite and increasing.')
    # the interval after a run of inserted ones is the last part of the same gap
    is_real = np.isfinite(NN) & ~synthetic & ~np.concatenate(([False], synthetic[:-1]))
    ok = np.isfinite(NN)
    if np.count_nonzero(ok) < 2 or NN_times[-1] - NN_times[0] < WIN_LEN:
        warnings.warn('get_hrv_coherence: recording too short for the coherence score '
                      f'(at least {WIN_LEN} s of NN intervals are needed). Set to NaN.')
        return coh

    # NN series resampled at 2 Hz (linear interpolation between beats; NaN
    # outside the finite intervals, as interp1)
    t_grid = colon(NN_times[0], 1 / FS, NN_times[-1])
    x = np.interp(t_grid, NN_times[ok], NN[ok], left=np.nan, right=np.nan)

    # windows of 64 s every 5 s: (n_win, n_samp)
    n_samp = WIN_LEN * FS
    starts = np.arange(0, t_grid.size - n_samp + 1, STEP * FS)
    seg = x[starts[:, None] + np.arange(n_samp)]
    coh['times'] = t_grid[starts] + WIN_LEN / 2 - 1 / (2 * FS)

    # left out: real NN intervals ending in the window cover less than 85% of it
    t0 = t_grid[starts]
    lo = np.searchsorted(NN_times, t0, 'right')              # NN_times > t0
    hi = np.searchsorted(NN_times, t0 + WIN_LEN, 'right')    # NN_times <= t0 + 64
    csum = np.concatenate(([0.0], np.cumsum(np.where(is_real, NN, 0.0))))
    gap = ((csum[hi] - csum[lo]) / WIN_LEN < MIN_COVER) | ~np.all(np.isfinite(seg), axis=1)
    seg[gap] = 0.0

    # power spectrum of each window: linear detrend, Hann taper, zero-padded FFT
    n = np.arange(n_samp, dtype=float)
    A = np.column_stack((n, np.ones(n_samp)))
    beta = np.linalg.lstsq(A, seg.T, rcond=None)[0]           # (2, n_win)
    seg = seg - (A @ beta).T
    flat = ~gap & (np.std(seg, axis=1, ddof=1) < MIN_SD)
    seg = seg * (0.5 - 0.5 * np.cos(2 * np.pi * n / n_samp))   # periodic Hann
    P = np.abs(np.fft.rfft(seg, NFFT, axis=1)) ** 2           # (n_win, NFFT/2+1)
    f = np.arange(NFFT // 2 + 1) * FS / NFFT

    # coherence peak: the highest local maximum between 0.04 and 0.26 Hz (its
    # neighbors may lie outside the range)
    tol = 1e-9
    in_range = (f >= PEAK_RANGE[0] - tol) & (f <= PEAK_RANGE[1] + tol)
    is_max = np.zeros(P.shape, bool)
    is_max[:, 1:-1] = (P[:, 1:-1] > P[:, :-2]) & (P[:, 1:-1] >= P[:, 2:])
    Pm = np.where(is_max & in_range, P, -np.inf)
    i_pk = np.argmax(Pm, axis=1)
    no_peak = np.isinf(Pm[np.arange(P.shape[0]), i_pk])
    f_pk = f[i_pk][:, None]

    # its integral (never below 0.04 Hz), and the power below and above it
    in_total = (f >= TOTAL_RANGE[0] - tol) & (f <= TOTAL_RANGE[1] + tol)
    is_peak = (np.abs(f - f_pk) <= PEAK_WIDTH / 2 + tol) & (f >= PEAK_RANGE[0] - tol)
    pk = np.sum(P * is_peak, axis=1)
    below = np.sum(P * (in_total & ~is_peak & (f < f_pk)), axis=1)
    above = np.sum(P * (in_total & ~is_peak & (f > f_pk)), axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        scores = np.log((pk / below) * (pk / above) + 1)
        ratios = pk / (below + above)
    freqs = f_pk[:, 0].copy()
    scores[no_peak] = ratios[no_peak] = 0.0
    freqs[no_peak] = np.nan
    out = gap | flat
    scores[out] = ratios[out] = freqs[out] = np.nan
    if gap.any():
        warnings.warn(f'get_hrv_coherence: {int(gap.sum())} of {gap.size} windows left out '
                      f'(real NN intervals covering less than {100 * MIN_COVER:g}% of the window).')
    if flat.any():
        warnings.warn(f'get_hrv_coherence: {int(flat.sum())} of {flat.size} windows without '
                      'variability (constant NN), set to NaN.')
    coh.update(scores=scores, ratios=ratios, freqs=freqs)

    # session values (MATLAB mean/median 'omitnan': NaN when all are NaN)
    if not np.all(out):
        coh['score'] = round_dec(np.nanmean(scores), 2)
        coh['ratio'] = round_dec(np.nanmean(ratios), 3)
    if not np.all(np.isnan(freqs)):
        coh['freq'] = round_dec(np.nanmedian(freqs), 4)
    return coh
