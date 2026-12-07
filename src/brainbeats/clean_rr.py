"""clean_rr - Clean an RR interval series into NN intervals and fill missed beats.

Python port of BrainBeats functions/clean_rr.m (main, v1.7 in development):

    nn, nn_t, npeaks, idx_bad, idx_interp = clean_rr(rr_t, rr, peak_amp, rpeaks, **opts)

Steps (one value per RR interval, as get_rr returns them):
  1. Limits from the data: min RR = median - mad_threshold x MAD (median
     absolute deviation), bounded to [0.30 2.00] s.
  2. Beats whose amplitude is more than amp_mad_threshold (15) MAD from the
     median are removed (disconnections, rail artifacts).
  3. Intervals shorter than min RR are removed; a removed interval is added
     to the next kept one, so NN still spans two kept beats.
  3b. Ectopic beats: 'adaptive' (default), the beat classification of
     Lipponen & Tarvainen (2019) with thresholds scaled to the variability
     (5.2 x the quartile deviation over 91 beats), one beat at a time, a beat
     moved only if that shifts it by >= ectopic_min_shift (0.1) of its two
     intervals; 'ratio', a short-long pair against the local median; 'none'.
  4. Gaps: intervals > gap_ratio (1.5) x the median of the neighbors within
     win_size (15 s), and the merged intervals of 'adaptive'.
  5. Each gap is split into equal intervals by round(gap / local median) - 1
     synthetic beats (at least one for the merged intervals of 'adaptive').

Validation of the rules (MATLAB): see the header of clean_rr.m (MIT-BIH:
normal beats replaced 0.66 per 1000, isolated premature beats 76%).

Conventions: `rpeaks` and the returned `npeaks` are 0-based sample indices
(synthetic beats get the nearest sample of ecg_signal, NaN without it, so
npeaks is float); idx_bad/idx_interp are boolean arrays. Checked against
MATLAB on every case of tests/test_heart_parity.py.

Reference: Lipponen & Tarvainen (2019), J Med Eng Technol 43(3):173-181.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import warnings

import numpy as np

from .matlab_utils import matlab_round
from .mlsignal import mad, movmedian

__all__ = ['clean_rr']


def clean_rr(rr_t, rr_intervals, peak_amp, rpeaks, *, interpolate_missing=True,
             max_missing=np.inf, mad_threshold=10.0, amp_mad_threshold=15.0,
             win_size=15.0, gap_ratio=1.5, ectopic_rule='adaptive', ectopic_ratio=0.2,
             ectopic_min_shift=0.1, ecg_signal=None, fs=None, sig_t=None, verbose=True):
    """NN intervals from RR intervals. See the module docstring; the keyword
    options are those of clean_rr.m. Returns column-like 1-D arrays."""
    say = print if verbose else (lambda *a, **k: None)
    ectopic_rule = str(ectopic_rule).lower()
    if ectopic_rule not in ('ratio', 'adaptive', 'none'):
        raise ValueError("clean_rr: 'ectopic_rule' must be 'ratio', 'adaptive' or 'none'.")
    if not np.isfinite(ectopic_ratio):
        ectopic_rule = 'none'
    ecg = None if ecg_signal is None else np.asarray(ecg_signal, float).ravel()
    if ecg is not None and ecg.size == 0:
        ecg = None
    use_ecg = ecg is not None and fs is not None
    if use_ecg and (sig_t is None or np.size(sig_t) == 0):
        sig_t = np.arange(ecg.size) / fs
    if ecg is not None and fs is None:
        warnings.warn('clean_rr: ecg_signal provided but fs missing. Synthetic nPeaks will be NaN.')
        use_ecg = False
    if use_ecg:
        sig_t = np.asarray(sig_t, float).ravel()

    nn = np.asarray(rr_intervals, float).ravel().copy()
    nn_t = np.asarray(rr_t, float).ravel().copy()
    npk = np.asarray(rpeaks, float).ravel().copy()
    n_orig = nn.size
    idx_bad = np.zeros(n_orig, bool)
    idx_interp = np.zeros(n_orig, bool)

    # Step 1: limits from the data (max only reported)
    med_rr = float(np.nanmedian(nn))
    mad_rr = mad(nn, 1)
    min_rr = max(med_rr - mad_threshold * mad_rr, 0.30)
    max_rr = min(med_rr + mad_threshold * mad_rr, 2.00)
    say(f'\n--- clean_rr ---\n  Median RR:    {med_rr:.3f} s ({60 / med_rr:.0f} bpm)\n'
        f'  MAD:          {mad_rr:.3f} s\n  Min RR (data-derived): {min_rr:.3f} s\n'
        f'  Max RR (data-derived): {max_rr:.3f} s')

    # Step 2: beats with abnormal amplitude
    amp = None if peak_amp is None else np.asarray(peak_amp, float).ravel()
    if amp is not None and amp.size == nn.size and amp.size and np.isfinite(amp_mad_threshold):
        amp_out = np.abs(amp - np.nanmedian(amp)) > amp_mad_threshold * mad(amp, 1)
        if amp_out.any():
            say(f'  Removing {amp_out.sum()} beats with abnormal amplitude '
                f'(>{amp_mad_threshold:.0f} MAD from median)')
    else:
        amp_out = np.zeros(nn.size, bool)

    # Step 3: intervals shorter than min RR (and amplitude outliers), each
    # folded into the next kept interval
    too_short = nn < min_rr
    if too_short.any():
        say(f'  Removing {too_short.sum()} intervals below min RR ({min_rr:.3f} s)')
    to_remove = amp_out | too_short
    n_removed = int(to_remove.sum())
    carry = 0.0
    for i in range(nn.size):
        if to_remove[i]:
            carry += nn[i]
        elif carry > 0:
            nn[i] += carry
            carry = 0.0
    keep = ~to_remove
    nn, nn_t, npk, idx_bad, idx_interp = nn[keep], nn_t[keep], npk[keep], idx_bad[keep], idx_interp[keep]
    if nn.size == 0:
        warnings.warn('All intervals removed - check your data quality')
        return nn, nn_t, npk, idx_bad, idx_interp

    # Step 3b: ectopic beats, merged with the next interval
    to_fill = np.zeros(nn.size, bool)
    if ectopic_rule == 'ratio':
        lm = _local_median(nn, nn_t, win_size, med_rr)
        ect = np.flatnonzero((nn[:-1] < (1 - ectopic_ratio) * lm[:-1]) &
                             (nn[1:] > (1 + ectopic_ratio) * lm[:-1]))
        if ect.size:
            say(f'  Removing {ect.size} ectopic beats (short-long pair, '
                f'{100 * ectopic_ratio:.0f}% from the local median)')
    elif ectopic_rule == 'adaptive':
        ect = np.flatnonzero(_adaptive_ectopic(nn, ectopic_min_shift))
        to_fill[ect + 1] = True
        if ect.size:
            say(f'  Removing {ect.size} ectopic beats (Lipponen & Tarvainen, 2019)')
    else:
        ect = np.zeros(0, int)
    if ect.size:
        nn[ect + 1] += nn[ect]                      # flagged beats are never adjacent
        keep = np.ones(nn.size, bool)
        keep[ect] = False
        nn, nn_t, npk, idx_bad, idx_interp, to_fill = (nn[keep], nn_t[keep], npk[keep],
                                                        idx_bad[keep], idx_interp[keep], to_fill[keep])
        n_removed += ect.size

    # Step 4: gaps against the local median of the neighbors
    lm = _local_median(nn, nn_t, win_size, med_rr)
    idx_bad = (nn > gap_ratio * lm) | to_fill
    say(f'  Flagging {idx_bad.sum()} gaps (interval > {gap_ratio:.1f}x local median)'
        if idx_bad.any() else '  No gaps detected')

    # Step 5: fill gaps with equally spaced synthetic beats, last gap first
    if interpolate_missing and idx_bad.any():
        n_total = 0
        for i in np.flatnonzero(idx_bad)[::-1]:
            if i < 1:                               # no preceding beat time
                continue
            gap, ref = nn[i], lm[i]
            n_miss = int(matlab_round(gap / ref)) - 1
            if to_fill[i]:
                n_miss = max(n_miss, 1)
            if n_miss < 1:
                continue
            if n_miss > max_missing:
                say(f'  Gap at t={nn_t[i]:.2f} s: {n_miss} beats missing, exceeds '
                    f'max_missing={max_missing} - skipping')
                continue
            sub = gap / (n_miss + 1)
            new_t = nn_t[i - 1] + np.arange(1, n_miss + 1) * sub
            if use_ecg:
                new_pk = np.array([float(np.argmin(np.abs(sig_t - t))) for t in new_t])
            else:
                new_pk = np.full(n_miss, np.nan)
            nn[i] = sub
            idx_bad[i] = False
            nn = np.concatenate((nn[:i], np.full(n_miss, sub), nn[i:]))
            nn_t = np.concatenate((nn_t[:i], new_t, nn_t[i:]))
            npk = np.concatenate((npk[:i], new_pk, npk[i:]))
            idx_bad = np.concatenate((idx_bad[:i], np.zeros(n_miss, bool), idx_bad[i:]))
            idx_interp = np.concatenate((idx_interp[:i], np.ones(n_miss, bool), idx_interp[i:]))
            lm = np.concatenate((lm[:i], np.full(n_miss, ref), lm[i:]))
            n_total += n_miss
            say(f'  Gap at t={nn_t[i + n_miss]:.2f} s ({gap:.3f} s): inserted {n_miss} '
                f'beat(s) at {sub:.3f} s intervals')
        say(f'  Total synthetic beats inserted: {n_total}' if n_total
            else '  No gaps were suitable for filling')

    n_final = nn.size
    say(f'  Removed:   {n_removed}/{n_orig}\n  Flagged:   {idx_bad.sum()}/{n_final}\n'
        f'  Synthetic: {idx_interp.sum()}/{n_final}\n----------------')
    return nn, nn_t, npk, idx_bad, idx_interp


_LM_ELEMS = 1 << 21     # window values per block (16 MB of float64)


def _local_median(nn, nn_t, win_size, med_rr):
    """Median of the other intervals within +/- win_size/2 s, or med_rr.

    Every window at once (a block of rows at a time), as np.nanmedian of each
    (the mean of the two middle values for an even count); the same output as
    _local_median_loop, which handles unsorted times."""
    nn = np.asarray(nn, float)
    nn_t = np.asarray(nn_t, float)
    n = nn.size
    if n == 0 or not np.all(np.diff(nn_t) >= 0):
        return _local_median_loop(nn, nn_t, win_size, med_rr)
    half = win_size / 2
    tol = 1e-9 * (1 + np.nanmax(np.abs(nn_t)))
    lo = np.searchsorted(nn_t, nn_t - half - tol, 'left')
    hi = np.searchsorted(nn_t, nn_t + half + tol, 'right')
    width = int((hi - lo).max())
    out = np.empty(n)
    step = max(1, _LM_ELEMS // max(width, 1))
    for r0 in range(0, n, step):
        r = np.arange(r0, min(n, r0 + step))
        idx = lo[r, None] + np.arange(width)[None, :]           # (rows, width)
        cand = np.minimum(idx, n - 1)
        # candidates, MATLAB's window test abs(t - t_i) <= w/2, not the beat itself
        ok = ((idx < hi[r, None]) & (np.abs(nn_t[cand] - nn_t[r, None]) <= half)
              & (cand != r[:, None]))
        W = np.where(ok, nn[cand], np.nan)
        W.sort(axis=1)                                           # NaN last
        cnt = (~np.isnan(W)).sum(1)
        rows = np.arange(r.size)
        a = W[rows, np.maximum((cnt - 1) // 2, 0)]              # middle values (the same
        b = W[rows, cnt // 2]                                    # one for an odd count)
        med = np.where(cnt > 0, (a + b) / 2, np.nan)            # all-NaN window: NaN
        out[r] = np.where(ok.any(1), med, med_rr)
    return out


def _local_median_loop(nn, nn_t, win_size, med_rr):
    """_local_median one beat at a time (any order of the times)."""
    out = np.empty(nn.size)
    # candidates by binary search with a margin, then MATLAB's exact test
    tol = 1e-9 * (1 + np.nanmax(np.abs(nn_t))) if nn_t.size else 0.0
    lo = np.searchsorted(nn_t, nn_t - win_size / 2 - tol, 'left') if np.all(np.diff(nn_t) >= 0) else None
    for i in range(nn.size):
        if lo is not None:
            hi = np.searchsorted(nn_t, nn_t[i] + win_size / 2 + tol, 'right')
            idx = np.arange(lo[i], hi)
            # the window test of MATLAB, abs(t - t_i) <= w/2, on the candidates
            idx = idx[np.abs(nn_t[idx] - nn_t[i]) <= win_size / 2]
        else:
            idx = np.flatnonzero(np.abs(nn_t - nn_t[i]) <= win_size / 2)
        idx = idx[idx != i]
        out[i] = np.nanmedian(nn[idx]) if idx.size else med_rr
    return out


def _adaptive_ectopic(rr, min_shift):
    """Beats to replace (true at the interval each one closes), one at a time:
    classify, move the first ectopic beat (it or the one before, whichever
    leaves the smaller successive differences over j-2..j+2) to the middle of
    its neighbors, classify again. Moved beats and their neighbors are not
    moved again; the first and last beats are left alone."""
    w = np.asarray(rr, float).ravel().copy()
    n = w.size
    moved = np.zeros(n, bool)
    skip = np.zeros(n, bool)
    for _ in range(n):
        ect = _classify_beats(w)
        cand_j = np.flatnonzero(ect & ~skip)
        if cand_j.size == 0:
            break
        j = int(cand_j[0])
        skip[j] = True
        cands = (j, j - 1)
        cost = [np.inf, np.inf]
        s0, s1 = max(0, j - 2), min(n - 1, j + 2)
        for q, bq in enumerate(cands):
            if bq < 1 or bq > n - 2 or moved[bq - 1:bq + 2].any():
                continue
            v = w[s0:s1 + 1].copy()
            i0 = bq - s0
            v[i0:i0 + 2] = (v[i0] + v[i0 + 1]) / 2
            cost[q] = np.sum(np.abs(np.diff(v)))
        q = int(np.argmin(cost))                    # first on ties, as MATLAB min
        if np.isinf(cost[q]):
            continue
        b = cands[q]
        if abs(w[b] - w[b + 1]) / (w[b] + w[b + 1]) < min_shift:
            continue
        moved[b] = True
        w[b:b + 2] = (w[b] + w[b + 1]) / 2
    return moved


def _classify_beats(rr):
    """Ectopic flags of the beat classification of Lipponen & Tarvainen (2019),
    as NeuroKit2's 'Kubios' method (clean_rr.m classify_beats; only the
    ectopic class is used by clean_rr)."""
    alpha, c1, c2, win, medwin = 5.2, 0.13, 0.17, 91, 11
    rr = np.asarray(rr, float).ravel()
    n = rr.size
    ect = np.zeros(n, bool)
    if n < 5:
        return ect
    drr = np.concatenate(([0.0], np.diff(rr)))
    drr[0] = np.mean(drr[1:])
    th1 = alpha * _quartile_dev(np.abs(drr), win)
    d = drr / np.maximum(th1, np.finfo(float).eps)
    dp = np.concatenate(([d[2], d[1]], d, [d[-2], d[-3]]))
    prv, nxt = dp[1:n + 1], dp[3:n + 3]
    up, dn = d > 0, d < 0
    s12 = np.zeros(n)
    s12[up] = np.maximum(prv[up], nxt[up])
    s12[dn] = np.minimum(prv[dn], nxt[dn])
    # the decision flow below uses only the ectopic test (s12); the long/short,
    # extra and missed classes of the MATLAB function are not used by clean_rr
    i = 0
    while i <= n - 3:
        if abs(d[i]) <= 1:
            i += 1
            continue
        if (d[i] > 1 and s12[i] < -c1 * d[i] - c2) or (d[i] < -1 and s12[i] > -c1 * d[i] + c2):
            ect[i] = True
            i += 1
            continue
        # not ectopic: MATLAB looks at beats i (and i+1) for the other classes
        # and moves on by one or two beats
        i += 2 if abs(d[i + 1]) < abs(d[i + 2]) else 1
    return ect


def _quartile_dev(x, win):
    """(Q3 - Q1) / 2 over a centered window of win values (shorter at the
    ends), quartiles interpolated linearly between order statistics."""
    n, h = x.size, (win - 1) // 2
    out = np.empty(n)
    for k in range(n):
        s = np.sort(x[max(0, k - h):min(n, k + h + 1)])
        out[k] = (_lin_quantile(s, 0.75) - _lin_quantile(s, 0.25)) / 2
    return out


def _lin_quantile(s, p):
    pos = p * (s.size - 1)                          # 0-based
    lo = int(np.floor(pos))
    hi = min(lo + 1, s.size - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])
