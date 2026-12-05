"""cfa - The cardiac field artifact (CFA) in the EEG: QRS map and its
stability over the recording (cfa_map), heart-locked EEG amplitude
(cfa_amplitude) and its report before and after a cleaning (cfa_report).

Python ports of BrainBeats functions/cfa_map.m, cfa_amplitude.m and
cfa_report.m (main, v1.7); see cfa_map.m for the methods and their
validation. The permutations are MATLAB's (brainbeats.mlrand.RandStream,
twister): the same seed gives the same p-values.

Conventions: sample indices 0-based (cfa_amplitude's beats); cfa_map's
blocks give 0-based heartbeat numbers [first last] (MATLAB's minus 1).

Copyright (C) Cedric Cannard, 2026 (MATLAB); Python port 2026.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from .mlmath import colon, median, round_int
from .mlrand import RandStream
from .mlspec import linspace
from .compute_hep_tf import prctile_last

__all__ = ['cfa_map', 'cfa_amplitude', 'cfa_report']


def _trimmean_last(A, percent):
    """MATLAB trimmean(A, percent, ndims(A)) without NaN ('round' option)."""
    n = A.shape[-1]
    k = n * percent / 200.0
    k0 = int(round_int(k - np.spacing(k)))
    if k0 >= n / 2:
        return np.full(A.shape[:-1], np.nan)
    return np.sort(A, axis=-1)[..., k0:n - k0].mean(axis=-1)


def _median_cols(A):
    """MATLAB median(A, 1) of a matrix (columns)."""
    return np.array([median(A[:, j]) for j in range(A.shape[1])])


def _first_min(x):
    """MATLAB [~, i] = min(x): first minimum, NaN ignored (0-based)."""
    x = np.asarray(x, float)
    if np.all(np.isnan(x)):
        return 0
    return int(np.nanargmin(x))


def cfa_map(data, times, beat_time, opts=None):
    """QRS map of the cardiac field artifact and whether it stayed the same
    over the recording.

    data      - EEG epochs (channels x times x heartbeats, in recording
                order), uV, time-locked to the R-peaks
    times     - epoch latencies (ms)
    beat_time - time of each heartbeat in the recording (s)
    opts      - nBlocks (5), nPerm (1000), seed (1), win ([-30 60] ms),
                info (list of text lines added to the notes), unit ('uV')
    Returns a dict: latency, map, gfp, split, blocks, p_change, when, rho,
    testable, changed, summary, notes."""
    opts = dict(opts or {})
    n_blocks = int(opts.get('nBlocks') or 5)
    n_perm = int(opts.get('nPerm') or 1000)
    seed = int(opts['seed']) if opts.get('seed') is not None else 1
    win = opts.get('win') if opts.get('win') is not None else [-30, 60]
    info = list(opts.get('info') or [])
    unit = opts.get('unit') or 'uV'

    data = np.asarray(data, float)
    times = np.asarray(times, float).ravel()
    n_chan, n_t, n_b = data.shape
    pre = times < -50                                     # before the QRS onset
    X = data
    if pre.any():
        X = X - X[:, pre, :].mean(axis=1, keepdims=True)  # each epoch's offset removed
    erp = _trimmean_last(data, 20)
    if np.median(np.abs(erp.mean(axis=1))) > np.median(erp.max(axis=1) - erp.min(axis=1)):
        warnings.warn("cfa_map: the channels' offsets exceed the heartbeat waveform: the data are "
                      'not high-pass filtered, and the QRS map shows the offsets. Filter the data first.')
    iQ = np.flatnonzero((times >= win[0]) & (times <= win[1]))
    if iQ.size == 0 or n_chan < 3 or n_b < 20:
        raise ValueError(f'cfa_map: no latency in [{win[0]:g} {win[1]:g}] ms, fewer than 3 channels, '
                         'or fewer than 20 heartbeats.')
    kq = int(iQ[int(np.argmax(erp[:, iQ].std(axis=0, ddof=1)))])
    cfa = {'latency': float(times[kq]), 'map': erp[:, kq].copy()}
    cfa['gfp'] = float(cfa['map'].std(ddof=1))

    # Map of each heartbeat around the QRS latency; split points and blocks
    Y = X[:, max(0, kq - 1):min(n_t - 1, kq + 1) + 1, :].mean(axis=1)   # channels x beats
    ks = np.unique(round_int(colon(.2, .05, .8) * n_b)).astype(np.int64)  # beats before each split
    n_blocks = max(2, min(n_blocks, n_b // 10))
    edges = round_int(linspace(0, n_b, n_blocks + 1)).astype(np.int64)
    B = np.zeros((n_b, n_blocks))
    for b in range(n_blocks):
        B[edges[b]:edges[b + 1], b] = 1

    rS, rB = _map_r(Y, ks, B)
    rs = RandStream(seed)
    nS = np.zeros((n_perm, ks.size))
    nBk = np.zeros((n_perm, n_blocks))
    for p in range(n_perm):
        nS[p], nBk[p] = _map_r(Y[:, rs.randperm(n_b) - 1], ks, B)
    zS, zSn = _zscore_null(rS, nS)
    zB, zBn = _zscore_null(rB, nBk)
    pS, pB = _perm_p(zS, zSn), _perm_p(zB, zBn)
    cfa['p_change'] = min(1.0, 2 * min(pS, pB))

    bt = np.asarray(beat_time, float).ravel() / 60
    mS, mB = _median_cols(nS), _median_cols(nBk)
    with np.errstate(divide='ignore', invalid='ignore'):
        cfa['split'] = {'minutes': bt[ks - 1], 'r': rS, 'r_random': mS,
                        'r_random_lo': prctile_last(nS.T, 2.5), 'rho': rS / mS}
    cfa['blocks'] = []
    np_err = np.seterr(divide='ignore', invalid='ignore')
    for b in range(n_blocks):
        first, last = int(edges[b]), int(edges[b + 1]) - 1
        cfa['blocks'].append({'beats': np.array([first, last]),
                              'minutes': bt[[first, last]], 'r': float(rB[b]),
                              'r_random': float(mB[b]),
                              'r_random_lo': float(prctile_last(nBk[:, b], 2.5)),
                              'rho': float(np.divide(rB[b], mB[b]))})
    np.seterr(**np_err)
    # Largest change: lowest z-score of the comparison with the lower p
    cfa['testable'] = bool(mS.max() >= .5)
    if pS <= pB:
        i = _first_min(zS)
        cfa['when'] = np.array([bt[ks[i] - 1]])
        r0, m0 = rS[i], mS[i]
    else:
        i = _first_min(zB)
        cfa['when'] = cfa['blocks'][i]['minutes']
        r0, m0 = rB[i], mB[i]
    cfa['rho'] = float(r0 / m0) if m0 >= .5 else np.nan
    cfa['changed'] = bool(cfa['testable'] and cfa['p_change'] < .01 and cfa['rho'] < .95)

    # Notes
    when = '-'.join(f'{m:.1f}' for m in np.atleast_1d(cfa['when']))
    if not cfa['testable']:
        cfa['summary'] = ('Not testable: the QRS map of half the heartbeats is too noisy (correlation of '
                          f'two random halves {mS.max():.2f}, < .5). A weak QRS map is common after '
                          'cleaning or heart-artifact removal.')
    elif cfa['changed']:
        cfa['summary'] = (f"CHANGED at {when} min (p = {cfa['p_change']:.3f}; noise-corrected map "
                          f"correlation there {cfa['rho']:.2f}): the head or body position or the "
                          'electrodes may have moved, or the time-locking (e.g. a PPG pulse arrival '
                          'time that drifts, or R-peaks detected on another wave).')
    else:
        cfa['summary'] = f"Stable (p = {cfa['p_change']:.3f})."
    L = [f"QRS map (cardiac field artifact): {cfa['latency']:g} ms after the R-peak, GFP "
         f"{cfa['gfp']:.2f} {unit}, {n_chan:d} channels, {n_b:d} heartbeats."]
    L += info + [cfa['summary'], '',
                 'Map of the heartbeats before vs after each time point (r; random order: the same '
                 'with the heartbeats shuffled, what noise alone gives):']
    for i in range(ks.size):
        L.append(f"  {bt[ks[i] - 1]:5.1f} min: r = {rS[i]:.3f}, random order {mS[i]:.3f} "
                 f"(2.5th percentile {cfa['split']['r_random_lo'][i]:.3f})")
    L.append('Map of each block vs all other heartbeats:')
    for b in range(n_blocks):
        m = cfa['blocks'][b]['minutes']
        L.append(f"  {m[0]:.1f}-{m[1]:.1f} min: r = {rB[b]:.3f}, random order {mB[b]:.3f} "
                 f"(2.5th percentile {cfa['blocks'][b]['r_random_lo']:.3f})")
    L += ['', 'How to use it:',
          '- Compare conditions or sessions on this map (spatial correlation of their maps). Different '
          'maps mean that the cardiac field artifact left in the data differs, which alone can produce '
          'HEP differences, mostly at latencies where the HEP maps resemble the QRS map (r_CFA in the '
          'HEP figure).',
          "- The map follows the orientation of the heart's electrical axis relative to the electrodes: "
          'posture (lying, sitting, standing, lying on one side), the orientation of the head relative '
          'to the torso (turning, nodding: Dirlich et al., 1997), electrode positions and the reference, '
          'and body build.',
          '- Record all conditions in the same posture, with the head supported in the same position. '
          'Posture also changes the HEP itself (larger lying down than upright; Plantard et al., 2025).',
          '- The stability test only sees large lasting changes: in a simulation on 12 recordings of '
          '120-370 heartbeats, a 30-degree head turn for half of the recording was detected in 3-4 of '
          '12, a 20-degree turn in 1-2, a 10-degree turn in 0-1, with no false alarm. A stable result '
          'does not exclude movements. A change can also come from the time-locking: a PPG pulse '
          'arrival time that drifts by ~20 ms or more, or R-peaks detected on another wave.',
          '- References: Dirlich, Vogl, Plaschke & Strian (1997), Electroencephalography and Clinical '
          'Neurophysiology 102:307-315. Plantard et al. (2025), Journal of Neurophysiology 134:830-842.']
    cfa['notes'] = L
    return cfa


def _map_r(Y, ks, B):
    """Correlation of the mean map before vs after each split point (ks:
    number of beats before it), and of each block's mean map vs the mean map
    of the other beats."""
    n = Y.shape[1]
    C = np.cumsum(Y, axis=1)
    before = C[:, ks - 1] / ks
    after = (C[:, -1:] - C[:, ks - 1]) / (n - ks)
    rS = _colcorr(before, after)
    nb = B.sum(axis=0)
    Bs = Y @ B
    rB = _colcorr(Bs / nb, (C[:, -1:] - Bs) / (n - nb))
    return rS, rB


def _colcorr(A, B):
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (A * B).sum(axis=0) / np.sqrt((A ** 2).sum(axis=0) * (B ** 2).sum(axis=0))


def _perm_p(z, zn):
    """Share of permutations whose lowest z-score is as low as the observed
    one (1 if nothing could be computed)."""
    if np.all(np.isnan(z)):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mn = np.nanmin(zn, axis=1)
    return float(((mn <= np.nanmin(z)).sum() + 1) / (zn.shape[0] + 1))


def _zscore_null(r, rn):
    """z-scores of the observed and permuted correlations against the
    permuted ones (median and SD)."""
    m = _median_cols(rn)
    s = rn.std(axis=0, ddof=1)
    s[s == 0] = np.finfo(float).eps
    return (r - m) / s, (rn - m) / s


def cfa_amplitude(D, beats, fs):
    """Heart-locked EEG amplitude: RMS over channels of the heartbeat-locked
    average, relative to its mean from -200 to -100 ms, in the QRS window
    (-50 to 100 ms) and the late window (200 to 500 ms). beats: 0-based
    samples. Returns [QRS, late] (NaN with fewer than 10 heartbeats)."""
    D = np.asarray(D, float)
    w = np.arange(int(round_int(-0.2 * fs)), int(round_int(0.5 * fs)) + 1)
    beats = np.asarray(beats, np.int64).ravel()
    beats = beats[(beats + w[0] >= 0) & (beats + w[-1] <= D.shape[1] - 1)]
    if beats.size < 10:
        return np.array([np.nan, np.nan])
    avg = D[:, beats[:, None] + w[None, :]].sum(axis=1) / beats.size
    t = w / fs
    avg = avg - avg[:, t < -0.1].mean(axis=1, keepdims=True)
    q = (t >= -0.05) & (t <= 0.1)
    late = (t >= 0.2) & (t <= 0.5)
    return np.array([math.sqrt((avg[:, q] ** 2).mean(axis=0).mean()),
                     math.sqrt((avg[:, late] ** 2).mean(axis=0).mean())])


def cfa_report(before, after, label):
    """Print and return the heart-locked EEG amplitude before and after a
    heart artifact removal (cfa_before, cfa_after: QRS window;
    cfa_late_before, cfa_late_after: late window)."""
    S = {'cfa_before': float(before[0]), 'cfa_after': float(after[0]),
         'cfa_late_before': float(before[1]), 'cfa_late_after': float(after[1])}
    with np.errstate(divide='ignore', invalid='ignore'):
        print(f'Heart-locked EEG amplitude ({label}): -50 to 100 ms {before[0]:.2f} -> {after[0]:.2f} uV '
              f'({100 * (1 - after[0] / before[0]):.0f}% reduction); 200 to 500 ms {before[1]:.2f} -> '
              f'{after[1]:.2f} uV ({100 * (1 - after[1] / before[1]):.0f}%). ')
    return S
