"""compute_hep_tf - Heartbeat-locked time-frequency measures (HRSP, HRPC) and
the surrogate heartbeat control, from continuous (cleaned) EEG.

Python port of BrainBeats functions/compute_hep_tf.m (main, v1.7); see its
header for the methods. In short:
  hep            average of the epochs of the beats used (channels x times)
  power, hrsp    mean power across heartbeats of a zero-phase complex Morlet
                 transform (wavelets normalised so that a sinusoid of
                 amplitude A gives A^2), and in dB relative to its mean over
                 the window
  power_induced, hrsp_induced
                 the same for the power not phase-locked to the heartbeats:
                 N/(N-1) (power - |mean coefficient|^2)
  hrpc           pairwise phase consistency (Vinck et al., 2010)
  prestim        (opts['prestim']) each heartbeat's induced power per band,
                 averaged over the window latencies and the band's frequencies
Surrogates (opts['nSurr'] > 0): one surrogate beat at a random position in
each inter-beat interval of the whole train (opts['allBeats']), as many as
the real beats, away from edges, discontinuities and excluded spans;
nSurrHep (>= 1000) trains for the HEP, the first nSurr also for HRSP and HRPC.
Each point is compared with its surrogate distribution: z, p (two-sided
Gaussian for HEP and HRSP, one-sided exponential exp(-(1+z)) for HRPC),
p_fdr (Benjamini-Hochberg), p_emp, and family-wise p_tmax (max statistic,
each surrogate standardised by the others) and, with opts['stat'] 'tfce',
TFCE along time (E 0.5, H 2, dh 0.1).

The random draws are MATLAB's (brainbeats.mlrand.RandStream, twister): the
same seed gives the same surrogates as MATLAB main.

Conventions: sample indices are 0-based (beats, allBeats, boundaries, the
spans of exclude and the returned beats: MATLAB's minus 1). opts keys are
those of the MATLAB struct (freqs, cycles, tstep, tf, nSurr, nSurrHep, stat,
allBeats, boundaries, exclude, seed, hep_times, keepNull, prestim with win,
bands, names). Returns (tf, surr) dicts; surr is None without surrogates.
Arrays keep MATLAB's dimension order (channels x freqs x times, the
surrogates last); the surrogate time-frequency nulls are float32, as MATLAB's
single.

Copyright (C) Cedric Cannard, 2026 (MATLAB); Python port 2026.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.special import erfc

from .matlab_utils import fdr_bh
from .mlmath import colon, nextpow2, round_int
from .mlrand import RandStream

__all__ = ['compute_hep_tf', 'tfce_time', 'surrogate_stats', 'fwer_stats', 'fwer_tf',
           'valid_beats', 'mean_epochs', 'morlet_kernels', 'prctile_last', 'run_extent']


def _get(opts, key, default):
    v = opts.get(key)
    if v is None or (not isinstance(v, str) and np.size(v) == 0):
        return default
    return v


def compute_hep_tf(X, fs, beats, win, opts=None):
    """X: continuous data (channels x samples, or one vector); fs: Hz; beats:
    0-based heartbeat samples; win: [start end] ms; opts: see the module
    header. Returns (tf, surr)."""
    opts = dict(opts or {})
    freqs = np.atleast_1d(np.asarray(_get(opts, 'freqs', np.arange(4, 31)), float))
    cycles = float(_get(opts, 'cycles', 5))
    tstep = float(_get(opts, 'tstep', 10))
    do_tf = bool(_get(opts, 'tf', True))
    n_surr = int(_get(opts, 'nSurr', 0))
    n_surr_hep = int(_get(opts, 'nSurrHep', 1000 * (n_surr > 0)))
    n_surr_hep = max(n_surr_hep, n_surr) * (n_surr > 0)
    bnd = np.atleast_1d(np.asarray(_get(opts, 'boundaries', np.empty(0)), float))
    seed = int(_get(opts, 'seed', 1))

    X = np.atleast_2d(np.asarray(X, float))
    n_chan, n_pts = X.shape
    beats = np.asarray(round_int(np.asarray(beats, float).ravel()), np.int64)
    n_f = freqs.size

    # Output time points (every k samples, ~tstep ms)
    k = max(1, int(round_int(tstep / 1000 * fs)))
    i0, i1 = int(round_int(win[0] / 1000 * fs)), int(round_int(win[1] / 1000 * fs))
    t_idx = np.arange(i0, i1, k, dtype=np.int64)            # i0:k:i1-1
    times = t_idx / fs * 1000
    hep_idx = np.arange(i0, i1, dtype=np.int64)
    if opts.get('hep_times') is not None and np.size(opts['hep_times']):
        hep_idx = np.asarray(round_int(np.asarray(opts['hep_times'], float).ravel() / 1000 * fs),
                             np.int64)

    # Wavelet support; windows must stay in the data, not cross a discontinuity
    sig = cycles / (2 * np.pi * freqs)
    half = int(math.ceil(3 * sig.max() * fs)) if do_tf else 0
    lims_v = (int(hep_idx[0]), int(hep_idx[-1]))

    def ok_beat(b):
        return valid_beats(b, lims_v, half, n_pts, bnd)

    v = ok_beat(beats)
    if not v.all():
        print(f'compute_hep_tf: {int((~v).sum())}/{v.size} heartbeats too close to the edges or '
              'to a discontinuity were left out. ')
    beats = beats[v]
    n_b = beats.size
    if n_b < 10:
        raise ValueError('compute_hep_tf: fewer than 10 heartbeats.')

    # Data rejected by the cleaning or outside the epochs ('exclude')
    excl = np.asarray(_get(opts, 'exclude', np.zeros((0, 2))), float).reshape(-1, 2)
    lims = (hep_idx[0] - half, hep_idx[-1] + half)

    def in_excl(b):
        b = np.asarray(b).ravel()
        if not excl.shape[0]:
            return np.zeros(b.size, bool)
        return np.any((b[:, None] + lims[0] <= excl[None, :, 1])
                      & (b[:, None] + lims[1] >= excl[None, :, 0]), axis=1)

    tf_use = np.ones(n_b, bool)
    if do_tf and excl.shape[0]:
        tf_use = ~in_excl(beats)
        if not tf_use.all():
            print(f'compute_hep_tf: {int((~tf_use).sum())}/{n_b} heartbeats whose wavelet support '
                  'reaches data rejected by the cleaning or outside the epochs are left out of the '
                  'HRSP and HRPC. ')
        if tf_use.sum() < 10:
            raise ValueError('compute_hep_tf: fewer than 10 heartbeats for the HRSP and HRPC.')
    n_tf = int(tf_use.sum())

    # Surrogate heartbeat trains (one beat per inter-beat interval, up to 5 rounds)
    if n_surr > 0:
        rs = RandStream(seed)
        all_b = np.sort(np.asarray(round_int(np.asarray(_get(opts, 'allBeats', beats),
                                                        float).ravel()), np.int64))
        ibi = np.diff(all_b)
        surr_beats = []
        for _ in range(n_surr_hep):
            b = np.zeros(0, np.int64)
            for _r in range(5):
                c = all_b[:-1] + np.floor(rs.rand(ibi.size) * ibi).astype(np.int64)
                b = np.concatenate([b, c[ok_beat(c) & ~in_excl(c)]])
                if b.size >= n_b:
                    break
            if b.size > n_b:
                b = b[rs.randperm(b.size, n_b) - 1]
            surr_beats.append(np.sort(b))
        n_per = np.array([b.size for b in surr_beats])
        if (n_per == 0).any():
            raise ValueError('compute_hep_tf: no valid position for the surrogate beats (edges, '
                             'discontinuities, rejected data).')
        if n_per.min() < n_b:
            warnings.warn(f'{int((n_per < n_b).sum())} of {n_surr_hep} surrogate trains have fewer '
                          f'beats than the HEP (fewest: {n_per.min()} of {n_b}): few positions avoid '
                          'the edges, discontinuities and rejected data, so the surrogate band is wider.')

    # HEP: average of the same beats (and surrogates)
    tf = {'hep': mean_epochs(X, beats, hep_idx), 'hep_times': hep_idx / fs * 1000}
    surr = None
    do_tfce = False
    if n_surr > 0:
        surr = {'nSurr': n_surr, 'nSurrHep': n_surr_hep, 'stat': str(_get(opts, 'stat', 'tmax'))}
        do_tfce = surr['stat'].lower() == 'tfce'
        null_hep = np.empty(tf['hep'].shape + (n_surr_hep,))
        for s in range(n_surr_hep):
            null_hep[:, :, s] = mean_epochs(X, surr_beats[s], hep_idx)
        surr['hep'] = surrogate_stats(tf['hep'], null_hep, 'both')
        surr['hep'] = fwer_stats(surr['hep'], null_hep, do_tfce)
        surr_beats = surr_beats[:n_surr]
        if _get(opts, 'keepNull', False):
            surr['hep']['null'] = null_hep
        del null_hep
        if do_tf and n_tf < n_b:               # as many surrogate beats as heartbeats used
            for s in range(n_surr):
                b = surr_beats[s]
                if b.size > n_tf:
                    surr_beats[s] = np.sort(b[rs.randperm(b.size, n_tf) - 1])

    tf.update(times=times, freqs=freqs, cycles=cycles, nBeats=n_b, beats=beats, tf_beats=tf_use)
    if not do_tf:
        return tf, surr

    # Pre-R-peak power of each heartbeat (induced, per band)
    pre = opts.get('prestim')
    do_pre = bool(pre)
    if do_pre:
        pwin = np.asarray(pre['win'], float).ravel()
        t_pre = t_idx[(times >= pwin[0]) & (times <= pwin[1])]
        pbands = np.atleast_2d(np.asarray(pre['bands'], float))
        n_band = pbands.shape[0]
        band_of = np.zeros(n_f, int)                      # 1-based band, 0 = none
        for ib in range(n_band):
            inb = (freqs >= pbands[ib, 0]) & (freqs < pbands[ib, 1])
            if (band_of[inb] > 0).any():
                raise ValueError('compute_hep_tf: the pre-R-peak bands overlap.')
            band_of[inb] = ib + 1
        n_per_band = np.bincount(band_of[band_of > 0] - 1, minlength=n_band)
        pre_pow = np.zeros((n_chan, n_band, n_b))

    # Zero-phase Morlet kernels (FFT), amplitude-normalised
    nfft = 2 ** nextpow2(n_pts + 2 * half + 1)
    W = morlet_kernels(freqs, sig, fs, nfft)

    n_t = t_idx.size
    tf['power'] = np.full((n_chan, n_f, n_t), np.nan)
    tf['power_induced'] = tf['power'].copy()
    tf['hrpc'] = tf['power'].copy()
    if n_surr > 0:
        null_p = np.zeros((n_chan, n_f, n_t, n_surr), np.float32)
        null_c = np.zeros_like(null_p)
        null_pi = np.zeros_like(null_p)
        n_per = np.array([b.size for b in surr_beats])
        K = int(n_per.max())
        SB = np.empty((K, n_surr), np.int64)          # beats x sets, padded with the first beat
        for s in range(n_surr):
            SB[:n_per[s], s] = surr_beats[s]
            SB[n_per[s]:, s] = surr_beats[s][0]
        blk = max(1, min(n_surr, int(2e6 // (K * n_t))))
    b_tf = beats[tf_use]
    for ic in range(n_chan):
        FX = np.fft.fft(X[ic], nfft)
        for jf in range(n_f):
            co = np.fft.ifft(FX * W[jf])[:n_pts]
            pw, pc, pwi = _tf_stats(co, b_tf, t_idx)
            tf['power'][ic, jf] = pw
            tf['power_induced'][ic, jf] = pwi
            tf['hrpc'][ic, jf] = pc
            if do_pre and band_of[jf] > 0 and t_pre.size:
                C = co[beats[:, None] + t_pre[None, :]]                # beats x latencies
                ib = band_of[jf] - 1
                pre_pow[ic, ib] += np.mean(np.abs(C - C.mean(axis=0)) ** 2, axis=1) / n_per_band[ib]
            if n_surr > 0:
                for a in range(0, n_surr, blk):
                    s = slice(a, min(n_surr, a + blk))
                    pwS, pcS, pwiS = _tf_stats_many(co, SB[:, s], n_per[s], t_idx)
                    null_p[ic, jf, :, s] = pwS
                    null_pi[ic, jf, :, s] = pwiS
                    null_c[ic, jf, :, s] = pcS
    with np.errstate(divide='ignore', invalid='ignore'):
        tf['hrsp'] = 10 * np.log10(tf['power'] / tf['power'].mean(axis=2, keepdims=True))
        tf['hrsp_induced'] = 10 * np.log10(tf['power_induced']
                                           / tf['power_induced'].mean(axis=2, keepdims=True))
    if do_pre:
        if not t_pre.size:
            pre_pow[:] = np.nan
        else:
            pre_pow[:, n_per_band == 0, :] = np.nan
        pre_pow[:, :, ~tf_use] = np.nan      # wavelet support reaching rejected or unchecked data
        tf['prestim'] = {'win': pwin, 'names': list(pre.get('names', [])), 'bands': pbands,
                         'power': pre_pow}

    if n_surr > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            nP = null_p.astype(float)
            del null_p
            null_h = 10 * np.log10(nP / nP.mean(axis=2, keepdims=True))
            surr['hrsp'] = fwer_tf(surrogate_stats(tf['hrsp'], null_h, 'both'), null_h, do_tfce)
            nP = null_pi.astype(float)
            del null_pi
            null_h = 10 * np.log10(nP / nP.mean(axis=2, keepdims=True))
            del nP
            surr['hrsp_induced'] = fwer_tf(surrogate_stats(tf['hrsp_induced'], null_h, 'both'),
                                           null_h, do_tfce)
            del null_h
            nC = null_c.astype(float)
            del null_c
            surr['hrpc'] = fwer_tf(surrogate_stats(tf['hrpc'], nC, 'exponential'), nC, do_tfce)
    return tf, surr


# ------------------------------------------------------------- subfunctions
def valid_beats(b, lims, half, n_pts, bnd=None):
    """Beats (0-based) whose window lims (samples) plus the wavelet support
    stays in the data without crossing a discontinuity (0-based positions)."""
    b = np.asarray(b)
    a = b + lims[0] - half
    z = b + lims[1] + half
    v = (a >= 0) & (z <= n_pts - 1)
    if bnd is not None:
        for x in np.atleast_1d(bnd):
            v &= ~((x > a) & (x < z))
    return v


def mean_epochs(X, beats, idx):
    """Average of the epochs X[:, beats + idx] (channels x times), summed
    beat by beat as MATLAB's loop."""
    return X[:, np.asarray(beats)[:, None] + np.asarray(idx)[None, :]].sum(axis=1) / len(beats)


def morlet_kernels(freqs, sig, fs, nfft):
    """FFT of the zero-phase Morlet kernels (freqs x nfft): kernel centre at
    index 0, 2 w / sum|w| (a sinusoid of amplitude A gives |coef| = A)."""
    W = np.empty((len(freqs), nfft), complex)
    for i, (f, s) in enumerate(zip(freqs, sig)):
        m = math.ceil(3 * s * fs)
        tk = np.arange(-m, m + 1, dtype=float)
        w = np.exp(-(tk / fs) ** 2 / (2 * s ** 2)) * np.exp(1j * (2 * np.pi * f * tk / fs))
        w = 2 * w / np.sum(np.abs(w))
        wp = np.zeros(nfft, complex)
        wp[:w.size] = w
        W[i] = np.fft.fft(np.roll(wp, -m))
    return W


def _tf_stats(co, beats, t_idx):
    """Mean power, pairwise phase consistency and induced power across beats."""
    N = beats.size
    C = co[beats[:, None] + t_idx[None, :]]                        # beats x times
    pw = np.mean(np.abs(C) ** 2, axis=0)
    pwi = np.fmax(0, N / (N - 1) * (pw - np.abs(C.mean(axis=0)) ** 2))
    z = C / np.abs(C)
    pc = (np.abs(z.sum(axis=0)) ** 2 - N) / (N * (N - 1))
    return pw, pc, pwi


def _tf_stats_many(co, B, n, t_idx):
    """_tf_stats of several sets of beats (columns of B, padded after their
    n[s] beats): outputs times x sets."""
    K = B.shape[0]
    w = (np.arange(K)[:, None] < n[None, :])[:, :, None]          # beats x sets x 1
    C = co[B[:, :, None] + t_idx[None, None, :]]                   # beats x sets x times
    z = (C / np.abs(C)) * w
    C = C * w
    pw = (np.abs(C) ** 2).sum(axis=0).T / n                        # times x sets
    pwi = np.fmax(0, n / (n - 1) * (pw - np.abs(C.sum(axis=0).T / n) ** 2))
    pc = (np.abs(z.sum(axis=0).T) ** 2 - n) / (n * (n - 1))
    return pw, pc, pwi


def prctile_last(A, p):
    """MATLAB prctile(A, p, ndims(A)) (exact method, NaN left out)."""
    A = np.sort(np.asarray(A, float), axis=-1)                     # NaN last
    n = (~np.isnan(A)).sum(axis=-1)
    r = (p / 100) * n + 0.5
    k = np.floor(r)
    kp1 = np.minimum(k + 1, n)
    r = r - k
    k = np.where(k < 1, 1, k)
    ki = (np.maximum(k, 1) - 1).astype(np.int64)[..., None]
    kpi = (np.maximum(kp1, 1) - 1).astype(np.int64)[..., None]
    xk = np.take_along_axis(A, ki, -1)[..., 0]
    xkp1 = np.take_along_axis(A, kpi, -1)[..., 0]
    y = r * xkp1 + (1 - r) * xk
    y = np.where((r == 0) | (xk == xkp1), xk, y)
    return np.where(n == 0, np.nan, y)


def surrogate_stats(real, null, tail):
    """Compare each point with its surrogate distribution (last axis)."""
    n = null.shape[-1]
    S = {}
    S['null_mean'] = null.mean(axis=-1)
    S['null_sd'] = null.std(axis=-1, ddof=1)
    S['null_lo'] = prctile_last(null, 2.5)
    S['null_hi'] = prctile_last(null, 97.5)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        S['z'] = (real - S['null_mean']) / S['null_sd']
        if tail == 'both':
            S['p'] = erfc(np.abs(S['z']) / np.sqrt(2))
            dev = np.abs(null - S['null_mean'][..., None])
            S['p_emp'] = ((dev >= np.abs(real - S['null_mean'])[..., None]).sum(axis=-1) + 1) / (n + 1)
        else:
            S['p'] = np.fmin(1, np.exp(-(1 + S['z'])))      # z + 1 ~ Exp(1) under the null
            S['p_emp'] = ((null >= real[..., None]).sum(axis=-1) + 1) / (n + 1)
    S['p_emp'] = np.where(np.isnan(S['z']), np.nan, S['p_emp'])
    S['p_fdr'] = fdr_bh(S['p'])
    return S


def fwer_tf(S, null, do_tfce):
    """fwer_stats of a time-frequency measure: channels x frequencies as rows,
    TFCE along time."""
    sz = S['z'].shape
    n_t = sz[-1]
    R = {'z': S['z'].reshape(-1, n_t), 'null_mean': S['null_mean'].reshape(-1, n_t),
         'null_sd': S['null_sd'].reshape(-1, n_t)}
    R = fwer_stats(R, null.reshape(-1, n_t, null.shape[-1]), do_tfce)
    S['p_tmax'] = R['p_tmax'].reshape(sz)
    S['tmax_thresh'] = R['tmax_thresh']
    if do_tfce:
        S['tfce'] = R['tfce'].reshape(sz)
        S['p_tfce'] = R['p_tfce'].reshape(sz)
        S['tfce_thresh'] = R['tfce_thresh']
    return S


def _count_ge(sorted_max, v):
    """For each v: how many of the (ascending) sorted maxima are >= v."""
    return sorted_max.size - np.searchsorted(sorted_max, v, side='left')


def fwer_stats(S, null, do_tfce):
    """Family-wise control over all points (rows x times) from the
    surrogates (rows x times x surrogates): max statistic and, with
    do_tfce, TFCE along time; each surrogate standardised by the mean and SD
    of the others."""
    nS = null.shape[2]
    z = np.where(np.isfinite(S['z']), S['z'], 0.0)
    if do_tfce:
        S['tfce'] = tfce_time(z)
    max_z = np.zeros(nS)
    max_t = np.zeros(nS)
    chunk = max(1, int(5e6 // z.size))
    SS = ((nS - 1) * S['null_sd'] ** 2)[:, :, None]
    mu = S['null_mean'][:, :, None]
    for a in range(0, nS, chunk):
        b = min(nS, a + chunk)
        d = null[:, :, a:b] - mu
        with np.errstate(divide='ignore', invalid='ignore'):
            zn = (d * nS / (nS - 1)) / np.sqrt(np.maximum(SS - d ** 2 * nS / (nS - 1), 0) / (nS - 2))
        zn[~np.isfinite(zn)] = 0
        max_z[a:b] = np.abs(zn).max(axis=(0, 1))
        if do_tfce:
            rows, n_t, nb = zn.shape
            Tn = tfce_time(zn.transpose(0, 2, 1).reshape(-1, n_t))
            max_t[a:b] = np.abs(Tn).reshape(rows, nb, n_t).max(axis=(0, 2))
    smz = np.sort(max_z)
    S['p_tmax'] = (_count_ge(smz, np.abs(z)) + 1) / (nS + 1)
    k = math.ceil(.05 * (nS + 1)) - 1
    S['tmax_thresh'] = float(smz[::-1][k - 1]) if k >= 1 else np.nan
    if do_tfce:
        smt = np.sort(max_t)
        S['p_tfce'] = (_count_ge(smt, np.abs(S['tfce'])) + 1) / (nS + 1)
        S['tfce_thresh'] = float(smt[::-1][k - 1]) if k >= 1 else np.nan
    return S


def tfce_time(Z):
    """TFCE of each row of Z (series x times) along time, signed (E 0.5, H 2,
    dh 0.1); each height computed only for the series that reach it."""
    E, H, dh = 0.5, 2, 0.1
    Zt = np.asarray(Z, float).T                                    # times x series
    T = np.zeros_like(Zt)
    for sgn in (1, -1):
        Zs = np.maximum(sgn * Zt, 0)
        if Zs.size == 0:
            continue
        top_all = Zs.max(axis=0)
        ord_ = np.argsort(-top_all, kind='stable')                 # descending, stable
        top = top_all[ord_]
        Zs = Zs[:, ord_]
        Ts = np.zeros_like(Zs)
        for h in colon(dh, dh, top[0]):
            a = int(np.searchsorted(-top, -h, side='right'))     # series 0:a reach h
            M = Zs[:, :a] >= h
            Ts[:, :a] += (h ** H * dh) * (run_extent(M) ** E) * M
        T[:, ord_] += sgn * Ts
    return T.T


def run_extent(M):
    """Length of the run of True values (down each column) that each element
    of M belongs to; 0 where M is False."""
    M = np.asarray(M, bool)
    Mi = M.astype(np.int64)
    c = np.cumsum(Mi, axis=0)
    left = c - np.maximum.accumulate(c * ~M, axis=0)
    c = np.cumsum(Mi[::-1], axis=0)
    right = (c - np.maximum.accumulate(c * ~M[::-1], axis=0))[::-1]
    return (left + right - 1) * M
