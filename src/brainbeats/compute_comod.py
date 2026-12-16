"""compute_comod - Brain-heart comodulation coherence: how strongly the power of
each EEG rhythm and the heart period fluctuate together, at each speed of
fluctuation (modulation frequency), with and without the part that respiration
explains. Python port of compute_comod.m.

For each channel and carrier frequency, the log power envelope of the EEG (on a
4-5 Hz grid) is set against the heart period (each NN interval placed at its
middle):
  - coherence (total) and partial coherence given respiration, per modulation
    frequency (Welch: 50% overlap, linear trend removed, Hann taper) and per
    modulation band (LF 0.04-0.15 Hz, HF 0.15-0.4 Hz: mean over its frequencies);
  - lag (s): the slope of the phase of the coherency over each band, > 0 when the
    EEG envelope changes first, with its 95% confidence interval (jackknife over
    the segments). Temporal precedence, not causation: direction is tested by
    compute_coupling;
  - with an ECG channel, a reference: the same measures for the ECG channel's own
    envelopes, i.e. what a cardiac signal leaking into the EEG gives.
Null: the heart and respiration series circularly shifted against the EEG over
the joined runs of complete data (the shifts are MATLAB's, same seed). Values are
the excess over the null mean; p = share of shifts at least as large; p_corr:
corrected over the tests (largest z-score over them). p alone is for description:
it is too small in the extreme, above all below ~6 min of clean data. See
compute_comod.m for the measurements behind the settings.

References: Bendat & Piersol (2010), Random Data, 4th ed.; Nolte et al. (2008),
Phys Rev Lett 100, 234101; Piper et al. (2014), New J Phys 16, 115012.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import numpy as np
import scipy.signal as _sig

from .comod import (auto_spectrum, band_index, band_means, coherences, comod_envelopes,
                    comod_segments, comod_stats, freq_first, runs_of, segment_operator,
                    segment_transform)
from .matlab_utils import matlab_round
from .mlrand import RandStream
from .mlsignal import filtfilt_sos, findpeaks, interp1, movmax
from .var_model import one_blas_thread

__all__ = ['compute_comod']

ECG_REGION = 'ECG channel'
_NAN = float('nan')


def compute_comod(X, fs, NN_t, NN, resp=None, opt=None):
    """Comodulation coherence of each EEG channel with the heart period.

    X         (channels, samples) EEG (cardiac field removed: get_coupling_series
              with broadband=True), NaN where samples are missing. Gaps of up to 1 s
              are bridged; a channel with no signal is left out (NaN in the outputs)
    fs        sampling rate (Hz)
    NN_t, NN  times (s, first sample 0) of the beat closing each NN interval, and NN
              intervals (s)
    resp      dict, all optional: 'signal' (samples: a respiration channel), 'series'
              (other respiration proxies, (n, times)) at 't' (s) with 'names'
    opt       dict, all optional: synthetic (per NN interval: synthetic beats of
              clean_rr), ecg (samples: ECG channel, for the reference), regions (list
              of dicts: name, chans), bands, band_names, carriers (Hz), seglen (s or
              'auto': 60 s, 30 s with fewer than 20 segments), mod_bands ((0.04,
              0.15), (0.15, 0.4)), mod_names, fmax (0.5 Hz), nnull (500), nnull_ecg
              (50), nn_stamp ('middle' or 'end'), seed (0)

    Returns a dict, with MATLAB's field names and array orders:
      carriers, f (modulation frequencies, Hz), mod_bands, mod_names, bands,
      band_names, seglen, fs_g (grid rate), K (segments), cond_names (conditioning
      series), breath_rate (per min; respiration channel only), warnings
      coh, pcoh, coh_null, pcoh_null   (channels, carriers, frequencies), float32
      chan     (channels, carriers, modulation bands): coh, pcoh, coh_null,
               pcoh_null, p_coh, p_pcoh, lag (s), psi (phase-slope index)
      band     (channels, EEG bands, modulation bands): coh, pcoh (excess over the
               null mean); p, p_corr, lag, lag_lo, lag_hi (of pcoh; s, 95% CI);
               coh_p, coh_p_corr, coh_lag, coh_lag_lo, coh_lag_hi (of coh)
      ecg_ref  with an ECG, (carriers, modulation bands): coh, pcoh, coh_null,
               pcoh_null, p_pcoh, lag
      table    list of dicts, per region, band and modulation band: region, band,
               measure ('COH', 'PCOH', 'LAG'), freq, value, p, null_mean, lo, hi,
               p_corr
    """
    with one_blas_thread():
        return _compute(X, fs, NN_t, NN, dict(resp or {}), dict(opt or {}))


def _compute(X, fs, NN_t, NN, resp, opt):
    X = np.atleast_2d(np.asarray(X, float))
    fs = float(fs)
    n_chan = X.shape[0]
    NN_t = np.asarray(NN_t, float).ravel()
    NN = np.asarray(NN, float).ravel()
    o = dict(bands=((1, 4), (4, 8), (8, 13), (13, 30)), band_names=('delta', 'theta', 'alpha', 'beta'),
             carriers=None, seglen='auto', mod_bands=((0.04, 0.15), (0.15, 0.4)), mod_names=('LF', 'HF'),
             fmax=0.5, nnull=500, nnull_ecg=50, seed=0, synthetic=None, nn_stamp='middle', ecg=None,
             regions=None)
    o.update({k: v for k, v in opt.items() if v is not None})
    bands = np.atleast_2d(np.asarray(o['bands'], float))
    mod_bands = np.atleast_2d(np.asarray(o['mod_bands'], float))
    band_names, mod_names = list(o['band_names']), list(o['mod_names'])
    regions = o['regions'] or [{'name': 'all', 'chans': np.arange(n_chan)}]
    car = _carriers(o['carriers'], bands, fs)
    nc, nmb, nbd, nn = car.size, mod_bands.shape[0], bands.shape[0], int(o['nnull'])
    warn = []
    step = int(fs // 4)                                    # grid of >= 4 Hz, whole samples per bin
    fs_g = fs / step

    # EEG envelopes: E (carriers * channels, bins), row = channel + carrier * n_chan
    dead = ~(np.fmax.reduce(X, axis=1) > np.fmin.reduce(X, axis=1))      # flat, or all NaN
    if dead.all():
        raise ValueError('compute_comod: no channel with a signal.')
    if dead.any():
        warn.append(f'{int(dead.sum())} channel(s) without signal left out of the comodulation coherence.')
    Xb, gap = _bridge_gaps(X[~dead], matlab_round(fs))
    Eg, tg = comod_envelopes(Xb, fs, car, fs_g)
    del Xb
    n_b = tg.size
    Eg = Eg.transpose(1, 0, 2).reshape(-1, n_b)
    near = movmax(gap[:n_b * step].astype(float), 2 * int(matlab_round(fs / 2)) + 1)      # the filters' reach
    Eg[:, near.reshape(n_b, step).any(axis=1)] = np.nan
    Eg = _bridge_gaps(Eg, np.ceil(3 * fs_g))[0]
    E = np.zeros((n_chan * nc, n_b), np.float32)           # channels without signal: 0 (coherence NaN)
    E[np.tile(~dead, nc)] = Eg
    del Eg

    h = _heart_series(NN_t, NN, o['synthetic'], o['nn_stamp'], tg)

    # Conditioning series
    cond, names = [], []
    breath_rate = _NAN
    if resp.get('signal') is not None and np.size(resp['signal']):
        r = np.asarray(resp['signal'], float).ravel()
        if np.fmax.reduce(r) > np.fmin.reduce(r):
            ok = ~np.isnan(r)
            r = np.interp(np.arange(r.size), np.flatnonzero(ok), r[ok])
            amp, rate = _breaths(r, fs, tg)
            cond = [r[:n_b * step].reshape(n_b, step).mean(axis=1), amp, rate]
            names = ['resp', 'breath_amp', 'breath_rate']
            if np.isfinite(rate).any():
                breath_rate = float(np.nanmedian(rate))
        if breath_rate < 60 * mod_bands[0, 1]:
            warn.append('Breathing at %.1f per min falls in the LF band (below %.0f per min): LF coupling '
                        'depends on how well respiration is conditioned.' % (breath_rate, 60 * mod_bands[0, 1]))
    if resp.get('series') is not None and np.size(resp['series']):
        ts0 = np.asarray(resp['t'], float).ravel()
        for z, name in zip(np.atleast_2d(np.asarray(resp['series'], float)), resp['names']):
            ok = np.isfinite(z) & np.isfinite(ts0)
            if ok.sum() < 10:
                continue
            ts = ts0[ok]
            z = interp1(ts, z[ok], tg)
            with np.errstate(invalid='ignore'):            # no sample for > 5 s
                z[interp1(ts, ts, tg, 'next') - interp1(ts, ts, tg, 'previous') > 5] = np.nan
            cond.append(z)
            names.append(name)
    # A series with no variance, or that leaves less than half of the segments
    Ls = int(matlab_round(30 * fs_g))
    base = np.isfinite(E).all(axis=0) & np.isfinite(h)
    for j in range(len(names) - 1, -1, -1):
        ok = base & np.isfinite(cond[j])
        if (not ok.any() or cond[j][ok].max() == cond[j][ok].min()
                or _count_segments(ok, Ls) < 0.5 * _count_segments(base, Ls)):
            warn.append(f"Respiration series '{names[j]}' left out of the partial coherence: flat, or too many "
                        'gaps.')
            del cond[j], names[j]
    n_r = len(names)
    if n_r == 0:
        warn.append('No respiration: the partial coherence equals the coherence, and HF coupling may be the '
                    'respiratory drive of both the heart and the EEG.')
    Y = np.vstack([h, *cond])
    has_ecg = o['ecg'] is not None and np.size(o['ecg']) > 0
    if has_ecg:
        ec = comod_envelopes(np.asarray(o['ecg'], float).ravel(), fs, car, fs_g)[0][0].astype(float)  # double, as in MATLAB
        if _count_segments(base & np.isfinite(ec).all(axis=0), Ls) < 0.9 * _count_segments(base, Ls):
            has_ecg = False                                # it would cost EEG segments
            warn.append('No ECG reference: the ECG channel is flat or interrupted.')
        else:
            Y = np.vstack([Y, ec])

    # Segments
    valid = np.isfinite(E).all(axis=0) & np.isfinite(Y).all(axis=0)
    seglen = o['seglen']
    if isinstance(seglen, str):
        seglen = 60 if _count_segments(valid, int(matlab_round(60 * fs_g))) >= 20 else 30
    Ls = int(matlab_round(seglen * fs_g))
    seg = comod_segments(E, Y, fs_g, seglen, o['fmax'])
    f = seg['f']
    K = seg['start'].size
    if K < 4 + n_r:
        raise ValueError(f'compute_comod: {K} segments of {seglen:g} s, too few for the coherence (at least '
                         f'{4 + n_r}).')
    if K < 20:
        warn.append(f'{K} segments of {seglen:g} s: coherence is biased upward (about 1/K) and the partial '
                    'coherence more so; the null shares the bias, but single values are noisy.')
    sg = {**seg, 'Fy': seg['Fy'][:1 + n_r]}                # heart, respiration
    st = comod_stats(sg, mod_bands)

    # Null: the heart and respiration series circularly shifted against the EEG
    runs = [(a, e) for a, e in runs_of(valid) if e - a >= Ls]
    Yc = _joined(Y[:1 + n_r], runs, max(1, int(matlab_round(2 * fs_g))))
    pos = np.concatenate([np.arange(a, e) for a, e in runs])
    L = pos.size
    off = RandStream(o['seed']).randi((Ls, L - Ls), nn)
    where = np.full(n_b, -1)                               # place of each grid point in the joined runs
    where[pos] = np.arange(L)
    idx = where[seg['start'][:, None] + np.arange(Ls)]     # segments x samples
    B = segment_operator(Ls, Ls, f.size)
    n_e = E.shape[0]
    n_keep = min(nn, int(o['nnull_ecg'])) if has_ecg else 0
    Ncoh, Npc = np.empty((nn, nmb, n_e)), np.empty((nn, nmb, n_e))
    mc, mp = np.zeros((f.size, n_e)), np.zeros((f.size, n_e))
    Pe = freq_first(seg['Fe'])
    See = auto_spectrum(Pe)
    if has_ecg:
        sF = {**sg, 'Fe': seg['Fy'][1 + n_r:]}             # the ECG channel's envelopes
        PeE = freq_first(sF['Fe'])
        SeeE = auto_spectrum(PeE)
        NeC, NeP = np.empty((n_keep, nmb, nc)), np.empty((n_keep, nmb, nc))
    block = int(np.clip(3e6 / (n_e * f.size * (1 + n_r)), 1, 25))      # shifts at once
    for k in range(0, nn, block):
        o_k = off[k:k + block]
        Py = segment_transform(Yc[:, (idx - o_k[:, None, None]) % L], B)     # series x shifts x seg. x freq.
        Py = np.ascontiguousarray(Py.transpose(1, 3, 0, 2))
        coh, pcoh = coherences(Pe, See, Py)[:2]
        Ncoh[k:k + block], Npc[k:k + block] = band_means(coh, f, mod_bands), band_means(pcoh, f, mod_bands)
        mc += coh.sum(axis=0) / nn
        mp += pcoh.sum(axis=0) / nn
        if k < n_keep:
            m = min(n_keep - k, o_k.size)
            coh, pcoh = coherences(PeE, SeeE, Py[:m])[:2]
            NeC[k:k + m], NeP[k:k + m] = band_means(coh, f, mod_bands), band_means(pcoh, f, mod_bands)
    Ncoh, Npc = Ncoh.transpose(2, 1, 0), Npc.transpose(2, 1, 0)              # rows x mod. bands x shifts
    dst = np.abs(off[:, None] - off)
    far = (np.minimum(dst, L - dst) >= Ls).astype(float)   # shifts at least one segment apart

    # Per channel x carrier
    def rs(A):
        return A.reshape((nc, n_chan) + A.shape[1:]).swapaxes(0, 1)
    in_mod = band_index(f, mod_bands)
    lag = np.column_stack([_phase_lag(st['Cp'][:, i], f[i]) for i in in_mod])
    out = {'warnings': warn, 'breath_rate': breath_rate, 'carriers': car, 'f': f, 'mod_bands': mod_bands,
           'mod_names': mod_names, 'seglen': seglen, 'fs_g': fs_g, 'K': K, 'cond_names': names,
           'bands': bands, 'band_names': band_names,
           'coh': rs(st['coh']).astype(np.float32), 'pcoh': rs(st['pcoh']).astype(np.float32),
           'coh_null': rs(mc.T).astype(np.float32), 'pcoh_null': rs(mp.T).astype(np.float32),
           'chan': {'coh': rs(st['cohb']), 'pcoh': rs(st['pcohb']), 'coh_null': rs(_nanmean(Ncoh, 2)),
                    'pcoh_null': rs(_nanmean(Npc, 2)), 'p_coh': rs(_pval(Ncoh, st['cohb'])),
                    'p_pcoh': rs(_pval(Npc, st['pcohb'])), 'lag': rs(lag), 'psi': rs(st['psi'])}}

    # ECG reference: the ECG channel's own envelopes against the heart period
    if has_ecg:
        sE = comod_stats(sF, mod_bands)
        NeC, NeP = NeC.transpose(2, 1, 0), NeP.transpose(2, 1, 0)
        out['ecg_ref'] = {'coh': sE['cohb'], 'pcoh': sE['pcohb'], 'coh_null': _nanmean(NeC, 2),
                          'pcoh_null': _nanmean(NeP, 2), 'p_pcoh': _pval(NeP, sE['pcohb']),
                          'lag': np.column_stack([_phase_lag(sE['Cp'][:, i], f[i]) for i in in_mod])}

    # Jackknife of the lags: the coherency without 2 neighboring (overlapping)
    # segments at a time; (K - 1, rows, frequencies), single precision as in MATLAB
    Jc, Jt = (np.empty((K - 1, n_e, f.size), np.complex64) for _ in range(2))
    JcE = np.empty((K - 1, nc, f.size), np.complex64) if has_ecg else None
    Py = freq_first(sg['Fy'])
    for k in range(K - 1):
        use = np.ones(K, bool)
        use[k:k + 2] = False
        Pk = Pe[:, :, use]
        cp, ct = coherences(Pk, auto_spectrum(Pk), Py[None, :, :, use])[2:]
        Jc[k], Jt[k] = cp[0].T, ct[0].T
        if has_ecg:
            Pk = PeE[:, :, use]
            JcE[k] = coherences(Pk, auto_spectrum(Pk), Py[None, :, :, use])[2][0].T

    # Summaries per region x band x modulation band (channels and carriers averaged)
    rows = []

    def add(region, b, meas, m, value, p=_NAN, null_mean=_NAN, lo=_NAN, hi=_NAN):
        rows.append({'region': region, 'band': band_names[b], 'measure': meas, 'freq': mod_names[m],
                     'value': float(value), 'p': float(p), 'null_mean': float(null_mean), 'lo': float(lo),
                     'hi': float(hi), 'p_corr': _NAN})

    def add_coh(region, b, meas, m, val, N):
        val, null = float(val), _nanmean(N, 0)             # null of the mean
        mu = _nanmean(null, 0)
        add(region, b, meas, m, val - mu, _pval(null, val), mu)
        return len(rows) - 1, val, null

    in_band = [np.flatnonzero((car >= lo) & (car < hi)) for lo, hi in bands]
    family = {'PCOH': [], 'COH': []}                       # rows corrected together
    for reg in regions:
        ch = np.asarray(reg['chans'], int).ravel()
        for b, cc in enumerate(in_band):
            if not cc.size:
                continue
            R = (ch + cc[:, None] * n_chan).ravel()        # rows of E
            for m in range(nmb):
                family['COH'].append(add_coh(reg['name'], b, 'COH', m, _nanmean(st['cohb'][R, m], 0), Ncoh[R, m]))
                family['PCOH'].append(add_coh(reg['name'], b, 'PCOH', m, _nanmean(st['pcohb'][R, m], 0), Npc[R, m]))
                v, lo, hi = _lag_ci(st['Cp'], Jc, R[None], in_mod[m], f)
                add(reg['name'], b, 'LAG', m, v[0], lo=lo[0], hi=hi[0])
    for q in family.values():
        if q:
            i, v, N = zip(*q)
            for j, p in zip(i, _p_max(np.array(v), np.array(N), far)):
                rows[j]['p_corr'] = float(p)
    if has_ecg:
        for b, cc in enumerate(in_band):
            if not cc.size:
                continue
            for m in range(nmb):
                add_coh(ECG_REGION, b, 'PCOH', m, sE['pcohb'][cc, m].mean(), NeP[cc, m])
                v, lo, hi = _lag_ci(sE['Cp'], JcE, cc[None], in_mod[m], f)
                add(ECG_REGION, b, 'LAG', m, v[0], lo=lo[0], hi=hi[0])

    # The same per channel
    sz = (n_chan, nbd, nmb)
    band = {k: np.full(sz, np.nan) for k in
            ('coh', 'pcoh', 'p', 'p_corr', 'lag', 'lag_lo', 'lag_hi', 'coh_p', 'coh_p_corr', 'coh_lag',
             'coh_lag_lo', 'coh_lag_hi')}
    val = {k: np.full(sz, np.nan) for k in ('pcoh', 'coh')}
    null = {k: np.full(sz + (nn,), np.nan) for k in ('pcoh', 'coh')}
    for b, cc in enumerate(in_band):
        if not cc.size:
            continue
        R = np.arange(n_chan)[:, None] + cc * n_chan       # channels x the band's carriers
        for m in range(nmb):
            for key, pre, real, N, C, J in (('pcoh', '', st['pcohb'], Npc, st['Cp'], Jc),
                                            ('coh', 'coh_', st['cohb'], Ncoh, st['Ct'], Jt)):
                v, N = real[R, m].mean(axis=1), N[R, m].mean(axis=1)
                val[key][:, b, m], null[key][:, b, m] = v, N
                band[key][:, b, m] = v - N.mean(axis=1)
                with np.errstate(invalid='ignore'):
                    band[pre + 'p'][:, b, m] = (1 + (N >= v[:, None]).sum(axis=1)) / (1 + nn) + 0 * v
                c = np.flatnonzero(np.isfinite(val['pcoh'][:, b, m]))
                if c.size:
                    for k, x in zip(('lag', 'lag_lo', 'lag_hi'), _lag_ci(C, J, R[c], in_mod[m], f)):
                        band[pre + k][c, b, m] = x
    for key, pre in (('pcoh', ''), ('coh', 'coh_')):
        band[pre + 'p_corr'] = _p_max(val[key].ravel(), null[key].reshape(-1, nn), far).reshape(sz)
    out['band'] = band
    out['table'] = rows
    if np.all(np.isnan(band['p_corr'])) and np.any(np.isfinite(band['p'])):
        warn.append('%d segments: too few circular shifts far enough apart for the corrected p-values (p_corr '
                    "is NaN); record longer, or shorten 'coupling_comod_seglen'." % K)
    dur = L / fs_g / 60
    if dur < 6:
        warn.append('%.1f min of clean data: the uncorrected p-values are too small below about 6 min (9-11%% of '
                    'them under .05 without any coupling at 3-4 min); use p_corr.' % dur)
    return out


# ------------------------------------------------------------------ helpers
def _carriers(car, bands, fs):
    """14 log-spaced carriers from max(2, lowest band edge) to min(28, highest
    one), plus the center of each band left without any."""
    if car is not None and np.size(car):
        return np.asarray(car, float).ravel()
    lo, hi = max(2, bands[:, 0].min()), min(28, bands[:, 1].max())
    car = np.logspace(np.log10(lo), np.log10(hi), 14) if hi > lo else np.zeros(0)
    for b in bands:
        if not np.any((car >= b[0]) & (car < b[1])):
            car = np.append(car, np.sqrt(b[0] * b[1]))
    return np.sort(car[car < fs / 2])


def _heart_series(NN_t, NN, synthetic, stamp, tg):
    """Heart period (ms) at tg, each interval placed at its middle (or at its
    closing beat); intervals with a synthetic beat, or outside 0.25-2 s, left out."""
    syn = np.zeros(NN.size, bool)
    if synthetic is not None and np.size(synthetic):
        syn = np.asarray(synthetic, bool).ravel()
    with np.errstate(invalid='ignore'):
        bad = syn | np.concatenate(([False], syn[:-1])) | ~((NN >= 0.25) & (NN <= 2))
    t = NN_t - NN / 2 if str(stamp).lower() == 'middle' else NN_t
    h = interp1(t[~bad], 1000 * NN[~bad], tg, 'pchip')
    kk = interp1(NN_t, np.arange(NN_t.size), tg, 'next')   # interval holding each grid point
    inval = np.isnan(kk)
    i = np.flatnonzero(~inval)
    k = kk[i].astype(int)
    # invalid interval, or between two beats with no interval (missing beats)
    inval[i] = bad[k] | (tg[i] < NN_t[k] - NN[k] - 0.5)
    h[inval] = np.nan
    return h


def _joined(Y, runs, ne):
    """The runs joined end to end, each one level with the end of the previous one,
    and the wrap levelled by a linear ramp: a shifted segment across a join or the
    wrap has no step."""
    parts = []
    for a, e in runs:
        Z = Y[:, a:e]
        if parts:
            Z = Z + parts[-1][:, -ne:].mean(axis=1, keepdims=True) - Z[:, :ne].mean(axis=1, keepdims=True)
        parts.append(Z)
    Yc = np.hstack(parts)
    L = Yc.shape[1]
    jump = Yc[:, -ne:].mean(axis=1, keepdims=True) - Yc[:, :ne].mean(axis=1, keepdims=True)
    return Yc - jump * (np.arange(L) - (ne - 1) / 2) / (L - ne)


def _nanmean(x, axis):
    """Mean without the NaN (NaN when nothing is left)."""
    ok = ~np.isnan(x)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(ok, x, 0).sum(axis=axis) / ok.sum(axis=axis)


def _pval(N, v):
    """Share of the shifts (last axis of N) at least as large as v, NaN for NaN v."""
    v = np.asarray(v, float)
    with np.errstate(invalid='ignore'):
        return (1 + (N >= v[..., None]).sum(axis=-1)) / (1 + np.isfinite(N).sum(axis=-1)) + 0 * v


def _lag_ci(Cp, J, R, i, f):
    """Lags of the mean coherency of each set of rows (R: sets x rows of Cp) over
    the frequencies i, with their 95% confidence intervals (delete-2 moving-block
    jackknife; J: blocks x rows x frequencies)."""
    with np.errstate(invalid='ignore'):
        lag = _phase_lag(_nanmean(Cp[:, i][R], 1), f[i])
        n = J.shape[0]                                     # K - 1 blocks of 2 segments
        mean = _nanmean(J[:, R][..., i].astype(complex), 2).astype(np.complex64)
        lj = _phase_lag(mean.reshape(-1, i.size).astype(complex), f[i]).reshape(n, -1)
        se = np.sqrt((n - 1) / 2 / n * np.sum((lj - lj.mean(axis=0)) ** 2, axis=0))
    return lag, lag - 1.96 * se, lag + 1.96 * se


def _phase_lag(C, f):
    """Lag (s) of each row from the weighted phase slope of the coherency over f: >
    0 when the first series (the EEG envelope) changes first."""
    lag = np.full(C.shape[0], np.nan)
    if f.size < 2:
        return lag
    w = C.real ** 2 + C.imag ** 2
    ok = np.isfinite(w).all(axis=1) & (w.sum(axis=1) != 0)
    w = w[ok]
    ph = np.unwrap(np.angle(C[ok]), axis=1)
    sw = w.sum(axis=1, keepdims=True)
    fw = f - (w @ f)[:, None] / sw
    pw = ph - (w * ph).sum(axis=1, keepdims=True) / sw
    lag[ok] = (w * fw * pw).sum(axis=1) / (w * fw ** 2).sum(axis=1) / (2 * np.pi)
    return lag


def _bridge_gaps(X, n):
    """Linear interpolation over the gaps (samples missing in any row) of up to n
    samples inside the data. Returns (X, samples filled)."""
    miss = ~np.isfinite(X).all(axis=0)
    gap = np.zeros(miss.size, bool)
    X = X.copy()
    for a, e in runs_of(miss):
        if e - a <= n and a > 0 and e < miss.size:
            w = (np.arange(1, e - a + 1) / (e - a + 1)).astype(X.dtype)
            X[:, a:e] = X[:, a - 1:a] + (X[:, e:e + 1] - X[:, a - 1:a]) * w
            gap[a:e] = True
    return X, gap


def _count_segments(valid, Ls):
    half = int(matlab_round(Ls / 2))
    return sum(max(0, (e - a - Ls) // half + 1) for a, e in runs_of(valid))


def _breaths(resp, fs, tq):
    """Breath amplitude and rate (per min) per breath (peaks of the 0.05-0.5 Hz
    band-passed signal, prominence 0.6 IQR, >= 1.5 s apart), interpolated at tq."""
    # second-order sections, as zp2sos gives them (gain apart): the transfer
    # function is ill-conditioned at high sampling rates (4e-4 at 2000 Hz)
    sos = _sig.butter(2, np.array([0.05, 0.5]) / (fs / 2), btype='bandpass', output='sos')
    g = sos[0, 0]
    sos[0, :3] /= g
    y = filtfilt_sos(sos, g, resp - resp.mean())
    ys = np.sort(y)
    n = ys.size
    iqr = ys[int(np.ceil(0.75 * n)) - 1] - ys[int(np.ceil(0.25 * n)) - 1]
    lp = findpeaks(y, min_peak_prominence=0.6 * iqr, min_peak_distance=int(matlab_round(1.5 * fs)))
    if lp.size < 3:
        return np.full(tq.shape, np.nan), np.full(tq.shape, np.nan)
    amp = np.array([y[p] - y[p:q + 1].min() for p, q in zip(lp[:-1], lp[1:])])
    tm = (lp[:-1] + lp[1:]) / 2 / fs                       # 0-based samples
    return interp1(tm, amp, tq), interp1(tm, 60 / (np.diff(lp) / fs), tq)


def _p_max(v, N, far):
    """p of each v corrected over the rows: share of the shifts (columns of N) whose
    largest z-score over the rows reaches that of v. The real pairing is
    standardized with shifts that are all at least one segment away, so each shift
    is too (far): standardized with its own neighbors, its extremes shrink."""
    n = far.sum(axis=0)
    ok = n >= 0.2 * far.shape[0]                           # shifts with enough others far from them
    p = np.full(v.shape, np.nan)
    g = np.isfinite(v) & np.isfinite(N).all(axis=1)
    if not g.any() or ok.sum() < 20:
        return p
    N = N[g]
    mu0 = N.mean(axis=1, keepdims=True)
    Z = N - mu0                                            # centered first: no cancellation in the variance
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = Z @ far / n
        sd = np.sqrt(np.maximum(Z ** 2 @ far / n - mu ** 2, 0) * n / np.maximum(n - 1, 1))
        mx = np.fmax.reduce((Z - mu) / sd, axis=0)[ok]
        z = (v[g] - mu0[:, 0]) / N.std(axis=1, ddof=1)
    p[g] = (1 + (mx >= z[:, None]).sum(axis=1)) / (1 + mx.size)
    return p
