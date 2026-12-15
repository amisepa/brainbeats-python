"""comod - Steps of the brain-heart comodulation coherence (compute_comod).
Python port of comod_envelopes.m, comod_segments.m and comod_stats.m:

    comod_envelopes   log power envelopes of the EEG at a set of carrier
                      frequencies, on a slow grid
    comod_segments    tapered Fourier transforms of segments of slow series
    comod_stats       coherence and partial coherence with the heart period

Grid indices are 0-based. The envelopes and the segments' EEG transforms are
single precision, as in MATLAB.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from .matlab_utils import matlab_round

__all__ = ['comod_envelopes', 'comod_segments', 'comod_stats']


def runs_of(ok):
    """Runs of true values: (first, end) pairs."""
    d = np.diff(np.concatenate(([0], np.asarray(ok, int), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def comod_envelopes(X, fs, carriers, fs_g, opt=None):
    """Log10 power envelopes: complex Gaussian filters (analytic signal, one FFT
    per run of valid data and channel), |analytic|^2 averaged in bins of 1/fs_g s.

    X: (channels, samples), NaN where data are missing; fs / fs_g must be an
    integer. opt: fwhm_ratio (filter FWHM / carrier; 0.3), fwhm_min (Hz; 1), edge
    (s lost at each run edge; 2), min_run (s; 30).
    Returns E (channels, carriers, bins; float32, NaN outside runs) and tg (bin
    centers, s)."""
    o = dict(fwhm_ratio=0.3, fwhm_min=1, edge=2, min_run=30)
    o.update(opt or {})
    X = np.atleast_2d(np.asarray(X, float))
    carriers = np.atleast_1d(np.asarray(carriers, float))
    step = fs / fs_g
    if abs(step - matlab_round(step)) > 1e-9:
        raise ValueError('comod_envelopes: fs / fs_g must be an integer.')
    step = int(matlab_round(step))
    n_chan, n_pts = X.shape
    nb = n_pts // step
    tg = (np.arange(nb) + 0.5) * step / fs - 0.5 / fs
    E = np.full((n_chan, carriers.size, nb), np.nan, np.float32)
    sig = np.maximum(o['fwhm_ratio'] * carriers, o['fwhm_min']) / (2 * np.sqrt(2 * np.log(2)))    # SD (Hz)
    ne = int(matlab_round(o['edge'] * fs_g))
    for a, e in runs_of(np.isfinite(X).all(axis=0)):
        b0, b1 = -(-a // step), e // step                  # whole bins inside the run
        if (b1 - b0) / fs_g < o['min_run']:
            continue
        n = (b1 - b0) * step
        nfft = n + n % 2
        f = np.arange(nfft // 2) * fs / nfft               # the filters are zero from Nyquist up
        H = 2 * np.exp(-(f - carriers[:, None]) ** 2 / (2 * sig[:, None] ** 2)) * (f > 0)
        Z = np.zeros((carriers.size, nfft), complex)
        for c in range(n_chan):
            Z[:, :nfft // 2] = sfft.rfft(X[c, b0 * step:b1 * step], nfft)[:nfft // 2] * H
            A = sfft.ifft(Z, axis=1)[:, :n]
            with np.errstate(divide='ignore'):
                lp = np.log10((A.real ** 2 + A.imag ** 2).reshape(carriers.size, -1, step).mean(axis=2))
            if ne:
                lp[:, :ne] = np.nan
                lp[:, -ne:] = np.nan
            E[c, :, b0:b1] = lp
    return E, tg


def segment_operator(L, Ls, n_f):
    """The steps of comod_segments for a stretch of L samples as one matrix (L x
    n_f, complex): linear trend removed, unit-energy periodic Hann taper, Fourier
    transform zero-padded to Ls, frequencies 1 .. n_f (the series' mean is taken
    out before, for precision)."""
    t = np.arange(L) - (L - 1) / 2
    w = 0.5 * (1 - np.cos(2 * np.pi * np.arange(L) / L))
    w = w / np.sqrt(np.sum(w ** 2))
    k = np.arange(L)[:, None] * np.arange(1, n_f + 1)
    B = w[:, None] * np.exp(-2j * np.pi * (k % Ls) / Ls)
    return B - B.mean(axis=0) - np.outer(t, t @ B) / (t @ t)


def segment_transform(Z, B):
    """Segments Z (..., L) through the operator B."""
    Z = Z - Z.mean(axis=-1, keepdims=True)
    return Z @ B.real + 1j * (Z @ B.imag)


def comod_segments(E, Y, fs_g, seglen, fmax, windows=None):
    """Tapered Fourier transforms of segments of slow series.

    E: (nE, T), e.g. reshaped comod_envelopes; Y: (nY, T), heart period (row 0),
    then the conditioning series; seglen (s); fmax: highest frequency kept (Hz).
    Segments of seglen with 50% overlap inside every run of complete samples, or
    windows (n, 2), [first, last] grid indices: one transform per window, from its
    longest complete stretch (>= seglen / 2), zero-padded (NaN without one). Each
    segment: linear trend removed, Hann taper.
    Returns a dict: Fe (nE, frequencies, segments; complex64), Fy (nY, ...), f
    (Hz), start (grid index of each segment; NaN without one), n (samples used)."""
    E = np.atleast_2d(E)
    Y = np.atleast_2d(np.asarray(Y, float))
    Ls = int(matlab_round(seglen * fs_g))
    f = np.arange(1, Ls // 2 + 1) * fs_g / Ls
    f = f[f <= fmax]
    ok = np.isfinite(Y).all(axis=0)
    if E.shape[0]:
        ok = ok & np.isfinite(E).all(axis=0)
    if windows is None:
        half = int(matlab_round(Ls / 2))
        stretch = [(s, s + Ls) for a, e in runs_of(ok) for s in range(a, e - Ls + 1, half)]
    else:
        stretch = []
        for a, b in np.asarray(windows, int):
            a, b = max(a, 0), min(b + 1, ok.size)
            r = runs_of(ok[a:b])
            i = int(np.argmax([e - s for s, e in r])) if r else 0
            good = r and r[i][1] - r[i][0] >= Ls / 2
            stretch.append((a + r[i][0], a + r[i][1]) if good else None)
    K = len(stretch)
    Fe = np.full((E.shape[0], f.size, K), np.nan, np.complex64)
    Fy = np.full((Y.shape[0], f.size, K), np.nan, complex)
    ops = {}
    for k, s in enumerate(stretch):
        if s is None:
            continue
        L = s[1] - s[0]
        if L not in ops:
            ops[L] = segment_operator(L, Ls, f.size)
        if E.shape[0]:
            Fe[:, :, k] = segment_transform(np.asarray(E[:, s[0]:s[1]], float), ops[L])
        Fy[:, :, k] = segment_transform(Y[:, s[0]:s[1]], ops[L])
    return {'Fe': Fe, 'Fy': Fy, 'f': f,
            'start': np.array([np.nan if s is None else s[0] for s in stretch],
                              float if None in stretch else int),
            'n': np.array([0 if s is None else s[1] - s[0] for s in stretch], int)}


def comod_stats(seg, bands, pairing=None, use=None):
    """Coherence of each EEG envelope with the heart period, total and partial.

    seg: from comod_segments (Fy row 0: heart period, others: conditioning
    series); bands: modulation bands (Hz); pairing: Fy segment paired with each Fe
    segment (a shuffle); use: segments used (default: those with finite data).
    Returns a dict: coh, pcoh (nE, frequencies; pcoh given the conditioning series:
    S_ab - S_ar S_rr^-1 S_rb, Bendat & Piersol), cohb, pcohb (nE, bands: means over
    each band's frequencies), psi (phase-slope index of the partial coherency, > 0
    when the envelope leads; Nolte et al., 2008), Cp, Ct (partial and total
    coherency, complex), K, f."""
    Fe, Fy = seg['Fe'], seg['Fy']
    pairing = np.arange(Fe.shape[2]) if pairing is None else np.asarray(pairing, int)
    if use is None:
        use = np.isfinite(Fe).all(axis=(0, 1)) & np.isfinite(Fy[:, :, pairing]).all(axis=(0, 1))
    use = np.asarray(use, bool)
    Pe = freq_first(Fe[:, :, use])
    Py = freq_first(Fy[:, :, pairing[use]])
    coh, pcoh, Cp, Ct = (v[0] for v in coherences(Pe, auto_spectrum(Pe), Py[None]))
    cohb, pcohb = band_means(coh, seg['f'], bands).T, band_means(pcoh, seg['f'], bands).T
    psi = np.full(cohb.shape, np.nan)
    for b, i in enumerate(band_index(seg['f'], bands)):
        psi[:, b] = np.sum(Cp[i[:-1]].conj() * Cp[i[1:]], axis=0).imag
    return {'K': int(use.sum()), 'coh': coh.T, 'pcoh': pcoh.T, 'Cp': Cp.T, 'Ct': Ct.T, 'f': seg['f'],
            'cohb': cohb, 'pcohb': pcohb, 'psi': psi}


def band_index(f, bands):
    """Frequencies of each band, [low, high)."""
    return [np.flatnonzero((f >= lo) & (f < hi)) for lo, hi in np.atleast_2d(bands)]


def band_means(C, f, bands):
    """Mean over each band's frequencies: (..., frequencies, nE) -> (..., bands, nE).
    After the coherence of each frequency: spectra summed over the band first
    cancel when the link has a delay."""
    out = np.full(C.shape[:-2] + (len(np.atleast_2d(bands)), C.shape[-1]), np.nan)
    for b, i in enumerate(band_index(f, bands)):
        if i.size:
            out[..., b, :] = C[..., i, :].mean(axis=-2)
    return out


def freq_first(F):
    """(series, frequencies, segments) -> (frequencies, series, segments), double."""
    return np.ascontiguousarray(F.transpose(1, 0, 2)).astype(complex, copy=False)


def auto_spectrum(Pe):
    return (Pe.real ** 2 + Pe.imag ** 2).mean(axis=2)


def coherences(Pe, See, Py):
    """coh, pcoh, Cp, Ct, each (S, nF, nE), of the envelopes Pe (nF, nE, K) with
    auto-spectra See (nF, nE) against S versions of the heart and conditioning
    series, Py (S, nF, 1 + nr, K): one product per frequency for all of them."""
    S, nF, ny, K = Py.shape
    Pyc = Py.conj()
    Sey = Pe @ Pyc.transpose(1, 0, 2, 3).reshape(nF, S * ny, K).transpose(0, 2, 1) / K
    Sey = Sey.reshape(nF, -1, S, ny).transpose(2, 0, 1, 3)                 # S x nF x nE x ny
    Syy = Py @ Pyc.transpose(0, 1, 3, 2) / K
    Seh, Shh = Sey[..., 0], Syy[:, :, 0, 0].real[..., None]
    with np.errstate(divide='ignore', invalid='ignore'):
        den = See * Shh
        coh = (Seh.real ** 2 + Seh.imag ** 2) / den
        Ct = Seh / np.sqrt(den)
        if ny == 1:
            return coh, coh, Ct, Ct
        Ser, Srh, M = Sey[..., 1:], Syy[:, :, 1:, 0], Syy[:, :, 1:, 1:]
        M = (M + M.conj().swapaxes(-1, -2)) / 2
        a = np.linalg.solve(M, Srh[..., None])
        Sehr = Seh - (Ser @ a)[..., 0]
        ErM = np.linalg.solve(M.swapaxes(-1, -2), Ser.swapaxes(-1, -2)).swapaxes(-1, -2)      # Ser / M
        Seer = See - (ErM * Ser.conj()).sum(axis=-1).real
        Shhr = Shh - (Srh.conj() * a[..., 0]).sum(axis=-1).real[..., None]
        bad = (Seer <= 0) | (Shhr <= 0)                    # too few segments for the conditioning set
        den = np.where(bad, np.nan, Seer * Shhr)
        return coh, (Sehr.real ** 2 + Sehr.imag ** 2) / den, Sehr / np.sqrt(den), Ct
