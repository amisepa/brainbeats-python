"""MATLAB-semantics spectral helpers used by the EEG features and HEP
(get_eeg_features, bb_compute_psd, resting_iaf, run_hep).

Each one reproduces the MATLAB function it is named after, including the
details that change results:

- pwelch(x, win, noverlap, nfft, fs): Welch PSD as the Signal Processing
  Toolbox computes it: no detrending of the segments (scipy's welch removes
  each segment's mean by default), the window as given (MATLAB's hamming,
  hann, blackman are symmetric; scipy's get_window is periodic),
  fix((n - noverlap)/(L - noverlap)) segments, one-sided PSD, frequencies
  k*fs/nfft.
- window(name, L): MATLAB hamming, hann, blackman, rectwin (symmetric).
- resample(x, p, q): MATLAB resample(x, p, q): polyphase filter of length
  2*10*max(p, q) + 1, firls ideal low-pass at 1/(2 max(p, q)) times a Kaiser
  window (beta 5), gain p, zero-padded so that the output starts at the
  filter's center (scipy's resample_poly designs another filter).
- rat(x, tol): MATLAB rat (continued fraction, stop when |n/d - x| <= tol).
- sgolay_g(k, F): the differentiation filters G of MATLAB [~, G] = sgolay(k, F).
- conv_same(x, h): MATLAB conv(x, h, 'same').
- polyfit1_minpow(x, y, mpow): restingIAF's minPow, polyfit(x, y, 1) with S
  and polyval(p, x, S)'s delta (prediction bound: normr/sqrt(df) *
  sqrt(1 + leverage)).
- dsearchn1(f, v): MATLAB dsearchn on a 1-D grid (nearest point, first on ties).
- linspace(a, b, n): MATLAB linspace (EEG.times of eeg_checkset).

Copyright (C) Cedric Cannard, 2026.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import upfirdn
from scipy.special import i0

from .mlmath import cospi, hamming, nextpow2, round_int

__all__ = ['pwelch', 'window', 'resample', 'rat', 'kaiser', 'sinc', 'firls_lowpass',
           'sgolay_g', 'conv_same', 'polyfit1_minpow', 'dsearchn1', 'linspace']


# ------------------------------------------------------------------ windows
def window(name, L):
    """MATLAB hamming(L), hann(L), blackman(L) (symmetric) or rectwin(L)."""
    name = str(name).lower()
    L = int(L)
    if name == 'hamming':
        return hamming(L)
    if name == 'rectwin':
        return np.ones(L)
    if name in ('hann', 'hanning', 'blackman'):
        if L == 1:
            return np.ones(1)
        if name == 'hanning':                   # MATLAB hanning: no zero ends
            n = np.arange(1, L + 1, dtype=float)
            return 0.5 * (1 - np.cos(2 * np.pi * n / (L + 1)))
        # gencoswin('symmetric'): first half computed, mirrored
        half = (L + 1) // 2 if L % 2 else L // 2
        x = np.arange(half, dtype=float) / (L - 1)
        if name == 'hann':
            w = 0.5 - 0.5 * np.cos(2 * np.pi * x)
        else:
            w = 0.42 - 0.5 * np.cos(2 * np.pi * x) + 0.08 * np.cos(4 * np.pi * x)
        return np.concatenate([w, w[::-1][L % 2:]]) if L % 2 else np.concatenate([w, w[::-1]])
    raise ValueError(f'window: unknown window {name!r}')


def kaiser(L, beta):
    """MATLAB kaiser(L, beta)."""
    L = int(L)
    if L == 1:
        return np.ones(1)
    bes = abs(i0(beta))
    odd = L % 2
    xind = (L - 1) ** 2
    n = (L + 1) // 2
    xi = np.arange(n, dtype=float) + 0.5 * (1 - odd)
    xi = 4 * xi ** 2
    w = i0(beta * np.sqrt(1 - xi / xind)) / bes
    left = w[:0:-1] if odd else w[::-1]          # w(n:-1:odd+1)
    return np.abs(np.concatenate([left, w]))


def sinc(x):
    """MATLAB sinc: sin(pi x)/(pi x), 1 at 0."""
    x = np.asarray(x, float)
    z = x == 0
    xx = np.where(z, 1.0, x)
    y = np.sin(np.pi * xx) / (np.pi * xx)
    return np.where(z, 1.0, y)


# ------------------------------------------------------------------- pwelch
def pwelch(x, win, noverlap, nfft, fs):
    """MATLAB [Pxx, f] = pwelch(x, win, noverlap, nfft, fs) of each row of x
    (a 1-D x gives 1-D Pxx): one-sided PSD (units^2/Hz). win: window vector;
    noverlap: samples (None: 50%, floor); nfft: None for max(256,
    2^nextpow2(L))."""
    x = np.asarray(x, float)
    one = x.ndim == 1
    X = np.atleast_2d(x)
    win = np.asarray(win, float).ravel()
    L = win.size
    if noverlap is None:
        noverlap = int(np.fix(0.5 * L))
    noverlap = int(noverlap)
    if nfft is None:
        nfft = max(256, 2 ** nextpow2(L))
    nfft = int(nfft)
    M = X.shape[1]
    step = L - noverlap
    k = int(np.fix((M - noverlap) / step))
    if k < 1:
        raise ValueError('pwelch: the window is longer than the signal.')
    starts = np.arange(k) * step
    seg = X[:, starts[:, None] + np.arange(L)[None, :]]          # rows x k x L
    F = np.fft.fft(seg * win, nfft, axis=-1)
    U = float(win @ win)
    P = (F.real * F.real + F.imag * F.imag) / U
    S = P.sum(axis=1) / k                                         # rows x nfft
    if nfft % 2:
        sel = (nfft + 1) // 2
        S = S[:, :sel].copy()
        S[:, 1:] = 2 * S[:, 1:]
    else:
        sel = nfft // 2 + 1
        S = S[:, :sel].copy()
        S[:, 1:-1] = 2 * S[:, 1:-1]
    Pxx = S / fs
    freq_res = fs / nfft
    f = freq_res * np.arange(nfft, dtype=float)
    if nfft % 2:
        f[sel - 1] = fs / 2 - freq_res / 2
    else:
        f[sel - 1] = fs / 2
    f = f[:sel]
    return (Pxx[0] if one else Pxx), f


# ------------------------------------------------------------------ resample
def rat(x, tol=None):
    """MATLAB [n, d] = rat(x, tol) of a finite scalar."""
    X = float(x)
    if tol is None:
        tol = 1e-6 * abs(X)
    xx = X
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    while True:
        d = round_int(xx)
        xx = xx - d
        C = np.column_stack([C @ np.array([d, 1.0]), C[:, 0]])
        if xx == 0 or abs(C[0, 0] / C[1, 0] - X) <= max(tol, np.spacing(abs(X))):
            break
        xx = 1.0 / xx
    return C[0, 0] / np.sign(C[1, 0]), abs(C[1, 0])


def firls_lowpass(order, fc):
    """firls(order, [0 2*fc 2*fc 1], [1 1 0 0]) for an even order (type I,
    full band, unit weights: firls' closed form, no matrix solve)."""
    N = int(order) + 1
    L = (N - 1) // 2
    k = np.arange(L + 1, dtype=float)
    b = fc * 1.0 * sinc(2 * k * fc)
    b[0] = fc
    a = 4 * b
    a[0] = a[0] / 2
    return np.concatenate([a[L:0:-1] / 2, a[:1], a[1:] / 2])


def resample(x, p, q):
    """MATLAB resample(x, p, q) of each row of x (1-D: a vector)."""
    p, q = rat(p / q, 1e-12)
    p, q = int(p), int(q)
    x = np.asarray(x, float)
    one = x.ndim == 1
    X = np.atleast_2d(x)
    if p == 1 and q == 1:
        return x.copy()
    pqmax = max(p, q)
    n, beta = 10, 5
    fc = 1 / 2 / pqmax
    Lf = 2 * n * pqmax + 1
    h = firls_lowpass(Lf - 1, fc) * kaiser(Lf, beta)
    h = p * h / h.sum()
    Lhalf = (Lf - 1) / 2
    nz0 = int(math.floor(q - math.fmod(Lhalf, q)))
    Lhalf = Lhalf + nz0
    delay = int(math.floor(math.ceil(Lhalf) / q))
    Lx = X.shape[1]
    lenH = Lf + nz0
    nz1 = 0
    while math.ceil(((Lx - 1) * p + lenH + nz1) / q) - delay < math.ceil(Lx * p / q):
        nz1 += 1
    hp = np.concatenate([np.zeros(nz0), h, np.zeros(nz1)])
    ly = int(math.ceil(Lx * p / q))
    Y = np.stack([upfirdn(hp, row, p, q)[delay:delay + ly] for row in X])
    return Y[0] if one else Y


# ------------------------------------------------------------ Savitzky-Golay
def sgolay_g(k, F):
    """G of MATLAB [~, G] = sgolay(k, F): F x (k+1) differentiation filters,
    G = S / R / R' with [~, R] = qr(S, 0), S the Vandermonde matrix of
    -(F-1)/2:(F-1)/2."""
    F = int(F)
    s = np.arange(-(F - 1) / 2, (F - 1) / 2 + 1)
    S = s[:, None] ** np.arange(k + 1)[None, :]
    R = np.linalg.qr(S, mode='r')
    G = np.linalg.solve(R, np.linalg.solve(R.T, S.T)).T      # S / R / R'
    return G


def conv_same(x, h):
    """MATLAB conv(x, h, 'same') of vectors."""
    x = np.asarray(x, float).ravel()
    h = np.asarray(h, float).ravel()
    full = np.convolve(x, h)
    start = int(math.ceil((h.size - 1) / 2))
    return full[start:start + x.size]


def polyfit1_minpow(x, y, mpow):
    """restingIAF: [p, S] = polyfit(x, y, 1); [yval, del] = polyval(p, x, S);
    returns yval + mpow * del."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    A = np.column_stack([x, np.ones_like(x)])
    Q, R = np.linalg.qr(A)
    p = np.linalg.solve(R, Q.T @ y)
    r = y - A @ p
    normr = float(np.linalg.norm(r))
    df = max(0, y.size - 2)
    yval = A @ p
    E = np.linalg.solve(R.T, A.T).T                         # A / R
    e = np.sqrt(1 + np.sum(E * E, axis=1))
    delta = normr / math.sqrt(df) * e if df > 0 else np.full(x.shape, np.inf)
    return yval + mpow * delta


def dsearchn1(f, v):
    """MATLAB dsearchn(f, v) on a column of points: 0-based index of the
    nearest point (the first one on ties)."""
    f = np.asarray(f, float).ravel()
    return int(np.argmin((f - float(v)) ** 2))


# ----------------------------------------------------------------- linspace
def linspace(d1, d2, n):
    """MATLAB linspace(d1, d2, n) (finite d1, d2)."""
    n = int(np.floor(n))
    if n < 1:
        return np.empty(0)
    if n == 1:
        return np.array([float(d2)])
    n1 = n - 1
    d1, d2 = float(d1), float(d2)
    if d1 == -d2 and n > 2:
        y = np.arange(-n1, n1 + 1, 2, dtype=float) * (d2 / n1)
        y[0], y[-1] = d1, d2
        if n1 % 2 == 0:
            y[n1 // 2] = 0.0
        return y
    c = (d2 - d1) * (n1 - 1)
    if math.isinf(c):
        if math.isinf(d2 - d1):
            y = d1 + (d2 / n1) * np.arange(n1 + 1) - (d1 / n1) * np.arange(n1 + 1)
        else:
            y = d1 + np.arange(n1 + 1) * ((d2 - d1) / n1)
    else:
        y = d1 + np.arange(n1 + 1) * (d2 - d1) / n1
    y[0] = d1
    y[-1] = d2
    return y
