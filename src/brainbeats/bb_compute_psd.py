"""bb_compute_psd - Power spectral density (or power spectrum) of each
channel with Welch's method.

Python port of BrainBeats functions/bb_compute_psd.m (main): MATLAB pwelch
with the taper given by name (symmetric), overlap in % of the window, nfft
the next power of 2 of the window length, no detrending of the segments,
'psd' (uV^2/Hz) or 'power' (PSD times the window's equivalent noise
bandwidth, uV^2). Returns (pwr, pwr_db, f) within fRange; a 1-D input gives
1-D pwr and pwr_db.

Copyright (C) Cedric Cannard, 2021 (MATLAB); Python port 2026.
"""
from __future__ import annotations

import numpy as np

from .mlmath import nextpow2
from .mlspec import pwelch, window

__all__ = ['bb_compute_psd']


def bb_compute_psd(eegData, winSize=None, taperM='hamming', overlap=50, nfft=None,
                   Fs=None, fRange=None, type='psd'):
    """eegData: channels x samples (or one vector); winSize: window length in
    samples (default Fs*2); overlap: % of the window; nfft: default
    2^nextpow2(winSize); fRange: [low high] Hz (default [1/(Fs/2) Fs/2])."""
    if Fs is None:
        raise ValueError('bb_compute_psd: the sampling rate Fs is required.')
    if winSize is None:
        winSize = Fs * 2
    if taperM is None:
        taperM = 'hamming'
    if overlap is None:
        overlap = 50
    noverlap = winSize / (100 / overlap)                 # samples
    if fRange is None:
        fRange = [1 / (Fs / 2), Fs / 2]
    if nfft is None:
        nfft = 2 ** nextpow2((winSize / Fs) * Fs)
    win = window(taperM, int(winSize))
    if noverlap != int(noverlap):
        raise ValueError('bb_compute_psd: the overlap must be a whole number of samples.')
    pwr, f = pwelch(eegData, win, int(noverlap), int(nfft), Fs)
    if str(type).lower() == 'power':
        # pwelch 'power': PSD times the equivalent noise bandwidth (Fs*sum(w^2)/sum(w)^2)
        pwr = pwr * (Fs * float(win @ win) / float(win.sum()) ** 2)
    keep = (f >= fRange[0]) & (f <= fRange[1])
    f = f[keep]
    pwr = pwr[..., keep]
    with np.errstate(divide='ignore'):
        pwr_db = 10 * np.log10(pwr)
    return pwr, pwr_db, f
