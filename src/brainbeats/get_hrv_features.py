"""get_hrv_features - Heart-rate variability features from an NN series.

Python port of BrainBeats functions/get_hrv_features.m (v1.7), line by line.

Time domain: SDNN, RMSSD (ms), pNN50 (% of successive differences > 50 ms,
differences rounded to 1 us first).

Frequency domain: ULF 0-0.003, VLF 0.003-0.04, LF 0.04-0.15 and HF
0.15-0.40 Hz band powers (integral of the PSD over the band), averaged over
sliding windows: LF and HF from the same 120-s windows (one spectrum per
window), VLF from windows of 5 cycles of its lowest frequency (1667 s), ULF
from 24 h. The windows are spread evenly from the first to the last beat, as
many as needed for an overlap of at least 'hrv_overlap' (default 0.25). A
band is skipped, with a warning, if the recording is shorter than its window,
except HF, which is taken from the whole recording when it lasts 60-120 s.
Spectra: 'LombScargle' (default, PSD in s^2/Hz; band powers in ms^2),
'LombScargle_norm' (normalized periodogram, unitless), 'welch' or 'fft' (on
NN resampled at 7 Hz by cubic spline, mean removed; ms^2). The Lomb-Scargle
frequency grid has at least 4 points per resolution step (1/window length)
and at most 1/512 Hz between points. Bands sharing a spectrum are half-open
(the highest one includes its upper limit). With 'hrv_norm', band powers are
divided by their total (LF + HF on most recordings; NaN without LF).

Nonlinear domain: Poincare SD1, SD2 (ms), SD1/SD2; fuzzy entropy and
fractal dimension as the ASCENT plugin computes them (bb_fuzzy_fractal);
PRSA acceleration and deceleration capacities (ms; anchors: NN changes of
less than 'prsa_thresh' %, default 20).

MATLAB's plomb, pwelch, colon and round(x, n) are reproduced in mlmath.py.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import math
import numbers
import warnings

import numpy as np

from .bb_fuzzy_fractal import bb_fuzzy_fractal
from .get_hrv_coherence import get_hrv_coherence
from .mlmath import (colon, mean, plomb, pwelch_1seg, round_dec, round_int,
                     round_sig, std)
from .resample_NN import resample_NN

__all__ = ['get_hrv_features']

_SPECS = ('LombScargle_norm', 'LombScargle', 'welch', 'fft')


def _given(params, key):
    """MATLAB isfield(params, key) && ~isempty(params.(key))."""
    if key not in params or params[key] is None:
        return False
    v = params[key]
    if isinstance(v, str):
        return v != ''
    try:
        return np.size(v) > 0
    except Exception:
        return True


def _nanmean(x) -> float:
    """MATLAB mean(x, 'omitnan') of a vector."""
    x = np.asarray(x, float).ravel()
    x = x[~np.isnan(x)]
    return float(np.sum(x) / x.size) if x.size else np.nan


def get_hrv_features(NN, NN_times, params, synthetic=None):
    """HRV features of an NN interval series.

    NN: NN intervals (s), e.g. from clean_rr; NN_times: time of each NN
    interval (s); synthetic: optional booleans, true for the intervals
    clean_rr inserted in gaps (its idx_interp), whose windows the coherence
    score leaves out. params: dict with hrv_time, hrv_frequency, hrv_nonlinear
    (true/false for each domain; a missing key is false) and optionally
    hrv_spec ('LombScargle' (default), 'LombScargle_norm', 'welch', 'fft'),
    hrv_norm (False), hrv_overlap (0.25, fraction in [0, 1)), prsa_thresh
    (20, %).

    Returns (HRV, params): HRV dict with the domains computed, as the MATLAB
    struct (HRV['time']['SDNN'], HRV['frequency']['lf'],
    HRV['nonlinear']['Poincare']['SD1'], ...); params a copy of the input
    with the settings used added (hrv_spec, hrv_norm, hrv_overlap,
    hrv_band_freqs, hrv_band_names, entropy_m/r/tau/n, ascent_version,
    prsa_thresh).
    """
    params = dict(params)
    NN = np.asarray(NN, dtype=float).ravel()
    NN_times = np.asarray(NN_times, dtype=float).ravel()
    HRV = {}

    # ---------------------------------------------------------- time domain
    if params.get('hrv_time'):
        print('Extracting HRV features in the time domain...')

        # SDNN (standard deviation of the NN intervals), in ms
        SDNN = round_dec(std(NN * 1000), 1)

        # RMSSD (root mean square of successive NN differences), in ms
        RMSSD = round_dec(math.sqrt(mean(np.diff(NN * 1000) ** 2)), 1) \
            if NN.size > 1 else np.nan

        # pNN50 (percentage of successive differences > 50 ms; Task Force,
        # 1996). Differences rounded to 1 us first: one of exactly 50 ms
        # (common at 500 or 1000 Hz) was counted or not by floating-point
        # chance
        alpha = 50
        dNN = round_int(np.abs(np.diff(NN)) * 1e6) / 1e3      # in ms
        pNN50 = round_dec(100 * int(np.sum(dNN > alpha)) / dNN.size, 1) \
            if dNN.size else np.nan
        HRV['time'] = {'SDNN': SDNN, 'RMSSD': RMSSD, 'pNN50': pNN50}

    # ----------------------------------------------------- frequency domain
    if params.get('hrv_frequency'):
        print('Extracting HRV features in the frequency domain...')

        # Parameters (the settings used are copied into params for export)
        hrv_spec = params['hrv_spec'] if _given(params, 'hrv_spec') else 'LombScargle'
        if hrv_spec not in _SPECS:
            raise ValueError(f"get_hrv_features: unknown hrv_spec '{hrv_spec}'. Use "
                             "'LombScargle_norm', 'LombScargle', 'welch' or 'fft'.")
        norm = bool(params['hrv_norm']) if _given(params, 'hrv_norm') else False
        overlap = params['hrv_overlap'] if _given(params, 'hrv_overlap') else 0.25
        if (np.ndim(overlap) != 0 or isinstance(overlap, (bool, np.bool_))
                or not isinstance(overlap, (numbers.Real, np.number))
                or overlap < 0 or overlap >= 1):
            raise ValueError('get_hrv_features: hrv_overlap must be a fraction from 0 to '
                             f'less than 1 (e.g. 0.25 for 25%), not {overlap!r}.')
        overlap = float(overlap)
        params['hrv_spec'] = hrv_spec
        params['hrv_norm'] = norm
        params['hrv_overlap'] = overlap

        # Band power units: the normalized Lomb-Scargle periodogram is
        # unitless; the other PSDs are in s^2/Hz (NN in s), x1e6 -> ms^2
        pwrScale = 1.0 if hrv_spec == 'LombScargle_norm' else 1e6
        freq = {}
        PWR, PWR_freqs = [], []

        # HRV frequency bands (ULF; VLF; LF; HF)
        bands = np.array([[0, .003], [0.003, .04], [.04, .15], [0.15, 0.40]])
        bandNames = ['ULF', 'VLF', 'LF', 'HF']
        bandFields = [b.lower() for b in bandNames]
        params['hrv_band_freqs'] = bands.copy()
        params['hrv_band_names'] = list(bandNames)

        # Window length (s) of each band: 24 h for ULF, 5 cycles of the
        # lowest VLF frequency, and the same 120-s windows for LF and HF (one
        # spectrum per window gives both). minLength: shortest recording for
        # each band (HF: 60 s, then from the whole recording)
        lfhfWin = 120
        winLength = np.array([86400, math.ceil(5 / 0.003), lfhfWin, lfhfWin], float)
        minLength = np.array([86400, math.ceil(5 / 0.003), lfhfWin, 60], float)

        # Recording span covered by the NN intervals: from the R-peak that
        # starts the first interval to the last R-peak
        if NN.size == 0:
            raise ValueError('get_hrv_features: empty NN series.')
        t0 = NN_times[0] - NN[0]
        span = NN_times[-1] - t0
        canDo = span >= minLength
        shortHF = canDo & (span < winLength)
        winLength[shortHF] = span
        for iBand in np.flatnonzero(~canDo):
            warnings.warn(f'File length is too short for estimating {bandNames[iBand]} '
                          'power reliably. At least '
                          f'{minLength[iBand] / 60:1.1f} minutes are required. Cannot '
                          'export this variable.', UserWarning, stacklevel=2)
        if shortHF.any():
            print(f'HF power from the whole recording ({span:1.1f} s, shorter than the '
                  f'{lfhfWin:g}-s windows).')

        # Bands with the same window length are estimated from the same windows
        winLengths = list(dict.fromkeys(winLength[canDo].tolist()))   # unique, stable
        for winLen in winLengths:
            iBands = np.flatnonzero(canDo & (winLength == winLen))
            fRange = (bands[iBands[0], 0], bands[iBands[-1], 1])
            print(f"HRV frequency band(s): {', '.join(bandNames[i] for i in iBands)} "
                  f'({round_dec(winLen, 1):g}-s windows)')

            # Sliding windows spread evenly from the first to the last beat:
            # as many as needed for an overlap of at least 'hrv_overlap'
            nWindows = math.ceil((span - winLen) / (winLen * (1 - overlap)) - 1e-9) + 1
            if nWindows > 1:
                winStart = t0 + (np.arange(nWindows) * (span - winLen)) / (nWindows - 1)
            else:
                winStart = np.array([t0])

            # PSD of each sliding window
            powers = {iBand: np.empty(nWindows) for iBand in iBands}
            for iWin in range(nWindows):
                print(f' - window {iWin + 1}')

                # NN intervals ending in the window
                win_idx = (NN_times > winStart[iWin]) & (NN_times <= winStart[iWin] + winLen)

                # warn if the NN intervals in this window cover less than 85%
                # of it (a gap left by the cleaning of RR artifacts)
                if np.sum(NN[win_idx]) < .85 * winLen:
                    warnings.warn('This window contains a gap greater than 15% of its '
                                  'length (likely from cleaning of RR artifacts by '
                                  'clean_rr).', UserWarning, stacklevel=2)

                # One spectrum per window (s^2/Hz, or unitless)
                pwr, freqs, freq_res = _nn_spectrum(NN[win_idx], NN_times[win_idx],
                                                    winLen, fRange, hrv_spec)

                # Band power: integral of the PSD over the band (ms^2, or
                # unitless). Bands sharing the spectrum are half-open, so that
                # a frequency at the border is counted once; the highest one
                # includes its upper limit
                for iBand in iBands:
                    lo, hi = bands[iBand]
                    if iBand == iBands[-1]:
                        freq_idx = (lo <= freqs) & (freqs <= hi)
                    else:
                        freq_idx = (lo <= freqs) & (freqs < hi)
                    powers[iBand][iWin] = np.sum(pwr[freq_idx] * freq_res) * pwrScale
            for iBand in iBands:
                freq[bandFields[iBand]] = powers[iBand]

            # Spectrum for export: last window, over the bands of this window
            # length, in ms^2/Hz or unitless
            keep = (fRange[0] <= freqs) & (freqs <= fRange[1])
            PWR.append(pwr[keep] * pwrScale)
            PWR_freqs.append(freqs[keep])

        # Recording shorter than the shortest HF window: no band estimated
        if not any(b in freq for b in bandFields):
            warnings.warn(f'Recording too short ({span:1.1f} s) for HRV frequency features '
                          f'(at least {minLength[-1]:g} s are needed for HF). Band powers '
                          'set to NaN.', UserWarning, stacklevel=2)
            for b in bandFields:
                freq[b] = np.nan

        # LF/HF ratio (of the power averaged across windows; the same windows
        # for both)
        if 'lf' in freq and 'hf' in freq:
            with np.errstate(invalid='ignore', divide='ignore'):
                freq['lfhf'] = round_int(np.float64(mean(freq['lf'])) / mean(freq['hf'])
                                         * 100) / 100

        # Total power (sum of the available band means: LF + HF, plus VLF and
        # ULF when the recording is long enough) and normalization of each
        # band by it. Without LF (60 to 120 s), HF cannot be normalized: NaN,
        # not ms^2 under a relative field
        if norm:
            have = [b for b in bandFields if b in freq]
            if 'lf' in have and 'hf' in have:
                ttlpwr = 0.0
                for b in have:
                    ttlpwr = ttlpwr + mean(freq[b])
                freq['ttlpwr'] = ttlpwr
                print('HRV band powers normalized by their total '
                      f"({' + '.join(b.upper() for b in have)}).")
                with np.errstate(invalid='ignore', divide='ignore'):
                    for b in have:
                        freq[b] = float(np.float64(mean(freq[b])) / ttlpwr)
                # (the LF/HF ratio is already scale-free: not normalized)
            else:
                warnings.warn('HRV band powers cannot be normalized without LF power '
                              f'(recording shorter than {lfhfWin:g} s): set to NaN.',
                              UserWarning, stacklevel=2)
                for b in have:
                    freq[b] = np.nan
                freq['ttlpwr'] = np.nan

        # Merge spectra from each window length and export
        freq['pwr_freqs'] = np.concatenate(PWR_freqs) if PWR_freqs else np.empty(0)
        freq['pwr'] = np.concatenate(PWR) if PWR else np.empty(0)
        freq['bands'] = bands.copy()

        # Average across windows (already scalars if normalized). ms^2 are
        # rounded to 2 decimals, unitless values to 4 significant digits
        if hrv_spec == 'LombScargle_norm' or norm:
            def rnd(v):
                return round_sig(v, 4)
        else:
            def rnd(v):
                return round_dec(v, 2)
        for b in bandFields:
            if b in freq:
                freq[b] = rnd(_nanmean(freq[b]))

        # Heart rhythm coherence (HeartMath coherence score and ratio; its own
        # 64-s windows and spectrum, whatever hrv_spec)
        freq['coherence'] = get_hrv_coherence(NN, NN_times, synthetic)
        HRV['frequency'] = freq

    # ----------------------------------------------------- nonlinear domain
    if params.get('hrv_nonlinear'):
        print('Extracting HRV features in the nonlinear domain (Poincare, fuzzy '
              'entropy, fractal dimension, PRSA)...')

        # Poincare plot descriptors
        SDSD = std(np.diff(NN))
        SDRR = std(NN)
        SD1 = (1 / math.sqrt(2)) * SDSD                 # width of the cloud
        sd2sq = (2 * SDRR ** 2) - (0.5 * SDSD ** 2)
        if sd2sq < 0:       # rounding (an alternating series has no length)
            sd2sq = 0.0
        SD2 = math.sqrt(sd2sq)                          # length of the cloud
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = float(np.float64(SD1) / SD2)
        nl = {'Poincare': {'SD1': round_dec(SD1 * 1000, 3),        # in ms
                           'SD2': round_dec(SD2 * 1000, 3),        # in ms
                           'SD1SD2': round_dec(ratio, 3)}}

        # Fuzzy entropy parameters
        m = 2       # embedding dimension
        r = .15     # similarity bound (x SD)
        tau = 1     # time lag
        n = 2       # fuzzy power
        params['entropy_m'] = m
        params['entropy_r'] = r
        params['entropy_tau'] = tau
        params['entropy_n'] = n

        # Fuzzy entropy and fractal dimension (box counting), as ASCENT
        fe, fd, params['ascent_version'] = bb_fuzzy_fractal(NN[None, :], m, r, n, tau)
        nl['FE'] = float(fe[0]) if fe.size else np.nan     # (MATLAB: [] for no NN)
        nl['FD'] = float(fd[0]) if fd.size else np.nan

        # Phase rectified signal averaging (PRSA). Anchors: beats whose NN
        # shortens (AC) or lengthens (DC) by less than thresh % (larger
        # changes are treated as artifacts). 20% by default: Bauer et al.
        # (2006) used 5% on 24-h recordings, but on 6 ds003838 resting
        # recordings (NN cleaned by clean_rr) 5% left out 18-61% of the
        # anchors and halved AC and DC
        print('Computing phase rectified signal averaging (PRSA)...')
        thresh = params['prsa_thresh'] if _given(params, 'prsa_thresh') else 20
        params['prsa_thresh'] = thresh
        lowAnchor = 1 - thresh / 100 - 0.0001     # lower limit for AC anchors
        highAnchor = 1 + thresh / 100             # upper limit for DC anchors
        drr_per = NN[1:] / NN[:-1]                # drr_per[k] compares NN[k+1] with NN[k]
        ac_anchor = np.flatnonzero((drr_per > lowAnchor) & (drr_per <= .9999)) + 1
        dc_anchor = np.flatnonzero((drr_per > 1) & (drr_per <= highAnchor)) + 1
        nl['PRSA_AC'] = _prsa_capacity(NN, ac_anchor)   # acceleration capacity (ms, < 0)
        nl['PRSA_DC'] = _prsa_capacity(NN, dc_anchor)   # deceleration capacity (ms)
        HRV['nonlinear'] = nl

    return HRV, params


def _nn_spectrum(NN, NN_times, winLen, fRange, hrv_spec):
    """One-sided PSD of the NN intervals of one window (s^2/Hz, or unitless
    for the normalized Lomb-Scargle), its frequencies (Hz) and their step."""
    if hrv_spec in ('LombScargle_norm', 'LombScargle'):
        # Lomb-Scargle periodogram (no resampling). Frequency vector: at
        # least 4 points per resolution step (1/window length), at most
        # 1/512 Hz apart
        df = min(1 / 512, 1 / (4 * winLen))
        fvec = colon(fRange[0], df, fRange[1])
        if hrv_spec == 'LombScargle_norm':
            pwr, freqs = plomb(NN, NN_times, fvec, 'normalized')
            print('Computing normalized Lomb-Scargle periodogram on the NN series...')
        else:
            pwr, freqs = plomb(NN, NN_times, fvec, 'psd')
            print('Computing standard Lomb-Scargle periodogram on the NN series...')
    else:
        # Resample at 7 Hz (cubic spline) and remove the mean, whose leakage
        # would otherwise inflate the band powers
        resamp_freq = 7
        NN_resamp, _ = resample_NN(NN_times, NN, resamp_freq, 'cub')
        NN_resamp = NN_resamp - np.sum(NN_resamp) / NN_resamp.size
        if hrv_spec == 'welch':
            # one Hamming-tapered segment spanning the window (the averaging
            # is across the sliding windows), one-sided PSD in s^2/Hz
            pwr, freqs = pwelch_1seg(NN_resamp, resamp_freq)
            print('Computing pwelch on the NN series...')
        else:
            # FFT (periodogram), one-sided PSD in s^2/Hz
            nSamp = NN_resamp.size
            nHalf = nSamp // 2 + 1                      # 0 Hz to Nyquist
            pwr = np.abs(np.fft.fft(NN_resamp)) ** 2 / (resamp_freq * nSamp)
            pwr = pwr[:nHalf]
            # fold negative frequencies (not 0 Hz or Nyquist)
            fold = slice(1, nHalf - 1 + nSamp % 2)
            pwr[fold] = 2 * pwr[fold]
            freqs = np.arange(nHalf) * resamp_freq / nSamp
            print('Computing FFT on the NN series...')
    if freqs.size < 2:
        raise ValueError('get_hrv_features: too few samples in the window for a spectrum.')
    return pwr, freqs, freqs[1] - freqs[0]


def _prsa_capacity(NN, anchors):
    """Acceleration/deceleration capacity (ms) from phase-rectified signal
    averaging (Bauer et al., 2006): average the NN segment around each
    anchor, X(-2..1), then (X(0) + X(1) - X(-1) - X(-2)) / 4. Anchors (0-based
    indices of NN) without two beats before and one after are dropped.

    With a single anchor, the segment of that anchor is used, as for several
    anchors (as MATLAB since 47d6583; it failed before)."""
    anchors = np.asarray(anchors, dtype=int)
    anchors = anchors[(anchors >= 2) & (anchors <= NN.size - 2)]
    if anchors.size == 0:
        return np.nan
    seg = NN[anchors[:, None] + np.arange(-2, 2)[None, :]]     # (nAnchors, 4)
    X = np.sum(seg, axis=0) / anchors.size                     # [X(-2) X(-1) X(0) X(1)]
    return round_dec(1000 * (X[2] + X[3] - X[1] - X[0]) / 4, 2)
