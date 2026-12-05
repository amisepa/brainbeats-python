"""get_eeg_features - EEG features in the time, frequency and nonlinear
domains for each channel.

Python port of BrainBeats functions/get_eeg_features.m (main):
  time      - rms, var, skewness, kurtosis (bias-corrected, as MATLAB's flag
              0), iqr (MATLAB prctile)
  frequency - Welch PSD (bb_compute_psd), mean band power in the units of
              eeg_norm (0 uV^2/Hz, 1 dB, 2 share of the channel's total
              power) over half-open bands [lower upper) (the last closed):
              delta f(1)-4, theta 4-8, alpha 8-13, beta 13-30, gamma
              30-fRange(2) Hz, or with eeg_freqbounds 'individualized' the
              alpha bounds from get_freqBounds (median over channels);
              band values not rounded
  qeeg      - absolute and relative band power, total power, ratios, peak
              alpha frequency (maximum at 7-13 Hz), median and 90% spectral
              edge frequencies (cumulative power at the bins' upper edges)
  IAF       - alpha centre of gravity per channel and mean (restingIAF,
              rounded to 3 decimals); alpha asymmetry ln(right) - ln(left)
              (compute_asymmetry, rounded to 3 decimals)
  nonlinear - fuzzy entropy and fractal dimension (bb_fuzzy_fractal, the
              ASCENT 2.2 computations) on data resampled to ~90 Hz (MATLAB
              rat(90/fs, 1e-4) and resample) when fs > 100 Hz

Returns (features, params) with the defaults used added to params
(eeg_frange, eeg_wintype, eeg_winlen, eeg_winoverlap, eeg_freqbounds,
eeg_norm, asy_norm, ascent_version). Asymmetry pair indices are 0-based.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026.
"""
from __future__ import annotations

import warnings

import numpy as np

from .bb_compute_psd import bb_compute_psd
from .bb_fuzzy_fractal import bb_fuzzy_fractal
from .compute_asymmetry import compute_asymmetry
from .mlmath import median, prctile, round_dec, round_int
from .mlspec import rat, resample
from .resting_iaf import get_freqBounds, resting_iaf

__all__ = ['get_eeg_features']

_EPS = np.finfo(float).eps
_BANDS = ('delta', 'theta', 'alpha', 'beta', 'gamma')


def _band_mask(f, bands, i):
    """Bins of band i (0-based): [lower upper), the last band [lower upper]."""
    if i == bands.shape[0] - 1:
        return (f >= bands[i, 0]) & (f <= bands[i, 1])
    return (f >= bands[i, 0]) & (f < bands[i, 1])


def _moments(X):
    """MATLAB skewness(X, 0, 2) and kurtosis(X, 0, 2)."""
    n = X.shape[1]
    x0 = X - X.mean(axis=1, keepdims=True)
    s2 = np.mean(x0 ** 2, axis=1)
    m3 = np.mean(x0 ** 3, axis=1)
    m4 = np.mean(x0 ** 4, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        sk = m3 / s2 ** 1.5
        ku = m4 / s2 ** 2
    if n > 2:
        sk = sk * np.sqrt(n * (n - 1)) / (n - 2)
    else:
        sk = np.full_like(sk, np.nan)
    if n > 3:
        ku = ((n + 1) * ku - 3 * (n - 1)) * (n - 1) / ((n - 2) * (n - 3)) + 3
    else:
        ku = np.full_like(ku, np.nan)
    return sk, ku


def _get(params, key, default):
    v = params.get(key)
    if v is None or (np.size(v) == 0 and not isinstance(v, str)):
        params[key] = default
        return default
    return v


def get_eeg_features(signals, params):
    """signals: channels x samples (uV). params: fs and chanlocs (required),
    eeg_time, eeg_frequency, eeg_nonlinear, and the options of the module
    header. Returns (features, params)."""
    params = dict(params)
    X = np.atleast_2d(np.asarray(signals, float))
    fs = params.get('fs')
    if not fs:
        raise ValueError("get_eeg_features: params['fs'] (EEG sampling rate) is required.")
    chanlocs = params.get('chanlocs')
    if chanlocs is None:
        raise ValueError("get_eeg_features: params['chanlocs'] (EEG channel locations) is required.")
    n_chan = X.shape[0]
    do_time = bool(params.get('eeg_time'))
    do_freq = bool(params.get('eeg_frequency'))
    do_nl = bool(params.get('eeg_nonlinear'))
    feats = {}

    if do_freq:
        fRange = _get(params, 'eeg_frange', [1, 40])
        if (params.get('clean_eeg') and params.get('lowpass') is not None
                and params['lowpass'] < fRange[1]):
            warnings.warn(f"The low-pass filter ({params['lowpass']:g} Hz) is below the top of the "
                          f'EEG frequency range ({fRange[1]:g} Hz): the highest band is attenuated.')
        wintype = _get(params, 'eeg_wintype', 'hamming')
        winlen = _get(params, 'eeg_winlen', 2)
        overlap = _get(params, 'eeg_winoverlap', 50)
        freqbounds = str(_get(params, 'eeg_freqbounds', 'conventional')).lower()
        eeg_norm = _get(params, 'eeg_norm', 1)
        asy_norm = bool(_get(params, 'asy_norm', False))

    print('----------------------------------------------------')
    print('               Extracting EEG features ')
    print('----------------------------------------------------')

    # ---- time domain
    if do_time:
        print('Calculating time-domain EEG features...')
        sk, ku = _moments(X)
        q = np.array([prctile(row, [25, 75]) for row in X])
        feats['time'] = {'rms': np.sqrt(np.mean(X ** 2, axis=1)),
                         'var': X.var(axis=1, ddof=1),
                         'skewness': sk, 'kurtosis': ku,
                         'iqr': q[:, 1] - q[:, 0]}

    # ---- frequency domain
    if do_freq:
        PWR, PWR_DB, f = bb_compute_psd(X, fs * winlen, wintype, overlap, None, fs, fRange, 'psd')
        PWR, PWR_DB = np.atleast_2d(PWR), np.atleast_2d(PWR_DB)
        bands = np.array([[f[0], 4], [4, 8], [8, 13], [13, 30], [30, fRange[1]]], float)

        if freqbounds == 'individualized':
            print('Estimating individualized alpha band bounds...')
            ab = np.full((n_chan, 2), np.nan)
            for i in range(n_chan):
                try:
                    ab[i] = get_freqBounds(PWR[i], f, fs, [7, 14], fs * winlen, 1)[0]
                except Exception:          # MATLAB: try ... catch, end
                    pass
            ab = ab[~np.isnan(ab).any(axis=1)]
            alpha_b = (np.array([median(ab[:, 0]), median(ab[:, 1])]) if ab.size
                       else np.array([np.nan, np.nan]))
            if (np.all(~np.isnan(alpha_b)) and alpha_b[0] > bands[1, 0]
                    and alpha_b[1] < bands[3, 1]):
                bands[1, 1] = alpha_b[0]
                bands[2] = alpha_b
                bands[3, 0] = alpha_b[1]
                print(f'Individualized alpha band: {alpha_b[0]:.2f}-{alpha_b[1]:.2f} Hz ')
            else:
                warnings.warn('No alpha peak detected to individualize the frequency bands. '
                              'Using conventional bands.')

        df = float(np.mean(np.diff(f)))
        masks = [_band_mask(f, bands, i) for i in range(5)]
        print('Calculating band-power on each EEG channel:')
        band_val = np.full((n_chan, 5), np.nan)
        q = {k: np.full(n_chan, np.nan) for k in
             ('delta_abs', 'theta_abs', 'alpha_abs', 'beta_abs', 'gamma_abs', 'total_abs',
              'delta_rel', 'theta_rel', 'alpha_rel', 'beta_rel', 'gamma_rel',
              'alpha_theta', 'theta_beta', 'alpha_beta', 'alpha_tplusb',
              'paf', 'median', 'sef90')}
        a_search = (f >= 7) & (f <= 13)
        edges = np.concatenate([[f[0] - df / 2], f + df / 2])
        for i in range(n_chan):
            pwr, pdb = PWR[i], PWR_DB[i]
            if eeg_norm == 0:
                band_val[i] = [np.mean(pwr[m]) for m in masks]
            elif eeg_norm == 1:
                band_val[i] = [np.mean(pdb[m]) for m in masks]
            tot = np.sum(pwr) * df
            absb = [np.sum(pwr[m]) * df for m in masks]
            den = max(tot, _EPS)
            q['total_abs'][i] = tot
            for b, v in zip(_BANDS, absb):
                q[b + '_abs'][i] = v
                q[b + '_rel'][i] = v / den
            if eeg_norm == 2:
                band_val[i] = [q[b + '_rel'][i] for b in _BANDS]
            aD, aT, aA, aB, aG = absb
            q['alpha_theta'][i] = aA / max(aT, _EPS)
            q['theta_beta'][i] = aT / max(aB, _EPS)
            q['alpha_beta'][i] = aA / max(aB, _EPS)
            q['alpha_tplusb'][i] = aA / max(aT + aB, _EPS)
            if a_search.any():
                q['paf'][i] = f[a_search][int(np.argmax(pwr[a_search]))]
            cs = np.concatenate([[0.0], np.cumsum(pwr)]) * df
            if cs[-1] > 0:
                q['median'][i] = np.interp(0.5 * cs[-1], cs, edges)
                q['sef90'][i] = np.interp(0.9 * cs[-1], cs, edges)

        freq = {'freqs': f, 'pwr': PWR if eeg_norm == 0 else PWR_DB}
        for j, b in enumerate(_BANDS):
            freq[b] = band_val[:, j]
        freq['bands'] = bands
        feats['frequency'] = freq
        feats['qeeg'] = q

        # Individual alpha frequency (alpha centre of gravity, restingIAF)
        print('Attempting to find the individual alpha frequency (IAF) for each EEG channel...')
        pSum, pChans, _ = resting_iaf(X, n_chan, 1, [1, 30], round_int(fs), [7, 14], 11, 5)
        freq['IAF_mean'] = round_dec(pSum['cog'], 3)
        freq['IAF'] = round_dec(pChans['gravs'], 3)
        if not np.isnan(freq['IAF_mean']):
            print(f"Mean IAF across all channels: {freq['IAF_mean']:g} ")
        elif np.all(np.isnan(freq['IAF'])):
            warnings.warn('Failed to find the IAF on all EEG channels. This can be due to improperly '
                          'preprocessed data or lack of alpha peak in the power spectral distribution.')

        # Alpha asymmetry (on uV^2/Hz)
        if len(np.atleast_1d(chanlocs)) > 1:
            alpha_pwr = np.nanmean(PWR[:, masks[2]], axis=1)
            tot_pwr = np.nanmean(PWR, axis=1)
            asy, labels, nums = compute_asymmetry(alpha_pwr, asy_norm, chanlocs, False, tot_pwr)
            freq['asymmetry'] = round_dec(asy, 3)
            freq['asymmetry_pairs_labels'] = labels
            freq['asymmetry_pairs_num'] = nums
        else:
            warnings.warn('Only one EEG channel detected. Cannot compute alpha asymmetry.')

    # ---- nonlinear domain (fuzzy entropy, fractal dimension)
    if do_nl:
        print('Computing EEG features in the nonlinear-domain (this may take a while)...')
        Xn, fsn = X, fs
        if fs > 100:
            p, qq = rat(90 / fs, 1e-4)
            fsn = fs * p / qq
            print(f'Resampling EEG data to {round_dec(fsn, 2):g} Hz to avoid memory issues and '
                  'increase speed... ')
            Xn = resample(X, p, qq)
        fe, fd, params['ascent_version'] = bb_fuzzy_fractal(Xn, 2, .15, 2, 1,
                                                            bool(params.get('parpool')))
        feats['nonlinear'] = {'FD': fd, 'FE': fe}

    return feats, params
