"""get_rr - Detect R-peaks (ECG) or pulse-wave onsets (PPG) and return RR intervals.

Python port of BrainBeats functions/get_RR.m (main, v1.7 in development):

    RR, RR_t, peaks, signal, times, polarity, HR = get_rr(signal, times, params)

ECG: Pan-Tompkins. 3-35 Hz zero-phase FIR band-pass (fir1 orders 3 x and
5 x round(fs / cutoff)), derivative, squaring, 150-ms Hann integration
(zero-phase); candidates above ecg_peakthresh (0.35) x the 98th percentile of
the integrated energy between 1 and 90 s; gaps longer than 1.5 x the median
candidate spacing searched again at half the threshold; polarity from one vote
per QRS segment (inverted leads flipped); each peak the extremum of its
segment, 250-ms refractory period (the larger peak kept), refined within
+/- 15 ms.

PPG: polarity from the quantile skewness of the slope (0.5-8 Hz Butterworth,
5th/50th/95th percentiles; light-intensity PPGs, inverted, are flipped);
0.5-Hz high-pass and 3-Hz low-pass FIR (zero-phase); findpeaks on the
negated signal for pulse onsets ('valleys', default here) or on the signal for
systolic peaks ('peaks'), with MinPeakDistance half the median interval of a
first pass and a prominence of at least 30% of the local (2-s) peak-to-peak
amplitude. 'upslope' (the default of analyze_heart, run_features and
pop_run_coupling): from each onset, the steepest point of the rise to the
systolic peak (within 0.5 s and before the next onset). The onset is a flat
minimum, so its time jitters; the upslope is a sharp maximum of the slope. On 62
ds003838 recordings (finger PPG, ECG R-peaks), pulse intervals followed the RR
intervals with r .996 instead of .989 (medians), 2.6 instead of 5.1 ms off.

Both: beat times refined to a fraction of a sample (vertex of the parabola
through the extremum and its two neighbors) for RR and RR_t; the first beat is
dropped so each interval is paired with the beat that closes it.

Conventions: times in ms (as EEG.times), outputs in s; `peaks` are 0-based
sample indices (MATLAB's minus one); `polarity` is None where MATLAB returns
[] (no beat found before the ECG polarity step). Checked against MATLAB on
the sample data and synthetic variants, ds003838 and MIT-BIH
(tests/test_heart_parity.py).

References: Pan & Tompkins (1985), IEEE Trans Biomed Eng 32(3):230-236;
Vest et al. (2018), Physiol Meas 39(10).

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import warnings

import numpy as np

from .matlab_utils import matlab_round
from .mlmath import round_dec
from .mlsignal import (fir1, filtfilt, hann, butter, prctile, mad, trimmean,
                       findpeaks, movmax, movmin, pchip_fill)

__all__ = ['get_rr']


def get_rr(signal, times, params):
    """Beats of an ECG or PPG. See the module docstring.

    params: dict with 'fs' and 'heart_signal' ('ecg' or 'ppg'), and the
    optional get_RR.m fields (ecg_bandpass, ecg_peakthresh, ecg_searchback,
    ecg_refperiod, ecg_polarity, ecg_adaptive_pol, ecg_flip_signal,
    ppg_polarity, ppg_bandpass, ppg_detect_mode, ppg_height_method).
    """
    fs = float(params['fs'])
    sig_type = str(params['heart_signal']).lower()
    times = np.asarray(times, float).ravel()
    if times.size > 1 and abs(np.median(np.diff(times)) * fs - 1) < 0.01:
        raise ValueError(f'get_RR: times appears to be in seconds (one sample every '
                         f'{np.median(np.diff(times)):.4f}). Pass times in milliseconds '
                         f'(e.g. EEG.times).')
    signal = np.asarray(signal, float).ravel().copy()
    times = times / 1000.0
    n = signal.size
    if times.size != n:
        raise ValueError('get_RR: times must have the same number of samples as signal.')

    # non-finite samples, which the filters cannot take: pchip between finite
    # samples, the nearest finite value at the ends
    ok = np.isfinite(signal)
    if not ok.any():
        raise ValueError(f'get_RR: the {sig_type.upper()} holds no finite sample (all NaN or Inf).')
    if not ok.all():
        warnings.warn(f'get_RR: {n - ok.sum()} non-finite samples '
                      f'({100 * (n - ok.sum()) / n:.2f}%) - interpolating before filtering.')
        signal = pchip_fill(signal)

    if sig_type == 'ecg':
        return _ecg(signal, times, fs, n, params)
    if sig_type == 'ppg':
        return _ppg(signal, times, fs, params)
    raise ValueError("get_RR: params.heart_signal must be 'ecg' or 'ppg'.")


def _empty(signal, times, polarity):
    e = np.zeros(0)
    return e, e, np.zeros(0, int), signal, times, polarity, e


def _ecg(signal, times, fs, n, params):
    bp = params.get('ecg_bandpass', None)
    bp_cutoff = [3.0, 35.0]
    if bp is not None and not isinstance(bp, bool) and np.size(bp) == 2:
        bp_cutoff = [float(v) for v in np.ravel(bp)]
    peak_thresh = float(params.get('ecg_peakthresh', 0.35))
    search_back = bool(params.get('ecg_searchback', True))
    ref_period = float(params.get('ecg_refperiod', 0.25))
    adaptive_pol = bool(params.get('ecg_adaptive_pol', False))
    ecg_polarity = params.get('ecg_polarity', None)
    if ecg_polarity is not None and np.size(ecg_polarity):
        ecg_polarity = float(np.sign(ecg_polarity))
    else:
        ecg_polarity = None

    # flatline check, in any unit
    med = np.median(signal)
    dev = prctile(np.abs(signal - med), 95)
    if dev <= 1e-5 * abs(med):
        raise ValueError('get_RR: ECG amplitude too small - likely a flat line.')

    # band-pass (false: pre-filtered)
    if bp is not None and np.size(bp) == 1 and not bool(np.ravel(bp)[0]):   # isequal(bp, false)
        print('  Bandpass filter: skipped (pre-filtered externally)')
    else:
        hp_order = 3 * int(matlab_round(fs / bp_cutoff[0]))
        b_hp = fir1(hp_order, bp_cutoff[0] / (fs / 2), 'high')
        _check_length(n, b_hp, fs, 'ECG', f'{bp_cutoff[0]:g}-Hz high-pass', 'ecg_bandpass')
        signal = filtfilt(b_hp, 1.0, signal)
        lp_order = 5 * int(matlab_round(fs / bp_cutoff[1]))
        b_lp = fir1(lp_order, bp_cutoff[1] / (fs / 2), 'low')
        _check_length(n, b_lp, fs, 'ECG', f'{bp_cutoff[1]:g}-Hz low-pass', 'ecg_bandpass')
        signal = filtfilt(b_lp, 1.0, signal)

    # Pan-Tompkins: differentiate, square, integrate (150-ms Hann, zero-phase)
    sqr = np.concatenate(([0.0], np.diff(signal))) ** 2
    nint = int(matlab_round(0.150 * fs))
    w = hann(nint)
    energy = filtfilt(w / w.sum(), 1.0, sqr)

    # energy threshold: 98th percentile between 1 s and 90 s (1-based, inclusive)
    i0 = int(matlab_round(fs))
    i1 = min(int(matlab_round(fs * 90)), n)
    xs = np.sort(energy[i0 - 1:i1])
    en_thres = xs[int(np.ceil(0.98 * xs.size)) - 1]
    poss = energy > peak_thresh * en_thres
    if not poss.any():
        warnings.warn('get_RR: no QRS candidates found - check signal quality.')
        return _empty(signal, times, None)

    # search-back over long gaps between candidates, at half the threshold
    if search_back:
        ind = np.flatnonzero(poss)
        if ind.size > 2:
            d = np.diff(times[ind])
            rrv = d[d > 0.01]
            if rrv.size:
                missed = np.flatnonzero(d > 1.5 * np.median(rrv))
                for a, b in zip(ind[missed], ind[missed + 1]):
                    poss[a:b + 1] = energy[a:b + 1] > 0.5 * peak_thresh * en_thres

    # segments (0-based, inclusive)
    edges = np.diff(np.concatenate(([0], poss.astype(np.int8), [0])))
    left = np.flatnonzero(edges == 1)
    right = np.flatnonzero(edges == -1) - 1
    nb = left.size
    if nb == 0:
        warnings.warn('get_RR: no QRS segments found after thresholding.')
        return _empty(signal, times, None)

    # polarity: forced, adaptive chunks (legacy) or one global QRS vote
    if ecg_polarity is not None:
        pol_seg = np.full(nb, ecg_polarity)
    elif adaptive_pol:
        pol_seg = _adaptive_polarity(signal, fs, n, left, right)
    else:
        votes = np.array([np.sign(signal[a:b + 1].max() - abs(signal[a:b + 1].min()))
                          for a, b in zip(left, right)])
        votes[votes == 0] = 1
        pol_global = np.sign(votes.sum()) or 1.0
        pol_seg = np.full(nb, pol_global)
        print(f"  Polarity: {'positive' if pol_global > 0 else 'negative'} "
              f'(global QRS vote, {int((votes == pol_global).sum())}/{nb} segments)')

    flip = bool(params.get('ecg_flip_signal', True))
    pol_major = np.sign(pol_seg.sum()) or 1.0
    if pol_major < 0 and flip:
        signal = -signal
        pol_seg = np.ones(nb)

    # peak: extremum of each segment per its polarity
    peaks = np.empty(nb, int)
    pkval = np.empty(nb)
    for i, (a, b) in enumerate(zip(left, right)):
        seg = signal[a:b + 1]
        j = int(np.argmax(seg)) if pol_seg[i] > 0 else int(np.argmin(seg))
        peaks[i] = a + j
        pkval[i] = seg[j]
    polarity = float(np.median(pkval))

    # refractory period: of two closer peaks, keep the larger |amplitude|
    order = np.argsort(peaks, kind='stable')
    peaks, pkval = peaks[order], pkval[order]
    keep = np.ones(peaks.size, bool)
    refr = int(matlab_round(ref_period * fs))
    for k in range(1, peaks.size):
        if peaks[k] - peaks[k - 1] < refr:
            if abs(pkval[k]) > abs(pkval[k - 1]):
                keep[k - 1] = False
            else:
                keep[k] = False
    peaks = peaks[keep]
    pol_kept = pol_seg[order][keep]

    # refinement: local extremum within +/- 15 ms
    micro = max(1, int(matlab_round(0.015 * fs)))
    for k in range(peaks.size):
        w1 = max(0, peaks[k] - micro)
        w2 = min(n - 1, peaks[k] + micro)
        seg = signal[w1:w2 + 1]
        peaks[k] = w1 + (int(np.argmax(seg)) if pol_kept[k] > 0 else int(np.argmin(seg)))
    _, first = np.unique(peaks, return_index=True)
    peaks = peaks[np.sort(first)]                       # unique(peaks, 'stable')

    t = _subsample_times(signal, peaks, times, fs)
    rr = np.diff(t)
    return rr, t[1:], peaks[1:], signal, times, polarity, 60.0 / rr


def _adaptive_polarity(signal, fs, n, left, right):
    """Legacy per-chunk polarity (params.ecg_adaptive_pol)."""
    sizes = [np.floor(n / fs / 4), np.floor(n / fs / 2), np.inf]
    sizes = [c for c in sizes if c >= 1]
    chunk_pol, chunk_n, n_chunks = None, n, 1
    for cs in sizes:
        if np.isinf(cs):
            chunk_n, n_chunks = n, 1
        else:
            chunk_n = int(matlab_round(cs * fs))
            n_chunks = max(1, n // chunk_n)
        chunk_pol = np.empty(n_chunks)
        for c in range(n_chunks):
            seg = signal[c * chunk_n:min((c + 1) * chunk_n, n)]
            chunk_pol[c] = np.sign(abs(prctile(seg, 99)) - abs(prctile(seg, 1))) or 1.0
        vals, counts = np.unique(chunk_pol, return_counts=True)
        mode = vals[np.argmax(counts)]                   # smallest value on ties
        if np.isinf(cs) or np.mean(chunk_pol != mode) <= 0.3:
            break
    mid = matlab_round((left + 1 + right + 1) / 2) - 1   # MATLAB round((left+right)/2), 0-based
    pol_seg = np.ones(left.size)
    for c in range(n_chunks):
        i1, i2 = c * chunk_n, min((c + 1) * chunk_n, n) - 1
        pol_seg[(mid >= i1) & (mid <= i2)] = chunk_pol[c]
    return pol_seg


def _ppg(signal, times, fs, params):
    detect_mode = str(params.get('ppg_detect_mode') or 'valleys').lower()
    if detect_mode not in ('valleys', 'upslope', 'peaks'):
        raise ValueError("'ppg_detect_mode' must be 'valleys', 'upslope' or 'peaks'.")
    height_method = str(params.get('ppg_height_method', 'prominence')).lower()

    pol = params.get('ppg_polarity', None)
    if pol is not None and np.size(pol):
        polarity = float(np.sign(pol))
    else:
        bP, aP = butter(2, np.array([0.5, min(8.0, 0.45 * fs)]) / (fs / 2))
        q = prctile(np.diff(filtfilt(bP, aP, signal - np.mean(signal))), [5, 50, 95])
        skew = (q[2] + q[0] - 2 * q[1]) / (q[2] - q[0])
        polarity = 1.0 - 2.0 * (skew < 0)
        print(f'  PPG polarity: quantile skewness of the slope {skew:+.2f}')
        if not abs(skew) >= 0.2:
            warnings.warn(f'get_RR: PPG polarity unclear (quantile skewness of the slope '
                          f"{skew:+.2f}; clean PPGs beyond +/-0.46): the PPG may hold few "
                          f"pulses. Check it, or set 'ppg_polarity'.")
    if polarity < 0:
        signal = -signal

    bpf = params.get('ppg_bandpass', True)
    if bpf is None or bool(bpf):
        b_hp = fir1(2 * int(matlab_round(fs / 0.5)), 0.5 / (fs / 2), 'high')
        _check_length(signal.size, b_hp, fs, 'PPG', '0.5-Hz high-pass', 'ppg_bandpass')
        signal = filtfilt(b_hp, 1.0, signal)
        b_lp = fir1(2 * int(matlab_round(fs / 3)), 3 / (fs / 2), 'low')
        signal = filtfilt(b_lp, 1.0, signal)

    det = signal if detect_mode == 'peaks' else -signal
    if height_method == 'prominence':
        tmp = findpeaks(det, min_peak_height=0)
        if tmp.size < 2:
            warnings.warn('get_RR: too few PPG peaks detected - check signal quality or detection mode.')
            return _empty(signal, times, polarity)
        min_dist = matlab_round(np.median(np.diff(tmp)) / 2)
        k = int(matlab_round(2 * fs))
        local_range = movmax(det, k) - movmin(det, k)
        peaks, prom = findpeaks(det, min_peak_distance=min_dist, prominence=True)
        peaks = peaks[prom >= 0.3 * local_range[peaks]]
    else:
        h = _min_peak_height(det, height_method)
        tmp = findpeaks(det, min_peak_height=h)
        if tmp.size < 2:
            warnings.warn('get_RR: too few PPG peaks detected - check signal quality or detection mode.')
            return _empty(signal, times, polarity)
        min_dist = matlab_round(np.median(np.diff(tmp)) / 2)
        peaks = findpeaks(det, min_peak_height=h, min_peak_distance=min_dist)

    tsig = signal                                        # its extrema are the beat times
    if detect_mode == 'upslope' and peaks.size:
        tsig = np.gradient(signal)
        up = _upslopes(signal, tsig, peaks, fs)
        _, first = np.unique(up, return_index=True)
        if first.size < up.size:
            print(f'  {up.size - first.size} pulses with the same upslope merged')
        peaks = up[np.sort(first)]
        print('  PPG beat times: steepest point of each pulse upstroke')

    t = _subsample_times(tsig, peaks, times, fs)
    rr = np.diff(t)
    return rr, t[1:], peaks[1:], signal, times, polarity, 60.0 / rr


def _upslopes(signal, slope, onsets, fs):
    """Steepest sample of the rise from each onset to its systolic peak: the
    maximum within 0.5 s and before the next onset (the onset itself when the
    signal does not rise)."""
    up = onsets.copy()
    end = np.minimum(onsets + int(matlab_round(0.5 * fs)), signal.size - 1)
    end[:-1] = np.minimum(end[:-1], onsets[1:] - 1)
    for k, (a, e) in enumerate(zip(onsets, end)):
        rise = int(np.argmax(signal[a:e + 1]))
        if rise >= 2:
            up[k] = a + np.argmax(slope[a:a + rise + 1])
    return up


def _min_peak_height(sig, method):
    """Global MinPeakHeight of the older PPG detection ('mad', 'std', 'trimmean')."""
    if method == 'mad':
        h = np.nanmedian(sig) + 0.5 * mad(sig)
    elif method == 'std':
        h = np.nanmedian(sig) + 0.5 * np.nanstd(sig, ddof=1)
    elif method == 'trimmean':
        pos = sig[sig > 0]
        h = trimmean(pos if pos.size else sig, 20)
    else:
        raise ValueError(f"estimateMinPeakHeight: unknown method '{method}'.")
    return float(round_dec(h, 2))                        # round(h, 2)


def _subsample_times(sig, pk, times, fs):
    """Times (s) of the extrema pk of sig, refined by the vertex of the parabola
    through each one and its two neighbors (|shift| <= half a sample; end
    samples and non-extrema keep their sample time)."""
    t = times[pk].copy()
    inner = (pk > 0) & (pk < sig.size - 1)
    p = pk[inner]
    y0, y1, y2 = sig[p - 1], sig[p], sig[p + 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    d[~np.isfinite(d) | (np.abs(d) > 0.5)] = 0.0
    t[inner] += d / fs
    return t


def _check_length(n, b, fs, what, filt, opt):
    """filtfilt needs more than 3 filter lengths of data."""
    need = 3 * (b.size - 1)
    if n <= need:
        raise ValueError(f'get_RR: the {what} is {n / fs:.1f} s long, and its {filt} filter '
                         f'needs more than {need / fs:.1f} s. Use a longer recording, or a '
                         f"band-passed signal with '{opt}' set to false.")
