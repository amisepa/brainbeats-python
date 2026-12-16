"""get_coupling_series - Slow brain, heart and respiration series for the
brain-heart coupling analysis, one sample per heartbeat (or on a uniform grid).
Python port of get_coupling_series.m.

Heart rate variability lives below 0.4 Hz, so the coupling is measured between
slow fluctuations: the power envelopes of the EEG bands (per region), the NN
interval series and respiration (Zanetti et al., 2019; Schulz et al., 2019;
Pernice et al., 2022). The heartbeat-evoked EEG (cardiac field and
heartbeat-evoked potential) is removed first: left in, EEG power would follow
the number of heartbeats in each window. See get_coupling_series.m for the
measurements behind the settings.

Sample indices (heartbeats, channels, PPG onsets) are 0-based; times in s, the
first sample at 0.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.signal import hilbert

from .matlab_utils import matlab_round
from .mlsignal import filtfilt, fir1, interp1, movmean

__all__ = ['get_coupling_series']

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30))
BAND_NAMES = ('delta', 'theta', 'alpha', 'beta')
_BLOCK = 2 ** 24            # samples filtered at once (channels x time)


def get_coupling_series(X, fs, chanlocs, beats, NN_t, NN, resp=None, opt=None, broadband=False):
    """Series of EEG band power, heart period and respiration.

    X         (channels, samples) EEG (uV) on its original time line; NaN where
              samples were removed: each run of valid samples is processed alone
    fs        sampling rate (Hz)
    chanlocs  list of dicts with 'labels' (and 'theta', 'radius' for the 'auto'
              regions), as EEGLAB's
    beats     sample indices of the heartbeats (real beats only)
    NN_t, NN  times (s, beat closing each one) and NN intervals (s)
    resp      dict or list of dicts: 'source' ('channel', 'ecg', 'ppg_riiv',
              'ppg_riav' or 'none'); 'signal' (samples) for 'channel'; 't' and
              'amp' (beat times, s, and QRS amplitudes) for 'ecg'
    opt       dict, all optional (MATLAB's names): grid ('beat' or 'uniform'),
              fs_out (2 Hz), bands, band_names, regions ('auto', 'all',
              'channels', a dict {name: labels} or a list of (name, labels)), cfa
              ('evoked', 'ssp', 'both', 'none'), cfa_window ((-0.3, 0.7) s),
              ssp_n (2), min_seg (30 s), bridge (1 s), decim ('bin' or
              'resample'), win, nn_interp ('spline'), resp_phase, vascular ('pat',
              'pamp'), ppg (dict: onsets, raw, sig, window)
    broadband also return Xc: the broadband EEG (channels, samples), cardiac
              field removed, NaN in the gaps, for compute_comod

    Returns a dict: t (s), grid, fs_out (samples per second), eeg (regions, bands,
    times: log10 power, uV^2), heart (NN, ms), resp (proxies, times; None without
    one), resp_source, vasc, vasc_names, regions (list of dicts: name, chans,
    labels), bands, band_names, cfa (method, window, share_var, ssp_patterns,
    ssp_explained), cfa_method.
    """
    o = dict(fs_out=2, bands=BANDS, band_names=BAND_NAMES, regions='auto', cfa='evoked',
             cfa_window=(-0.3, 0.7), ssp_n=2, vascular=(), resp_phase=False, bridge=1, min_seg=30,
             decim='bin', win=None, nn_interp='spline', grid='beat', ppg=None)
    o.update({k: v for k, v in (opt or {}).items() if v is not None})
    X = np.array(X, float, ndmin=2)                       # a copy: gaps are bridged in it
    fs = float(fs)
    n_chan, n_pts = X.shape
    bands = np.atleast_2d(np.asarray(o['bands'], float))
    nb = bands.shape[0]
    win = o['win'] if o['win'] is not None else 1 / o['fs_out']
    is_beat = str(o['grid']).lower() == 'beat'
    decim = str(o['decim']).lower()
    if is_beat:
        fso, step = 1.0, 1                                # runs need no grid alignment
    else:
        fso = float(o['fs_out'])
        if abs(fs / fso - matlab_round(fs / fso)) > 1e-9:
            raise ValueError(f'get_coupling_series: the EEG sampling rate ({fs:g} Hz) must be a multiple '
                             f'of the grid rate ({fso:g} Hz).')
        step = int(matlab_round(fs / fso))                # EEG samples per grid point
    regions = _make_regions(o['regions'], chanlocs, n_chan)
    # Flat channels (e.g. the reference) have no power, log10(0) = -inf: left
    # out of their region; a region with only flat channels is dropped
    with warnings.catch_warnings():                     # all-NaN channels: flat too
        warnings.simplefilter('ignore', RuntimeWarning)
        flat = ~(np.nanmax(X, axis=1) - np.nanmin(X, axis=1) > 0) if X.shape[1] else np.ones(n_chan, bool)
    if flat.any():
        kept = []
        for r in regions:
            keep = ~flat[r['chans']]
            if keep.all():
                kept.append(r)
            elif not keep.any():
                warnings.warn(f"Region {r['name']} left out: its channels are flat.")
            else:
                gone = [lab for lab, k in zip(r['labels'], keep) if not k]
                warnings.warn(f"Region {r['name']}: flat channel(s) {', '.join(gone)} left out.")
                kept.append({**r, 'chans': r['chans'][keep], 'labels': [lab for lab, k in zip(r['labels'], keep) if k]})
        regions = kept
        if not regions:
            raise ValueError("get_coupling_series: every region's channels are flat.")
    nr = len(regions)

    # Short gaps bridged for the filters only (linear interpolation); every
    # interval or grid window touching one is left out below
    bridged = np.zeros(n_pts, bool)
    ok = np.isfinite(X).all(axis=0)
    for a, e in _runs(~ok):                               # gap: samples a .. e - 1
        if a > 0 and e < n_pts and e - a <= o['bridge'] * fs:
            w = np.arange(1, e - a + 1) / (e - a + 1)
            X[:, a:e] = X[:, a - 1:a] + (X[:, e:e + 1] - X[:, a - 1:a]) * w
            bridged[a:e] = True
    cb = np.concatenate(([0], np.cumsum(bridged)))        # bridged samples before each one

    # Runs of valid samples (first, end), starting on the grid
    seg = [(a + (-a) % step, e) for a, e in _runs(np.isfinite(X).all(axis=0))]
    seg = [(a, e) for a, e in seg if e - a >= o['min_seg'] * fs]
    if not seg:
        raise ValueError(f"get_coupling_series: no run of clean EEG longer than {o['min_seg']:g} s.")

    # Filters: broadband (lowest to highest band edge), then each band
    fbb = _bandpass_fir(fs, (bands[:, 0].min(), bands[:, 1].max()))
    fband = [_bandpass_fir(fs, b) for b in bands]
    edge_s = int(np.ceil(max(f.size for f in [*fband, fbb]) / 2))      # EEG samples lost at each run edge
    edge = int(np.ceil(edge_s / fs * fso)) + 10 * (decim == 'resample')
    l_win = int(matlab_round(win * fs))

    # 1. Broadband filter, per run
    Y = np.full(X.shape, np.nan)
    for a, e in seg:
        for c in _blocks(n_chan, e - a):
            Y[c, a:e] = filtfilt(fbb, 1, X[c, a:e])

    # 2. Cardiac field artifact
    beats = np.zeros(0, int) if beats is None else np.asarray(beats, float).ravel().astype(int)
    cfa = str(o['cfa']).lower()
    info = {'method': o['cfa'], 'window': np.asarray(o['cfa_window'], float), 'share_var': None,
            'ssp_patterns': None, 'ssp_explained': None}
    if cfa != 'none' and beats.size:
        Y = _remove_cardiac_field(Y, beats, fs, cfa, o, bridged, info)
    Xc = None
    if broadband:
        Xc = Y.copy()
        Xc[:, bridged] = np.nan

    # 3. Band power envelopes, averaged per region, to the grid ('beat': mean
    # power over each NN interval, the interval that ends with the beat)
    NN_t = np.asarray(NN_t, float).ravel()
    NN = np.asarray(NN, float).ravel()
    if is_beat:
        T = NN.size
        t = NN_t.copy()
        b_end = matlab_round(NN_t * fs)                   # samples b_start .. b_end - 1
        b_start = b_end - matlab_round(NN * fs)
    else:
        T = (n_pts - 1) // step + 1
        t = np.arange(T) / fso
    beats_in = []                                         # per run: intervals inside it, away from
    for a, e in seg:                                      # the filter edges and the bridged gaps
        if not is_beat:
            break
        with np.errstate(invalid='ignore'):
            k = np.flatnonzero((b_start >= a + edge_s) & (b_end <= e - edge_s))
        k = k[cb[b_end[k].astype(int)] == cb[b_start[k].astype(int)]]
        beats_in.append((k, b_start[k].astype(int) - a, b_end[k].astype(int) - a))

    def beat_mean(x, lo, hi):
        cs = np.concatenate(([0.0], np.cumsum(x)))
        return (cs[hi] - cs[lo]) / (hi - lo)

    eeg = np.full((nr, nb, T), np.nan)
    for j, (a, e) in enumerate(seg):
        g = a // step                                     # grid index of the run's first sample
        for b in range(nb):
            pw = np.zeros((nr, e - a))                    # mean power of each region's channels
            for c in _blocks(n_chan, e - a):
                P = np.abs(hilbert(filtfilt(fband[b], 1, Y[c, a:e]), axis=-1)) ** 2
                for r, reg in enumerate(regions):
                    mine = reg['chans'][(reg['chans'] >= c.start) & (reg['chans'] < c.stop)] - c.start
                    if mine.size:
                        pw[r] += P[mine].sum(axis=0) / reg['chans'].size
            for r in range(nr):
                with np.errstate(divide='ignore', invalid='ignore'):
                    if is_beat:
                        k, lo, hi = beats_in[j]
                        eeg[r, b, k] = np.log10(beat_mean(pw[r], lo, hi))
                        continue
                    z = (np.log10(_to_grid(pw[r], step, l_win, 'bin')) if decim == 'bin'
                         else _to_grid(np.log10(pw[r]), step, l_win, 'resample'))
                _trim(z, edge)
                c = a + np.arange(z.size) * step          # NaN where the window touches a bridged gap
                lo = np.maximum(c - l_win // 2, 0)
                hi = np.minimum(c + (l_win + 1) // 2, n_pts)
                z[cb[hi] > cb[lo]] = np.nan
                eeg[r, b, g:g + z.size] = z

    # 4. Heart: NN interval (ms); 'beat': the intervals themselves (implausible
    # ones set to NaN); uniform grid: interpolated, nothing across gaps > 3 s
    with np.errstate(invalid='ignore'):
        plausible = (NN >= 0.25) & (NN <= 2)
        if is_beat:
            heart = np.where((NN > 2) | (NN < 0.25), np.nan, NN * 1000)
        else:
            heart = interp1(NN_t, NN * 1000, t, o['nn_interp'])
            for k in np.flatnonzero(np.diff(NN_t) > 3):
                heart[(t > NN_t[k]) & (t < NN_t[k + 1])] = np.nan

    # 5. PPG pulse of each interval: arrival time, amplitude, foot value
    ppg = o['ppg']
    pulse = None
    if ppg and np.size(ppg.get('onsets')):
        pulse = _ppg_features(ppg, fs, NN_t - NN)
        if not is_beat:
            pulse = {k: interp1(NN_t, v, t, 'pchip') for k, v in pulse.items()}

    # 6. Respiration: one or several proxies, all exogenous inputs of the model
    base = np.isfinite(eeg).all(axis=(0, 1)) & np.isfinite(heart)
    out_resp, names = [], []
    for rs in [resp] if isinstance(resp, dict) else list(resp or []):
        src = str(rs.get('source', 'none')).lower()
        z = zc = zs = None
        if src == 'channel':
            z, zc, zs = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
            flp = _lowpass_fir(fs, 1)
            x = np.asarray(rs['signal'], float).ravel()
            for j, (a, e) in enumerate(seg):
                xf = filtfilt(flp, 1, x[a:e])
                if is_beat:
                    k, lo, hi = beats_in[j]
                    z[k] = beat_mean(xf, lo, hi)
                    if o['resp_phase']:                   # phase at the beat closing the interval
                        ph = np.angle(hilbert(xf - movmean(xf, matlab_round(8 * fs))))
                        zc[k], zs[k] = np.cos(ph[hi - 1]), np.sin(ph[hi - 1])
                    continue
                v = _to_grid(xf, step, l_win, decim)
                _trim(v, edge)
                z[a // step:a // step + v.size] = v
        elif src == 'ecg':
            z = interp1(rs['t'], rs['amp'], t, 'pchip')   # 'beat': the QRS amplitudes themselves
        elif src in ('ppg_riiv', 'ppg_riav'):
            if pulse is None:
                warnings.warn(f"No PPG: respiration '{src}' ignored.")
            else:
                z = pulse['foot' if src == 'ppg_riiv' else 'amp']
        if z is not None and _covered(z, base, src):
            out_resp.append(z)
            names.append(src)
        if src == 'channel' and o['resp_phase'] and is_beat:
            out_resp += [zc, zs]
            names += ['channel_cos', 'channel_sin']

    # 7. Vascular series from the PPG, modelled like the heart period
    vasc, vasc_names = [], []
    vn = o['vascular']
    for v in [vn] if isinstance(vn, str) else list(vn):
        if not v:
            continue
        if pulse is None:
            warnings.warn('No PPG: vascular series ignored.')
            break
        v = str(v).lower()
        if v not in ('pat', 'pamp'):
            raise ValueError(f"Unknown vascular series '{v}' ('pat' or 'pamp').")
        z = pulse['pat' if v == 'pat' else 'amp']
        if _covered(z, base, v):
            vasc.append(z)
            vasc_names.append(v)

    S = {'t': t, 'grid': str(o['grid']).lower(),
         # beats per second: the frequency axis is in Hz at the mean heart period
         'fs_out': 1 / float(np.mean(NN[plausible])) if is_beat else fso,
         'eeg': eeg, 'heart': heart, 'resp': np.array(out_resp) if out_resp else None,
         'resp_source': '+'.join(names) if names else 'none',
         'vasc': np.array(vasc) if vasc else None, 'vasc_names': vasc_names, 'regions': regions,
         'bands': bands, 'band_names': list(o['band_names']), 'cfa': info, 'cfa_method': o['cfa']}
    return (S, Xc) if broadband else S


# ------------------------------------------------------------------ helpers
def _runs(ok):
    """Runs of true values: (first, end) pairs."""
    d = np.diff(np.concatenate(([0], np.asarray(ok, int), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _blocks(n_chan, n):
    k = max(1, _BLOCK // max(n, 1))
    return [slice(c, min(c + k, n_chan)) for c in range(0, n_chan, k)]


def _trim(z, edge):
    if edge:
        z[:edge] = np.nan
        z[-edge:] = np.nan


def _remove_cardiac_field(Y, beats, fs, cfa, o, bridged, info):
    """'ssp': the first spatial components of the heartbeat-locked average
    projected out at all times; 'evoked': that average subtracted (least-squares
    deconvolution, so that overlapping windows are handled); 'both'."""
    n_chan, n_pts = Y.shape
    lag = np.arange(matlab_round(o['cfa_window'][0] * fs), matlab_round(o['cfa_window'][1] * fs) + 1).astype(int)
    L = lag.size
    r = beats[:, None] + lag
    keep = (r >= 0) & (r < n_pts)
    c = np.broadcast_to(np.arange(L), r.shape)
    D = sparse.csr_matrix((np.ones(int(keep.sum())), (r[keep], c[keep])), shape=(n_pts, L))
    valid = np.isfinite(Y).all(axis=0) & ~bridged
    Dv = D[valid]
    G = (Dv.T @ Dv).toarray()
    G[np.arange(L), np.arange(L)] += 1e-10 * np.trace(G) / L      # only guards a strictly periodic beat train
    v0 = np.var(Y[:, valid], axis=1, ddof=1)

    def template():                                       # L x channels heartbeat-locked average
        return solve(G, Dv.T @ Y[:, valid].T, assume_a='pos')
    if cfa in ('ssp', 'both'):
        T = template()
        _, sv, W = np.linalg.svd(T - T.mean(axis=0), full_matrices=False)
        ns = min(int(o['ssp_n']), n_chan - 1)
        W = W[:ns].T
        info['ssp_patterns'] = W
        info['ssp_explained'] = sv[:ns] ** 2 / np.sum(sv ** 2)
        Y = Y - W @ (W.T @ Y)
    if cfa in ('evoked', 'both'):
        Y = Y - (D @ template()).T
    with np.errstate(invalid='ignore', divide='ignore'):
        info['share_var'] = 1 - np.var(Y[:, valid], axis=1, ddof=1) / v0    # share of each channel's variance
    return Y


def _ppg_features(ppg, fs, t_start):
    """Pulse of each interval (first onset in t_start + window): arrival time (ms),
    amplitude (foot to peak) and foot value, from the PPG low-passed at 8 Hz (sign
    set to match ppg['sig'], the polarity-corrected signal of get_rr)."""
    win = ppg.get('window')
    win = (0.04, 0.5) if win is None else win
    raw = np.asarray(ppg['raw'], float).ravel()
    ok = np.isfinite(raw)
    x = filtfilt(_lowpass_fir(fs, 8), 1, np.where(ok, raw, 0.0))
    x[~ok] = np.nan
    if ppg.get('sig') is not None and np.size(ppg['sig']):
        if np.corrcoef(x[ok], np.asarray(ppg['sig'], float).ravel()[ok])[0, 1] < 0:
            x = -x
    onsets = np.asarray(ppg['onsets'], float).ravel().astype(int)
    to = onsets / fs
    F = {k: np.full(t_start.size, np.nan) for k in ('pat', 'amp', 'foot')}
    w = int(matlab_round(0.45 * fs))
    first = np.searchsorted(to, t_start + win[0], 'left')
    for k, j in enumerate(first):
        if not np.isfinite(t_start[k]) or j >= to.size or to[j] > t_start[k] + win[1]:
            continue
        s = onsets[j]
        if s + w >= x.size or np.isnan(x[s:s + w + 1]).any():
            continue
        F['pat'][k] = (to[j] - t_start[k]) * 1000
        F['foot'][k] = x[s]
        F['amp'][k] = x[s:s + w + 1].max() - x[s]
    return F


def _covered(z, base, name):
    """A respiration proxy or vascular series that would remove more than half of
    the usable samples from the whole model is ignored, with a warning. Usable: in
    runs of >= 20 complete samples."""
    c = _usable(base & np.isfinite(z)) / max(_usable(base), 1)
    if c < 0.5:
        warnings.warn(f"'{name}' would leave {100 * c:.0f}% of the clean heartbeats in runs long enough to "
                      'model (poor signal?): ignored.')
    return c >= 0.5


def _usable(m):
    return sum(e - a for a, e in _runs(m) if e - a >= 20)


def _to_grid(x, step, L, method):
    """Values of x (starting on the grid) at the grid points: mean over L samples
    centered on each point ('bin'), or anti-aliased decimation ('resample')."""
    nz = (x.size - 1) // step + 1
    if method == 'bin':
        lo = np.arange(nz) * step - L // 2
        ok = (lo >= 0) & (lo + L <= x.size)
        cs = np.concatenate(([0.0], np.cumsum(x)))
        z = np.full(nz, np.nan)
        z[ok] = (cs[lo[ok] + L] - cs[lo[ok]]) / L
        return z
    from .mlspec import resample
    mu = x.mean()
    return resample(x - mu, 1, step)[:nz] + mu


def _bandpass_fir(fs, band):
    """Hamming-windowed FIR for filtfilt; transition 25% of the low edge (0.5-2 Hz)."""
    tw = max(0.5, min(0.25 * band[0], 2))
    return fir1(2 * int(np.ceil(3.3 / tw * fs / 2)), np.asarray(band, float) / (fs / 2), 'bandpass')


def _lowpass_fir(fs, fc):
    return fir1(2 * int(np.ceil(3.3 / (0.5 * fc) * fs / 2)), fc / (fs / 2))


def _make_regions(spec, chanlocs, n_chan):
    """Regions as a list of dicts: name, chans (0-based indices), labels."""
    labels = [str(c['labels']) for c in (chanlocs if chanlocs is not None else [])]
    if len(labels) != n_chan:
        if chanlocs is None and isinstance(spec, str):
            labels = [f'ch{i + 1}' for i in range(n_chan)]
        else:
            raise ValueError('get_coupling_series: one channel location per EEG channel is needed.')

    def region(name, idx):
        return {'name': name, 'chans': np.asarray(idx, int), 'labels': [labels[i] for i in idx]}
    if not isinstance(spec, str):
        out = []
        for name, want in (spec.items() if isinstance(spec, dict) else spec):
            want = {str(w).lower() for w in ([want] if isinstance(want, str) else want)}
            idx = [i for i, lab in enumerate(labels) if lab.lower() in want]
            if idx:
                out.append(region(name, idx))
            else:
                warnings.warn(f'Region {name}: none of its channels found.')
        return out
    if spec.lower() == 'channels':
        return [region(lab, [i]) for i, lab in enumerate(labels)]
    if spec.lower() == 'all':
        return [region('all', range(n_chan))]
    pos = [(_number(c.get('theta')), _number(c.get('radius'))) for c in (chanlocs if chanlocs is not None else [])]
    if len(pos) != n_chan or any(v is None for p in pos for v in p):
        warnings.warn('No channel locations: one region with all channels.')
        return [region('all', range(n_chan))]
    th, rd = np.array(pos).T
    # x toward the nose, y to the right
    x, y = rd * np.cos(np.deg2rad(th)), rd * np.sin(np.deg2rad(th))
    grp = np.full(n_chan, 'central', dtype=object)
    grp[(np.abs(y) >= 0.35) & (np.abs(x) < 0.15)] = 'temporal'
    grp[x >= 0.15] = 'frontal'
    grp[x <= -0.15] = 'posterior'
    return [region(g, np.flatnonzero(grp == g)) for g in ('frontal', 'central', 'temporal', 'posterior')
            if np.any(grp == g)]


def _number(v):
    """A channel coordinate as a float (None when empty)."""
    v = np.asarray(v if v is not None else [], dtype=object).ravel()
    try:
        return float(v[0]) if v.size else None
    except (TypeError, ValueError):
        return None
