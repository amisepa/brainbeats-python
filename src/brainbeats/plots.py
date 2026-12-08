"""plots - The figures of the MATLAB plugin, with matplotlib.

Python versions of BrainBeats' figures (plot_NN.m, the HEP figures of
run_HEP.m, plot_hep_ics.m, plot_features.m), drawn from the outputs of this
package. matplotlib is optional: pip install "brainbeats[plot]".

    plot_heartbeats   heart signal with its beats, RR and NN intervals (plot_NN)
    plot_hep          HEP of all channels with scalp maps, and the single heartbeats of the ROI
    plot_hep_tf       ROI HEP against the surrogate heartbeats, HRSP and HRPC
    plot_cfa          QRS map of the cardiac field artifact and its stability
    plot_hep_ics      map, ICLabel class and HEP of each independent component
    plot_features_psd HRV and EEG power spectra with their bands and the IAF
    plot_eeg_features scalp maps of the EEG features
    plot_coherence    NN intervals and the coherence score of each 64-s window
    topomap           scalp map from EEGLAB channel locations (theta, radius)

Each function returns the matplotlib Figure. Not ported: the 3-D head plot of
the alpha asymmetry (a scalp map here), the scrolling of the heart signal (the
first seconds are shown) and the interactive EEGLAB plots.

Copyright (C) Cedric Cannard, 2026.
"""
from __future__ import annotations

import numpy as np

__all__ = ['plot_heartbeats', 'plot_hep', 'plot_hep_tf', 'plot_cfa', 'plot_hep_ics',
           'plot_features_psd', 'plot_eeg_features', 'plot_coherence', 'topomap', 'PARULA']

# MATLAB's parula, from its anchor colors (the default colormap of the MATLAB figures)
_PARULA = [(0.2422, 0.1504, 0.6603), (0.2810, 0.3228, 0.9579), (0.1786, 0.5289, 0.9682),
           (0.0689, 0.6948, 0.8394), (0.2161, 0.7843, 0.5923), (0.6720, 0.7793, 0.2227),
           (0.9970, 0.7659, 0.2199), (0.9769, 0.9839, 0.0805)]
_BANDS = ['#A2142F', '#D95319', '#EDB120', '#0072BD', '#4DBEEE']     # MATLAB's line colors
_BLUE = '#0072BD'
_ORANGE = '#D95319'


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:                       # pragma: no cover
        raise ImportError('brainbeats.plots needs matplotlib: pip install "brainbeats[plot]"') from exc
    return plt


def _parula():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('parula', _PARULA, N=256)


PARULA = None          # filled on first use (matplotlib imported lazily)


def _cmap(cmap):
    global PARULA
    if cmap is not None:
        return cmap
    if PARULA is None:
        PARULA = _parula()
    return PARULA


def _style(fig, size=10):
    for ax in fig.axes:
        for item in [ax.title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels():
            item.set_fontweight('bold')
        ax.tick_params(labelsize=size)


def _labels(chanlocs):
    return [str(c.get('labels', '')) for c in chanlocs]


def _xy(chanlocs):
    """EEGLAB polar coordinates (theta in degrees, nose up; radius 0.5 at the
    head's edge) -> x (left to right), y (back to front)."""
    th = np.deg2rad([float(c.get('theta', np.nan)) for c in chanlocs])
    rd = np.array([float(c.get('radius', np.nan)) for c in chanlocs])
    return rd * np.sin(th), rd * np.cos(th)


def topomap(ax, values, chanlocs, *, vlim=None, cmap=None, electrodes=True, contours=6,
            head=True, colorbar=False, cbar_label=None, grid=101, half=None):
    """Scalp map of values (one per channel) from EEGLAB channel locations,
    interpolated with a thin-plate spline as EEGLAB's topoplot does by default
    ('v4', biharmonic), out to the outermost electrode. vlim: (min, max), or
    'absmax' for symmetric limits. half='left': values on the left hemisphere
    only (one per electrode pair), the right half left blank."""
    from scipy.interpolate import RBFInterpolator
    values = np.asarray(values, float).ravel()
    x, y = _xy(chanlocs)
    ok = np.isfinite(values) & np.isfinite(x) & np.isfinite(y)
    x, y, v = x[ok], y[ok], values[ok]
    r_max = max(0.5, float(np.max(np.hypot(x, y))) * 1.02)
    g = np.linspace(-r_max, r_max, grid)
    gx, gy = np.meshgrid(g, g)
    # the whole square, clipped to the disk below: NaNs at its edge would draw steps
    gz = RBFInterpolator(np.c_[x, y], v, kernel='thin_plate_spline')(
        np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    if half == 'left':
        gz[gx > 0] = np.nan
    if isinstance(vlim, str) and vlim == 'absmax':
        lim = np.nanmax(np.abs(v))
        vlim = (-lim, lim)
    vmin, vmax = vlim if vlim is not None else (np.nanmin(v), np.nanmax(v))
    im = ax.imshow(gz, origin='lower', extent=(-r_max, r_max, -r_max, r_max), cmap=_cmap(cmap),
                   vmin=vmin, vmax=vmax, interpolation='bilinear')
    from matplotlib.patches import Circle
    disk = Circle((0, 0), r_max, transform=ax.transData)
    im.set_clip_path(disk)                                              # smooth edge
    if contours and vmax > vmin:
        cs = ax.contour(gx, gy, gz, levels=np.linspace(vmin, vmax, contours + 2)[1:-1], colors='k',
                        linewidths=0.4)
        cs.set_clip_path(disk)
    if half == 'left':
        ax.plot([0, 0], [-r_max, r_max], color='0.5', lw=0.8)
    if electrodes:
        ax.plot(x, y, 'k.', markersize=2.5)
    if head:
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(0.5 * np.cos(t), 0.5 * np.sin(t), 'k', lw=2)
        ax.plot([-0.09, 0, 0.09], [0.495, 0.575, 0.495], 'k', lw=2)            # nose
        ear_y = np.array([0.0555, 0.0775, 0.0783, 0.0746, 0.0555, -0.0055, -0.0932, -0.1313,
                          -0.1384, -0.1199]) * 1.0
        ear_x = np.array([0.497, 0.510, 0.518, 0.5299, 0.5419, 0.54, 0.547, 0.532, 0.510, 0.489])
        ax.plot(ear_x, ear_y, 'k', lw=1.5)
        ax.plot(-ear_x, ear_y, 'k', lw=1.5)
    ax.set_xlim(-r_max - 0.06, r_max + 0.06)
    ax.set_ylim(-r_max - 0.06, r_max + 0.1)
    ax.set_aspect('equal')
    ax.axis('off')
    if colorbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if cbar_label:
            cb.set_label(cbar_label, fontweight='bold')
    return im


# ---------------------------------------------------------------- heart
def _heart_arrays(res):
    """beats, RR, RR times, NN, NN times, NN beats from analyze_heart's
    HeartResult or process_heart's dict (0-based samples, s)."""
    if isinstance(res, dict):
        return (np.asarray(res['peaks'], int), np.asarray(res['RR'], float),
                np.asarray(res['RR_t'], float), np.asarray(res['NN'], float),
                np.asarray(res['NN_t'], float), np.asarray(res['Npeaks'], float))
    return (np.asarray(res.beats, int), np.asarray(res.rr, float), np.asarray(res.rr_times, float),
            np.asarray(res.nn, float), np.asarray(res.nn_times, float),
            np.asarray(res.nn_beats, float))


def plot_heartbeats(res, fs, signal=None, *, kind='ecg', unit='a.u.', window=8.0):
    """The heart signal with its beats, the RR intervals before and the NN
    intervals after correction, and the first `window` seconds (plot_NN.m).
    res: process_heart's dict (pop_run_hep: HEP['brainbeats']['heart']),
    whose band-passed signal is shown, as in MATLAB; or analyze_heart's
    HeartResult with the signal given (shown high-passed at 0.5 Hz, without
    its offset and drifts)."""
    plt = _plt()
    if isinstance(res, dict) and signal is None:
        sig = np.asarray(res['sig'], float).ravel()
    elif signal is None:
        raise ValueError('plot_heartbeats: give the signal with an analyze_heart result.')
    else:
        from scipy.signal import butter, sosfiltfilt
        sig = np.asarray(signal, float).ravel()
        if not isinstance(res, dict):
            sig = sosfiltfilt(butter(2, 0.5, 'highpass', fs=fs, output='sos'), sig - np.median(sig))
    t = np.arange(sig.size) / fs
    peaks, rr, rr_t, nn, nn_t, npk = _heart_arrays(res)
    peaks = peaks[(peaks >= 0) & (peaks < sig.size)]
    nn_amp = np.interp(nn_t, t, sig)
    ok = np.isfinite(npk) & (npk >= 0) & (npk < sig.size)
    nn_amp[ok] = sig[np.round(npk[ok]).astype(int)]
    name = 'ECG' if kind == 'ecg' else 'PPG'
    fig, axs = plt.subplots(3, 1, figsize=(14, 8.5))
    ax = axs[0]
    ax.plot(t, sig, color=_BLUE, lw=0.5)
    ax.plot(peaks / fs, sig[peaks], '.', color='r', ms=4)
    ax.plot(nn_t, nn_amp, '.', color='#A2142F', ms=4)
    sd = np.nanstd(sig)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-10 * sd, 10 * sd)
    ax.set_title(f'Entire {name} time series + ' + ('R-peaks' if kind == 'ecg' else 'peaks'))
    ax.set_ylabel(unit)
    ax = axs[1]
    ax.plot(rr_t, rr, '--', color='r', lw=0.7, label='RR (before)')
    ax.plot(nn_t, nn, '-', color=_BLUE, lw=1, label='NN (after)')
    ax.set_xlim(min(rr_t.min(initial=np.inf), nn_t.min(initial=np.inf)),
                max(rr_t.max(initial=0), nn_t.max(initial=0)))
    ax.set_title('NN intervals (blue) & RR artifacts before correction (red)')
    ax.set_ylabel('NN intervals (s)')
    ax.set_xlabel('Time (s)')
    ax.legend(loc='upper right')
    ax = axs[2]
    w = t <= window
    ax.plot(t[w], sig[w], color=_BLUE, lw=1.2, label='signal')
    p = peaks[peaks / fs <= window]
    ax.plot(p / fs, sig[p], '+', color='r', ms=10, mew=2, label='before correction')
    q = nn_t <= window
    ax.plot(nn_t[q], nn_amp[q], '+', color='k', ms=11, mew=2, label='after correction')
    ax.set_xlim(0, window)
    ax.set_title(f'{name} signal + ' + ('R peaks' if kind == 'ecg' else 'pulse wave peaks')
                 + f' (first {window:g} s)')
    ax.set_ylabel(unit)
    ax.set_xlabel('Time (s)')
    ax.legend(loc='upper right')
    _style(fig)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- HEP
def _hep_parts(HEP):
    bb = HEP['brainbeats']
    labels = _labels(HEP['chanlocs'])
    roi_lab = bb.get('preprocessings', {}).get('hep_roi') or bb.get('roi', {}).get('channels') or []
    roi = [labels.index(r) for r in roi_lab if r in labels]
    unit = 'uV/cm²' if str(HEP.get('ref', '')).lower() == 'csd-transform' else 'µV'
    return bb, labels, roi, unit


def plot_hep(HEP):
    """HEP at every channel (mean of the epochs) with scalp maps at the R-peak
    and at the largest deflections of the ROI HEP at 150-350 ms and from
    350 ms to the epoch end, each labeled with its correlation with the map
    of the QRS (r_CFA); below, the single heartbeats of the ROI (10-heartbeat
    moving average, colors to 3 robust SDs) and their average (run_HEP.m)."""
    plt = _plt()
    from matplotlib.patches import ConnectionPatch
    bb, labels, roi, unit = _hep_parts(HEP)
    X = np.asarray(HEP['data'], float)                     # channels x times x heartbeats
    t = np.asarray(HEP['times'], float)
    chanlocs = list(HEP['chanlocs'])
    erp = X.mean(axis=2)
    roi_trials = X[roi].mean(axis=0)                      # times x heartbeats
    roi_hep = _trimmean(roi_trials, 20)
    map_times = [t[np.argmin(np.abs(t))]]
    for lo, hi in ((150, 350), (350, t[-1])):
        iw = np.flatnonzero((t >= lo) & (t <= hi))
        if iw.size:
            map_times.append(t[iw[np.argmax(np.abs(roi_hep[iw]))]])
    iq = np.flatnonzero((t >= -30) & (t <= 60))
    cfa_map = erp[:, iq[np.argmax(erp[:, iq].std(axis=0, ddof=1))]]

    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(5, 1, height_ratios=[0.9, 1.6, 0.45, 2.1, 0.6], hspace=0.08)
    ax = fig.add_subplot(gs[1])
    colors = plt.cm.tab10(np.arange(erp.shape[0]) % 10)
    for c in range(erp.shape[0]):
        ax.plot(t, erp[c], color=colors[c], lw=0.8)
    ax.axvline(0, color='k', ls=':', lw=1.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel(f'Potential ({unit})')
    lim = np.max(np.abs(erp[:, np.searchsorted(t, map_times)]))
    n = len(map_times)
    line_colors = [_BLUE, _ORANGE, '#EDB120']
    for k, mt in enumerate(map_times):
        i = int(np.argmin(np.abs(t - mt)))
        r = np.corrcoef(erp[:, i], cfa_map)[0, 1]
        mx = (k + 0.5) / n * 0.5 + 0.25                       # map centers across the top
        max_ = fig.add_axes([mx - 0.06, 0.765, 0.12, 0.12])
        topomap(max_, erp[:, i], chanlocs, vlim=(-lim, lim), electrodes=False, contours=6)
        max_.set_title(f'{mt:.0f} ms\n$r_{{CFA}}$ = {r:.2f}', fontsize=10)
        ymax = erp[:, i][np.argmax(np.abs(erp[:, i]))]
        ax.plot([mt, mt], [erp[:, i].min(), erp[:, i].max()], color=line_colors[k % 3], lw=1)
        con = ConnectionPatch(
            xyA=(0, -0.62), coordsA=max_.transData, xyB=(mt, ymax), coordsB=ax.transData,
            color=line_colors[k % 3], lw=1.5)
        fig.add_artist(con)

    # single heartbeats of the ROI
    ax2 = fig.add_subplot(gs[3])
    sm = _movmean(roi_trials, 10)
    lim2 = 3 * 1.4826 * np.median(np.abs(sm - np.median(sm)))
    im = ax2.imshow(sm.T, aspect='auto', origin='lower', cmap=_cmap(None),
                    extent=(t[0], t[-1], 0.5, sm.shape[1] + 0.5), vmin=-lim2, vmax=lim2)
    ax2.axvline(0, color='k', lw=2.5)
    ax2.set_ylabel('Heartbeats')
    ax2.tick_params(labelbottom=False)
    ax2.set_title(f'Single heartbeats: ROI ({len(roi)} channels)')
    cax = fig.add_axes([0.915, 0.13, 0.015, 0.27])
    fig.colorbar(im, cax=cax)
    ax3 = fig.add_subplot(gs[4], sharex=ax2)
    ax3.plot(t, roi_trials.mean(axis=1), color='b', lw=2)
    ax3.axhline(0, color='k', lw=1.5)
    ax3.axvline(0, color='k', lw=2.5)
    ax3.set_facecolor('#EEF3FB')
    ax3.set_xlim(t[0], t[-1])
    ax3.set_xlabel('Time (ms)')
    ax3.set_ylabel(unit)
    _style(fig)
    fig.subplots_adjust(left=0.09, right=0.9, top=0.98, bottom=0.07)
    return fig


def _trimmean(x, percent, axis=-1):
    """MATLAB trimmean (percent: total share left out, half at each end)."""
    from scipy.stats import trim_mean
    return trim_mean(x, percent / 200, axis=axis)


def _movmean(x, k):
    """Moving mean along the heartbeats (axis 1), window k (MATLAB movmean)."""
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(np.asarray(x, float), size=k, axis=1, mode='nearest')


def _sig_spans(sig):
    d = np.diff(np.r_[0, sig.astype(int), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


def _surr_stat(surr):
    stat = surr.get('stat', 'fdr')
    if 'p_' + str(stat) not in surr['hep']:
        stat = 'fdr'
    names = {'tfce': 'TFCE p < .05 (family-wise)', 'tmax': 'max-statistic p < .05 (family-wise)',
             'fdr': 'FDR p < .05'}
    return stat, names[stat]


def _hep_vs_surr(ax, t, y, S, sig, lw=2):
    if S is not None:
        lo, hi = S['null_lo'], S['null_hi']
        yl = np.array([min(lo.min(), y.min()), max(hi.max(), y.max())])
        yl = yl + np.array([-1, 1]) * 0.08 * np.diff(yl)
        for a, b in zip(*_sig_spans(sig)):
            ax.axvspan(t[a], t[b], color=(1, 0.85, 0.85), lw=0)
        ax.fill_between(t, lo, hi, color=(0.8, 0.8, 0.8), alpha=0.8, lw=0)
        ax.set_ylim(*yl)
    ax.plot(t, y, 'k', lw=lw)
    ax.axvline(0, color='k', ls='--', lw=0.8)
    ax.set_xlim(t[0], t[-1])


def plot_hep_tf(HEP, power='induced'):
    """ROI HEP against the surrogate heartbeat trains (gray: 95% of them, red:
    p < .05 with the statistic chosen, max statistic by default), the HRSP
    (power='induced': the HEP subtracted from each heartbeat) and the HRPC,
    with the contours of p < .05 (run_HEP.m plot_hep_tf). Between the dashed
    lines (+/-2 SD of the wavelets) the values include the QRS; the dotted
    lines do the same for the nearest previous and next heartbeats."""
    plt = _plt()
    bb, labels, roi, unit = _hep_parts(HEP)
    R = bb['roi']
    tf, surr = R['tf'], R.get('surrogate')
    t = np.asarray(R['hep_times'], float)
    y = np.asarray(R['hep'], float).reshape(-1, t.size)[0]
    name = f"ROI ({len(R['channels'])} channels)"
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    if surr is not None:
        stat, stat_name = _surr_stat(surr)
        S = {k: np.asarray(surr['hep'][k], float).reshape(-1, t.size)[0] for k in ('null_lo', 'null_hi')}
        sig = np.asarray(surr['hep']['p_' + stat]).reshape(-1, t.size)[0] < 0.05
        _hep_vs_surr(ax, t, y, S, sig)
        ax.set_title(f"HEP, {name}: gray = 95% of {surr['nSurrHep']} surrogate heartbeat trains, "
                     f'red = {stat_name}', fontsize=10)
    else:
        _hep_vs_surr(ax, t, y, None, None)
        ax.set_title(f'HEP, {name}')
    ax.axhline(0, color='k', ls=':', lw=0.8)
    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel(f'HEP ({unit})')

    times = np.asarray(tf['times'], float)
    freqs = np.asarray(tf['freqs'], float)
    cycles = float(tf.get('cycles', 5))
    guide = 2 * cycles / (2 * np.pi * freqs) * 1000
    ibi = np.asarray(bb.get('prestim', {}).get('ibi', []), float)
    near = np.nanmin(ibi) if ibi.size and np.isfinite(ibi).any() else np.nan
    hname, hlabel = ('hrsp_induced', 'HRSP, HEP subtracted') if power == 'induced' else ('hrsp', 'HRSP')
    maps = [np.asarray(tf[hname], float)[0], np.asarray(tf['hrpc'], float)[0]]
    titles = [f'{hlabel}, {name} (dB)', f'HRPC, {name} (pairwise phase consistency)']
    for k in range(2):
        ax = fig.add_subplot(gs[1, k])
        M = maps[k]
        if k == 0:
            lim = np.nanmax(np.abs(M))
            vmin, vmax = -lim, lim
        else:
            vmin, vmax = np.nanmin(M), np.nanmax(M)
        im = ax.imshow(M, aspect='auto', origin='lower', cmap=_cmap(None), vmin=vmin, vmax=vmax,
                       extent=(times[0], times[-1], freqs[0], freqs[-1]), interpolation='nearest')
        if surr is not None:
            S = surr.get(hname if k == 0 else 'hrpc')
            if S is not None:
                pf = 'p_' + stat if 'p_' + stat in S else 'p_fdr'
                P = np.asarray(S[pf], float)[0] < 0.05
                if P.any() and not P.all():
                    ax.contour(times, freqs, P.astype(float), levels=[0.5], colors='k', linewidths=1.5)
        ax.plot(-guide, freqs, 'w--', guide, freqs, 'w--', lw=1)
        if np.isfinite(near):
            ax.plot(guide - near, freqs, 'w:', near - guide, freqs, 'w:', lw=1.5)
        ax.axvline(0, color='k', ls='--', lw=0.8)
        ax.set_xlim(times[0], times[-1])
        ax.set_ylim(freqs[0], freqs[-1])
        ax.set_xlabel('Latency (ms)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title(titles[k], fontsize=10)
        fig.colorbar(im, ax=ax)
    _style(fig)
    return fig


def plot_cfa(HEP):
    """QRS map of the cardiac field artifact, and its stability over the
    recording: map of the heartbeats before vs after each time point, and of
    each block vs the other heartbeats, with the same for the heartbeats in
    random order (what noise alone gives) (run_HEP.m plot_cfa_map)."""
    plt = _plt()
    bb, labels, roi, unit = _hep_parts(HEP)
    cfa = bb['cfa']
    chanlocs = list(HEP['chanlocs'])
    fig = plt.figure(figsize=(12, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1], hspace=0.45, wspace=0.3)
    ax = fig.add_subplot(gs[:, 0])
    topomap(ax, cfa['map'], chanlocs, vlim='absmax', colorbar=True)
    ax.set_title(f"QRS map: {cfa['latency']:g} ms after the R-peak\nGFP {cfa['gfp']:.2f} {unit}")
    gray = (0.55, 0.55, 0.55)
    blocks = cfa.get('blocks') or []
    parts = [cfa.get('split'),
             {'minutes': np.array([np.mean(b['minutes']) for b in blocks]),
              'r': np.array([b['r'] for b in blocks]),
              'r_random': np.array([b['r_random'] for b in blocks]),
              'r_random_lo': np.array([b['r_random_lo'] for b in blocks])} if blocks else None]
    summary = str(cfa.get('summary', ''))
    head = summary.split(':')[0].split('(')[0].strip()
    labs = ['before vs after (min)', 'block vs the other heartbeats (min)']
    for k, P in enumerate(parts):
        ax = fig.add_subplot(gs[k, 1])
        if P is not None and np.size(P['minutes']):
            x = np.asarray(P['minutes'], float)
            r = np.asarray(P['r'], float)
            lo = np.asarray(P['r_random_lo'], float)
            ax.plot(x, P['r_random'], '-', color=gray, lw=2, label='random order (median)')
            ax.plot(x, lo, '--', color=gray, lw=1.5, label='random order (2.5th percentile)')
            ax.plot(x, r, 'ko-', mfc='k', lw=1.5, label='recording order')
            ax.set_ylim(min(np.nanmin(lo), np.nanmin(r), 0.5) - 0.05, 1)
        ax.set_xlabel(f'Time in the recording: {labs[k]}')
        ax.set_ylabel('Map r')
        if k == 0:
            ax.legend(loc='lower left', frameon=False, fontsize=9)
            ax.set_title(f'Stability: {head}')
    _style(fig)
    return fig


def plot_hep_ics(HEP, per_fig=24):
    """Map, ICLabel class and HEP of each independent component against the
    surrogate heartbeat trains (gray: 95% of them, red: p < .05 with the
    statistic chosen, family-wise over all ICs) (plot_hep_ics.m). Returns the
    list of figures (per_fig ICs each)."""
    plt = _plt()
    I = HEP['brainbeats']['ics']
    ic = np.asarray(I['ic'], int) + 1                       # numbered from 1, as EEGLAB
    t = np.asarray(I['hep_times'], float)
    hep = np.asarray(I['hep'], float).reshape(ic.size, -1)
    maps = np.asarray(I['maps'], float)
    surr = I.get('surrogate')
    probs = I.get('iclabel')
    classes = I.get('iclabel_classes') or []
    if surr is not None:
        stat, _ = _surr_stat(surr)
        sig_all = np.asarray(surr['hep']['p_' + stat]) < 0.05
        stat_name = {'tfce': 'TFCE p < .05, family-wise over all ICs',
                     'tmax': 'max-statistic p < .05, family-wise over all ICs',
                     'fdr': 'FDR p < .05'}[stat]
        n_null = surr.get('nSurrHep', surr.get('nSurr'))
    figs = []
    n_col = 4
    for first in range(0, ic.size, per_fig):
        idx = np.arange(first, min(first + per_fig, ic.size))
        n_row = int(np.ceil(idx.size / n_col))
        fig = plt.figure(figsize=(16, 0.6 + 2.3 * n_row))
        gs = fig.add_gridspec(n_row, 3 * n_col, wspace=0.6, hspace=0.55)
        for j, k in enumerate(idx):
            row, col = divmod(j, n_col)
            axm = fig.add_subplot(gs[row, 3 * col])
            topomap(axm, maps[:, k], list(I['chanlocs']), vlim='absmax', electrodes=False,
                    contours=0, grid=50)
            ax = fig.add_subplot(gs[row, 3 * col + 1:3 * col + 3])
            if surr is not None:
                S = {key: np.asarray(surr['hep'][key], float)[k] for key in ('null_lo', 'null_hi')}
                _hep_vs_surr(ax, t, hep[k], S, sig_all[k], lw=1.2)
            else:
                _hep_vs_surr(ax, t, hep[k], None, None, lw=1.2)
            lab = ''
            if probs is not None and np.size(probs):
                p = np.asarray(probs, float)[k]
                c = int(np.argmax(p))
                lab = f': {classes[c]} {100 * p[c]:.0f}%'
            ax.set_title(f'IC {ic[k]}{lab}', fontsize=9, fontweight='bold')
            ax.tick_params(labelsize=8)
            if j == 0:
                ax.set_ylabel('HEP (IC activation)', fontsize=8)
            if j >= idx.size - n_col:
                ax.set_xlabel('Latency (ms)', fontsize=8)
        title = 'HEP of the independent components (scalp map, ICLabel class)'
        if surr is not None:
            title += f': gray = 95% of {n_null} surrogate heartbeat trains, red = {stat_name}'
        fig.suptitle(title, fontsize=11, fontweight='bold')
        fig.subplots_adjust(left=0.02, right=0.99, top=1 - 0.75 / fig.get_figheight(),
                            bottom=0.5 / fig.get_figheight())
        figs.append(fig)
    return figs


# ---------------------------------------------------------------- features
def plot_features_psd(Features, params=None):
    """Power spectra of the HRV (estimated bands) and of the EEG (20% trimmed
    mean across channels, its bands and the IAF) (plot_features.m)."""
    plt = _plt()
    params = params or {}
    H = (Features.get('HRV') or {}).get('frequency')
    E = (Features.get('EEG') or {}).get('frequency')
    panels = [p for p in ((H, 'HRV'), (E, 'EEG')) if p[0] is not None]
    fig, axs = plt.subplots(len(panels), 1, figsize=(11, 3.8 * len(panels)), squeeze=False)
    for ax, (F, kind) in zip(axs[:, 0], panels):
        if kind == 'HRV':
            pwr = np.asarray(F['pwr'], float).ravel()
            freqs = np.asarray(F['pwr_freqs'], float).ravel()
            bands = np.asarray(F['bands'], float)
            base = np.nanmin(pwr)
            names = ['ULF', 'VLF', 'LF', 'HF']
            for i, nm in enumerate(names):
                v = F.get(nm.lower())
                if v is None or np.all(np.isnan(np.asarray(v, float))):
                    continue
                x = (freqs >= bands[i, 0]) & (freqs <= bands[i, 1])
                if x.any():
                    ax.fill_between(freqs[x], base, pwr[x], color=_BANDS[i], alpha=0.7, lw=0.5,
                                    edgecolor='k', label=nm)
            ax.set_xlim(freqs[np.isfinite(pwr)].min(), freqs[np.isfinite(pwr)].max())
            ax.set_ylim(base, None)
            norm = str(params.get('hrv_spec', 'LombScargle_norm')) == 'LombScargle_norm'
            ax.set_ylabel('Power (normalized)' if norm else 'Power (ms²/Hz)')
            ax.set_title('Power spectral density - HRV')
        else:
            pwr = _trimmean(np.asarray(F['pwr'], float), 20, axis=0)
            freqs = np.asarray(F['freqs'], float).ravel()
            bands = np.asarray(F.get('bands', [[freqs[0], 4], [4, 8], [8, 13], [13, 30],
                                                [30, freqs[-1]]]), float)
            base = np.nanmin(pwr)
            for i, nm in enumerate(['delta', 'theta', 'alpha', 'beta', 'gamma'][:len(bands)]):
                last = i == len(bands) - 1
                x = np.flatnonzero((freqs >= bands[i, 0]) & ((freqs <= bands[i, 1]) if last
                                                              else (freqs < bands[i, 1])))
                if not x.size:
                    continue
                x = np.arange(x[0], min(x[-1] + 2, freqs.size))
                ax.fill_between(freqs[x], base, pwr[x], color=_BANDS[i], alpha=0.7, lw=0.5,
                                edgecolor='k', label=nm)
            iaf = F.get('IAF_mean')
            if iaf is not None and np.isfinite(iaf):
                ax.axvline(iaf, color='k', ls='--', lw=1.5, label='IAF')
                ax.text(iaf, np.nanmax(pwr), f' IAF {iaf:.1f} Hz', va='top', fontweight='bold')
            ax.set_xlim(freqs[0], freqs[-1])
            ax.set_ylim(base, None)
            norm = params.get('eeg_norm', 1)
            ax.set_ylabel({0: 'Power (µV²/Hz)', 1: 'Power (dB)', 2: 'Power (normalized)'}.get(norm, 'Power'))
            ax.set_title('Power spectral density - EEG')
        ax.set_xlabel('Frequency (Hz)')
        ax.legend(loc='upper right')
    _style(fig)
    fig.tight_layout()
    return fig


def plot_eeg_features(Features, chanlocs, params=None):
    """Scalp maps of the EEG features: band power (mean over the windows),
    individual alpha frequency, fuzzy entropy, fractal dimension and alpha
    asymmetry (plot_features.m; the asymmetry on the left channel of each
    pair, as a 2-D map instead of MATLAB's 3-D head)."""
    plt = _plt()
    params = params or {}
    E = Features['EEG']
    F = E.get('frequency', {})
    NL = E.get('nonlinear', {})
    chanlocs = list(chanlocs)
    unit = {0: 'Power (µV²/Hz)', 1: 'Power (dB)', 2: 'Power (normalized)'}.get(params.get('eeg_norm', 1), 'Power')
    maps = []
    for b in ('delta', 'theta', 'alpha', 'beta', 'gamma'):
        if b in F:
            v = np.asarray(F[b], float)
            maps.append((f'{b.capitalize()} power', v.mean(axis=1) if v.ndim > 1 else v, unit, chanlocs))
    if 'IAF' in F:
        maps.append(('Individual alpha frequency (IAF)', np.asarray(F['IAF'], float).ravel(),
                     'Frequency (Hz)', chanlocs))
    if 'FE' in NL:
        maps.append(('Fuzzy entropy', np.asarray(NL['FE'], float).ravel(), 'Fuzzy entropy', chanlocs))
    if 'FD' in NL:
        maps.append(('Fractal dimension', np.asarray(NL['FD'], float).ravel(), 'Fractal dimension',
                     chanlocs))
    if 'asymmetry' in F and 'asymmetry_pairs_num' in F:
        pairs = np.asarray(F['asymmetry_pairs_num'], int)
        first = pairs[:, 0] - (1 if pairs.min() >= 1 else 0)      # 1-based, as MATLAB
        locs = [chanlocs[i] for i in first]
        maps.append(('Alpha asymmetry', np.asarray(F['asymmetry'], float).ravel(),
                     'ln(right) - ln(left)', locs))
    n_col = 3
    n_row = int(np.ceil(len(maps) / n_col))
    fig, axs = plt.subplots(n_row, n_col, figsize=(13, 4 * n_row), squeeze=False)
    for ax, (title, v, lab, locs) in zip(axs.ravel(), maps):
        asym = title == 'Alpha asymmetry'
        topomap(ax, v, locs, vlim='absmax' if asym else None, colorbar=True, cbar_label=lab,
                half='left' if asym else None)
        ax.set_title(title, fontweight='bold')
    for ax in axs.ravel()[len(maps):]:
        ax.axis('off')
    fig.tight_layout()
    return fig


def plot_coherence(res, *, title=None, axes=None, ylim=None):
    """NN intervals and the heart rhythm coherence score of each 64-s window
    (every 5 s), with the recording's score (dotted). res: analyze_heart's
    HeartResult; axes: two matplotlib axes to draw into (one column)."""
    plt = _plt()
    coh = res.hrv['frequency']['coherence']
    fig = None
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(7, 5.5))
    ax1, ax2 = axes
    t0 = 0.0
    ax1.plot(np.asarray(res.nn_times) - t0, 1000 * np.asarray(res.nn), 'k', lw=1)
    ax1.set_ylabel('NN interval (ms)')
    if title:
        ax1.set_title(title, fontweight='bold')
    ax2.plot(coh['times'], coh['scores'], '.-', color=_ORANGE, lw=1.5, ms=5)
    ax2.axhline(coh['score'], color='k', ls=':', lw=0.8)
    ax2.set_ylabel('Coherence score')
    ax2.set_xlabel('Time (s)')
    ax2.set_title(f"Coherence score {coh['score']:.2f}, at {coh['freq']:.3f} Hz")
    if ylim is not None:
        ax2.set_ylim(*ylim)
    for ax in (ax1, ax2):
        ax.set_xlim(0, max(np.nanmax(res.nn_times), np.nanmax(coh['times'], initial=0)))
    return fig if fig is not None else ax1.figure
