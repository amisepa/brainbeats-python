"""view_coupling - Interactive view of the brain-heart coupling results: the EEG
channels around the heart (or on the scalp), with buttons to switch the measure,
the EEG band and the heart rhythm. Python port of view_coupling.m: the same page
(view_coupling.html, identical in both packages) with the same data.

Measures:
  Strength, one link per channel (compute_comod)
  - coherence: total
  - partial coherence: respiration removed
    Width: value above chance; colored when p < .05 corrected over channels, EEG
    bands and heart rhythms; the color and the wide end show the signal that
    changes first, when the 95% confidence interval of the lag excludes 0
  Direction, one arrow per region and direction (compute_coupling)
  - Granger, total (pairwise): direct and mediated links
  - Granger, direct (conditional on respiration and the other EEG bands); hollow
    when the direction does not reverse with time (TRGC)
  - transfer entropy: direct, on ranks (Gaussian copula)
  - respiration: what it predicts in the EEG and the heart period
    Filled: p < .05 corrected (FDR; respiration: Bonferroni); dashed: before
    correction only
A table sets all the measures of a band side by side, with a reading per region.
'Save figure' writes the figure as SVG. The page needs no internet connection.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import html
import json
import math
import os
import tempfile
import webbrowser
from importlib import resources

import numpy as np

from .coupling_links import coupling_links
from .report_coupling import data_summary

__all__ = ['view_coupling', 'coupling_view_data']


def view_coupling(coupling, file=None, *, title=None, subtitle=None, heart_signal='ecg', show=True):
    """Write the interactive page of a coupling analysis and open it.

    coupling      output of run_coupling (or pop_run_coupling), with 'comod'
    file          HTML file to write (default: in the temporary folder)
    title, subtitle  page title and line under it (default: from the data)
    heart_signal  'ecg' or 'ppg'
    show          True: in a notebook, shown in the cell; otherwise opened in the
                  web browser. False: only written.
    Returns the file name."""
    D = coupling_view_data(coupling, title=title, subtitle=subtitle, heart_signal=heart_signal)
    page = render(D)
    if file is None:
        fd, file = tempfile.mkstemp(suffix='_coupling_view.html')
        os.close(fd)
    with open(file, 'w', encoding='utf-8', newline='') as fh:
        fh.write(page)
    print(f'Interactive brain-heart view: {file}')
    if show:
        _show(file, page)
    return file


def render(D):
    """The page with the data D (coupling_view_data) in it."""
    tpl = resources.files('brainbeats').joinpath('view_coupling.html').read_text(encoding='utf-8')
    js = json.dumps(_jsonable(D), separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return tpl.replace('__BRAINBEATS_DATA__', js)


def coupling_view_data(coupling, title=None, subtitle=None, heart_signal='ecg'):
    """The data of the page, as view_coupling.m builds it: arrays flattened in
    MATLAB's (column-major) order, NaN as null."""
    C = coupling.get('comod')
    if not C or 'band' not in C:
        raise ValueError("No comodulation coherence in these results: run the coupling analysis "
                         "with coupling_comod on.")
    S, B = coupling['series'], C['band']
    nchan, nb, nF = B['pcoh'].shape[0], len(C['band_names']), len(C['f'])
    r4 = lambda x: np.round(np.asarray(x, float).ravel(order='F'), 4)  # noqa: E731
    n_beats, dur, hr = data_summary(S)
    D = {}
    D['title'] = title or 'Brain-heart coupling'
    D['subtitle'] = subtitle or ('%d heartbeats, %.0f min, mean heart rate %.0f bpm. How EEG power and the '
                                 'heart period fluctuate together%s.' % (
                                     n_beats, dur / 60, hr,
                                     '' if C['cond_names'] else ' (respiration not recorded)'))
    D['heart_signal'] = str(heart_signal).lower()
    bands = np.atleast_2d(np.asarray(C['bands'], float))
    D['bands'] = list(C['band_names'])
    D['band_lo'], D['band_hi'] = bands[:, 0], bands[:, 1]
    D['mods'] = list(C['mod_names'])
    D['mod_bands'] = np.asarray(C['mod_bands'], float).ravel(order='F')
    D['f'] = np.round(np.asarray(C['f'], float), 5)
    D['resp'] = bool(C['cond_names'])

    # Channels: name, position on the head (x right, y front), region
    D['chans'] = [str(k + 1) for k in range(nchan)]
    D['x'] = D['y'] = []
    locs = C.get('chanlocs')
    if locs is not None and len(locs) == nchan:
        D['chans'] = [str(c['labels']) for c in locs]
        th = [_num(c.get('theta')) for c in locs]
        ra = [_num(c.get('radius')) for c in locs]
        if all(np.isfinite(th)) and all(np.isfinite(ra)):
            th, ra = np.deg2rad(th), np.asarray(ra)
            D['x'], D['y'] = r4(ra * np.sin(th)), r4(ra * np.cos(th))
    D['regions'] = [r['name'] for r in S['regions']]
    reg = np.zeros(nchan, int)
    for r in range(len(S['regions']) - 1, -1, -1):
        reg[np.asarray(S['regions'][r]['chans'], int)] = r + 1      # 1-based, 0 = none
    D['chan_region'] = reg

    # Strength, p and lag: channel x EEG band x heart rhythm
    for k, f in (('pcoh', 'pcoh'), ('coh', 'coh'), ('p', 'p_corr'), ('lag', 'lag'), ('lo', 'lag_lo'),
                 ('hi', 'lag_hi'), ('cp', 'coh_p_corr'), ('clag', 'coh_lag'), ('clo', 'coh_lag_lo'),
                 ('chi', 'coh_lag_hi')):
        D[k] = r4(B[f])

    # Coherence at each speed of fluctuation, mean over the carriers of the band
    car = np.asarray(C['carriers'], float)
    for k, name in (('pcoh', 's_pcoh'), ('coh', 's_coh'), ('pcoh_null', 's_null'), ('coh_null', 's_cnull')):
        A = np.full((nchan, nb, nF), np.nan)
        for b in range(nb):
            inb = (car >= bands[b, 0]) & (car < bands[b, 1])
            if inb.any():
                A[:, b, :] = np.asarray(C[k], float)[:, inb, :].mean(axis=1)
        D[name] = r4(A)

    # Regions, directed links, ECG reference, checks
    t = C['table']
    D['region_table'] = [{'measure': r['measure'], 'region': r['region'], 'band': r['band'], 'freq': r['freq'],
                          'value': r['value'], 'p': r['p_corr']}
                         for r in t if r['measure'] in ('COH', 'PCOH') and r['region'] != 'ECG channel']
    D['ecg_lag'] = []
    e = [r for r in t if r['region'] == 'ECG channel' and r['measure'] == 'LAG']
    if e:
        E = np.full((nb, len(C['mod_names'])), np.nan)
        for r in e:
            E[D['bands'].index(r['band']), D['mods'].index(r['freq'])] = r['value']
        D['ecg_lag'] = r4(E)
    L, chk, _, R = coupling_links(coupling, S)
    D['links'], D['resp_links'] = L, R
    # Influence at each speed (spectral Granger): region x band x frequency
    freqs = np.asarray(coupling['freqs'], float)
    idx = np.flatnonzero(freqs <= np.asarray(C['mod_bands'], float).max())
    idx = idx[::max(1, idx.size // 64)]
    D['gf'] = np.round(freqs[idx], 5)
    for k, name in (('gc_eh', 'g_eh'), ('gc_he', 'g_he'), ('gc_eh_pair', 'g_ehp'), ('gc_he_pair', 'g_hep'),
                    ('gc_eh_null95', 'g_eh95'), ('gc_he_null95', 'g_he95')):
        D[name] = np.round(np.asarray(coupling['spectra'][k], float)[:, :, idx].ravel(order='F'), 6)
    D['checks'] = [{'name': c[0], 'value': c[1], 'status': c[2]} for c in chk]
    D['report'] = list(coupling.get('report') or [])
    D['warnings'] = list(dict.fromkeys(coupling.get('warnings') or []))
    return D


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _jsonable(x):
    """JSON values as MATLAB's jsonencode writes them: NaN and Inf as null."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def _show(file, page):
    """In a notebook: the page in the cell. Otherwise: the web browser."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        if get_ipython() is not None and 'IPKernelApp' in get_ipython().config:
            display(HTML('<iframe srcdoc="%s" style="width:100%%;height:1500px;border:0"></iframe>'
                         % html.escape(page, quote=True)))
            return
    except ImportError:
        pass
    webbrowser.open('file://' + os.path.abspath(file).replace(os.sep, '/'))
