"""view_coupling: the page is MATLAB's, and its data is complete and valid JSON.

Runs a short synthetic coupling analysis (8 channels, 6 min, respiration channel),
writes the page and reads its data back. The template must be byte-identical to
the MATLAB plugin's when that repository sits next to this one.
"""
import json
import pathlib
import re

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from brainbeats.run_coupling import run_coupling
from brainbeats.view_coupling import coupling_view_data, view_coupling

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = HERE.parent / 'src' / 'brainbeats' / 'view_coupling.html'
MATLAB = [HERE.parents[1] / d / 'functions' / 'view_coupling.html' for d in ('BrainBeats', 'BrainBeats-bhi')]


def test_template_is_matlabs():
    found = [p for p in MATLAB if p.is_file()]
    if not found:
        pytest.skip('MATLAB BrainBeats repository not found next to this one')
    assert any(p.read_bytes() == TEMPLATE.read_bytes() for p in found), \
        'view_coupling.html differs from the MATLAB plugin: copy it from BrainBeats/functions'


@pytest.fixture(scope='module')
def coupling():
    rng = np.random.default_rng(3)
    fs, T = 250, 360
    n = fs * T
    t = np.arange(n) / fs
    resp = np.sin(2 * np.pi * 0.25 * t) + 0.1 * rng.standard_normal(n)
    nn, tt = [], 0.5
    while tt < T - 1:
        d = 0.9 + 0.05 * np.sin(2 * np.pi * 0.25 * tt) + 0.03 * np.sin(2 * np.pi * 0.1 * tt) + 0.01 * rng.standard_normal()
        nn.append(d)
        tt += d
    beats = np.round(0.5 * fs + np.cumsum([0] + nn[:-1]) * fs).astype(int)
    beats = beats[beats < n]
    labs = ['Fz', 'F3', 'F4', 'Cz', 'C3', 'C4', 'Pz', 'O1']
    locs = [dict(labels=lab, theta=a, radius=r) for lab, a, r in
            zip(labs, [0, -39, 39, 90, -90, 90, 180, -162], [.25, .33, .33, 0, .25, .25, .25, .5])]
    X = rng.standard_normal((8, n)) * 10
    with threadpool_limits(1):
        return run_coupling(X, fs, beats=beats, chanlocs=locs, resp=resp, coupling_nboot=20,
                            coupling_comod_nnull=100, verbose=False)


def test_page_data(coupling, tmp_path):
    f = view_coupling(coupling, str(tmp_path / 'v.html'), show=False)
    page = pathlib.Path(f).read_text(encoding='utf-8')
    assert '__BRAINBEATS_DATA__' not in page
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)
    D = json.loads(m.group(1))                       # strict JSON: no NaN
    nC, nB, nM = len(D['chans']), len(D['bands']), len(D['mods'])
    assert (nC, nB, nM) == (8, 4, 2) and D['resp'] is True and len(D['x']) == 8
    for k in ('pcoh', 'coh', 'p', 'lag', 'lo', 'hi', 'cp', 'clag', 'clo', 'chi'):
        assert len(D[k]) == nC * nB * nM, k
    for k in ('s_pcoh', 's_coh', 's_null', 's_cnull'):
        assert len(D[k]) == nC * nB * len(D['f']), k
    nR = len(D['regions'])
    for k in ('g_eh', 'g_he', 'g_ehp', 'g_hep', 'g_eh95', 'g_he95'):
        assert len(D[k]) == nR * nB * len(D['gf']), k
    assert len(D['links']) == 2 * nR * nB
    for k in ('gc', 'q', 'p', 'lf', 'hf', 'pair', 'pair_lf', 'pair_hf', 'q_pair', 'te', 'p_te', 'q_te', 'trgc_ok'):
        assert k in D['links'][0], k
    assert {r['measure'] for r in D['region_table']} == {'COH', 'PCOH'}
    assert any(r['band'] == '' for r in D['resp_links'])            # respiration -> heart
    assert D['checks'] and D['report']


def test_column_major(coupling):
    """Flattened as MATLAB's x(:): channel fastest, then band, then rhythm."""
    D = coupling_view_data(coupling)
    B = coupling['comod']['band']['pcoh']
    c, b, m = 5, 2, 1
    assert D['pcoh'][c + 8 * (b + 4 * m)] == pytest.approx(round(B[c, b, m], 4), nan_ok=True)
