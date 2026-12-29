"""Parity of the brain-heart coupling analysis with MATLAB (get_coupling_series,
compute_coupling, compute_comod, coupling_links, report_coupling, the VAR
engine, pop_run_coupling).

References: tests/matlab/export_coupling_reference.m, in <root>/coupling (see
heart_reference.py): input_sim.mat (a simulated recording, int16 with a scale),
the sim_* cases (the functions called as brainbeats_process does, one set of
options each), engine.mat, and in the full set the sample_* cases
(brainbeats_process on sample_data/dataset.set: run_coupling from MATLAB's
heartbeats, and pop_run_coupling end to end when both heart pipelines agree).

Deterministic outputs are compared to 1e-6 of each array's largest magnitude;
p-values from shifts and bootstraps are counts and must be equal. The bootstrap
of compute_coupling is matched number for number when MATLAB's Gaussian numbers
are drawn by inversion (sim_boot), and compared statistically with MATLAB's
default ziggurat (sim_boot_zig). Indices are 1-based in the files.
"""
from __future__ import annotations

import numpy as np
import pytest

from brainbeats.compute_comod import compute_comod
from brainbeats.compute_coupling import compute_coupling
from brainbeats.coupling_links import coupling_links
from brainbeats.get_coupling_series import get_coupling_series
from brainbeats.report_coupling import report_coupling
from brainbeats.run_coupling import pop_run_coupling
from brainbeats.var_model import var_fit, var_order, var_spectral, var_ssgc
from heart_reference import case_files, load_case

FILES = case_files('coupling')
INPUT = [f for f in FILES if f.stem == 'input_sim']
SIM = [f for f in FILES if f.stem.startswith('sim_')]
SAMPLE = [f for f in FILES if f.stem.startswith('sample_ecg')]
SAMPLE_PPG = [f for f in FILES if f.stem.startswith('sample_ppg')]
POP = [f for f in FILES if f.stem.startswith('pop_')]
ENGINE = [f for f in FILES if f.stem == 'engine']

RTOL = 1e-6
COUNTS = ('.p', '.p_coh', '.p_pcoh', '.coh_p', '.p_corr', '.coh_p_corr', '.p_lf', '.p_hf', '.p_te')
INDEX = ('chans',)      # 1-based in MATLAB


# ------------------------------------------------------------------ comparison
class Diff:
    """Largest relative difference per output (|py - mat| / max |mat| of the
    array), and the failures."""

    def __init__(self, outliers=None):
        self.rel, self.fail = {}, []
        self.outliers = outliers or {}           # path suffix -> elements allowed to differ
        self.excused = []

    def num(self, a, b, where, rtol):
        a = np.asarray(a, float).ravel() if np.size(a) else np.zeros(0)
        b = np.asarray(b, float).ravel() if np.size(b) else np.zeros(0)
        if a.size != b.size:
            self.fail.append(f'{where}: size {a.size} vs {b.size}')
            return
        if not a.size:
            return
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        if np.any(nan_a != nan_b):
            self.fail.append(f'{where}: NaN at {np.flatnonzero(nan_a != nan_b)[:5]} '
                             f'({int(nan_a.sum())} vs {int(nan_b.sum())})')
            return
        ok = ~nan_b & np.isfinite(b)
        if np.any(np.isinf(b)) and not np.array_equal(a[np.isinf(b)], b[np.isinf(b)]):
            self.fail.append(f'{where}: Inf differ')
        if not ok.any():
            return
        scale = np.abs(b[ok]).max()
        allowed = next((n for k, n in self.outliers.items() if where.endswith(k)), 0)
        bad = np.abs(a[ok] - b[ok]) > rtol * scale
        if 0 < bad.sum() <= allowed:
            self.excused.append(f'{where}: {int(bad.sum())} of {int(ok.sum())} elements')
            ok[np.flatnonzero(ok)[bad]] = False
        d = np.abs(a[ok] - b[ok]).max() / scale if scale > 0 else np.abs(a[ok]).max()
        key = where.split('[')[0]
        self.rel[key] = max(self.rel.get(key, 0.0), float(d))
        if d > rtol:
            i = int(np.argmax(np.abs(a[ok] - b[ok])))
            self.fail.append(f'{where}: rel. diff {d:.3g} (py {a[ok][i]!r}, mat {b[ok][i]!r})')

    def tree(self, a, b, where, rtol=RTOL):
        if any(where.endswith(s) for s in COUNTS):
            rtol = min(rtol, 1e-9)              # counts of shifts or bootstrap samples
        if isinstance(b, dict):
            if isinstance(a, list) and a and isinstance(a[0], dict):     # table: list of rows vs columns
                a = {k: [r[k] for r in a] for k in a[0]}
            if not isinstance(a, dict):
                self.fail.append(f'{where}: {type(a).__name__} vs struct')
                return
            for k, v in b.items():
                if k not in a:
                    self.fail.append(f'{where}.{k}: missing')
                    continue
                self.tree(a[k], v, f'{where}.{k}', rtol)
        elif isinstance(b, str):                     # a cell with one string is loaded as a string
            if isinstance(a, (list, tuple)) and len(a) == 1:
                a = a[0]
            if a != b:
                self.fail.append(f'{where}: {a!r} vs {b!r}')
        elif isinstance(b, (list, np.ndarray)) and _strings(b):
            a = [a] if isinstance(a, str) else list(a)
            if [str(x) for x in a] != [str(x) for x in np.ravel(np.asarray(b, dtype=object))]:
                self.fail.append(f'{where}: {a!r} vs {list(b)!r}')
        elif isinstance(b, list) or (isinstance(b, np.ndarray) and b.dtype == object):
            b = list(np.ravel(np.asarray(b, dtype=object))) if isinstance(b, np.ndarray) else b
            a = list(a)
            if len(a) != len(b):
                self.fail.append(f'{where}: {len(a)} vs {len(b)} elements')
                return
            for i, (x, y) in enumerate(zip(a, b)):
                self.tree(x, y, f'{where}[{i}]', rtol)
        elif b is None or (isinstance(b, np.ndarray) and b.size == 0):    # '' and {} are loaded as []
            if a is not None and a != '' and np.size(a) and not (isinstance(a, (list, tuple)) and not a):
                self.fail.append(f'{where}: {a!r} vs empty')
        else:
            if a is None:
                self.fail.append(f'{where}: None vs {b!r}')
                return
            if where.split('.')[-1] in INDEX:
                a = np.asarray(a) + 1
            if isinstance(a, (bool, np.bool_)) or (isinstance(b, (bool, np.bool_))):
                if bool(a) != bool(b):
                    self.fail.append(f'{where}: {a} vs {b}')
                return
            self.num(a, b, where, rtol)


def _strings(b):
    v = np.ravel(np.asarray(b, dtype=object))
    return v.size > 0 and all(isinstance(x, str) for x in v)


# ------------------------------------------------------------------ simulated
def sim_input():
    d = load_case(INPUT[0])
    sc = d['scale']
    X = d['eeg_i16'].astype(float) * sc['eeg']
    sig = {k: d[f'{k}_i16'].astype(float) * sc[k] for k in ('resp', 'ecg', 'ppg')}
    locs = [{'labels': lab, 'theta': float(th), 'radius': float(r)}
            for lab, th, r in zip(d['labels'], np.atleast_1d(d['theta']), np.atleast_1d(d['radius']))]
    return d, X, sig, locs


def run_sim(case):
    """The case's chain as brainbeats_process runs it, in Python."""
    d, X, sig, locs = sim_input()
    o = case['opts']
    fs = float(d['fs'])
    X = X.copy()
    if o['gaps']:
        X[:, 100 * int(fs):100 * int(fs) + 50] = np.nan
        X[:, 200 * int(fs):200 * int(fs) + 3 * int(fs)] = np.nan
    is_ppg = o['heart'] == 'ppg'
    beats = np.asarray(d['beats'], int)
    onsets = np.asarray(d['onsets'], int)
    if is_ppg:                                           # the pulses are the heartbeats
        beats = onsets = onsets[onsets < X.shape[1] - fs]
    NN_t, NN = beats[1:] / fs, np.diff(beats) / fs
    synthetic = np.zeros(NN.size, bool)
    synthetic[np.atleast_1d(np.asarray(o['synthetic'], int)) - 1] = True
    resp_src = [o['resp']] if isinstance(o['resp'], str) else list(o['resp'])
    vascular = [o['vascular']] if isinstance(o['vascular'], str) else list(np.atleast_1d(o['vascular']))
    vascular = [v for v in vascular if isinstance(v, str)]
    ppg = None
    if 'ppg' in resp_src or vascular:
        ppg = {'onsets': onsets, 'raw': sig['ppg'], 'sig': sig['ppg'],
               'window': (-0.02, 0.05) if is_ppg else (0.04, 0.5)}
    resp = []
    for s in resp_src:
        if s == 'channel':
            resp.append({'source': 'channel', 'signal': sig['resp']})
        elif s == 'ecg':
            w = int(round(0.06 * fs))
            e = sig['ecg']
            resp.append({'source': 'ecg', 't': beats / fs, 'amp': np.array([e[b] - e[b:b + w + 1].min() for b in beats])})
        elif s == 'ppg':
            resp += [{'source': 'ppg_riiv'}, {'source': 'ppg_riav'}]
    so = case['sopt']
    regions = so['regions']
    if isinstance(regions, np.ndarray):                  # {name, {labels}; ...}
        regions = [(str(regions[k, 0]), list(np.atleast_1d(regions[k, 1]))) for k in range(regions.shape[0])]
    sopt = {'grid': so['grid'], 'fs_out': so['fs_out'], 'bands': so['bands'], 'band_names': list(so['band_names']),
            'regions': regions, 'cfa': so['cfa'], 'cfa_window': tuple(so['cfa_window']), 'ppg': ppg,
            'vascular': vascular}
    S, Xc = get_coupling_series(X, fs, locs, beats, NN_t, NN, resp, sopt, broadband=True)
    co = case['copt']
    out = compute_coupling(S, {'window': co['window'], 'maxlag': co['maxlag'], 'nboot': co['nboot']})
    if 'channel' in resp_src:
        cr = {'signal': sig['resp']}
    elif S['resp'] is not None:
        cr = {'series': S['resp'], 't': S['t'], 'names': S['resp_source'].split('+')}
    else:
        cr = {}
    mo = case['mopt']
    mopt = {'regions': S['regions'], 'bands': mo['bands'], 'band_names': list(mo['band_names']),
            'nnull': mo['nnull'], 'seglen': mo['seglen'], 'synthetic': synthetic,
            'ecg': sig['ecg'] if not is_ppg else None}
    out['comod'] = compute_comod(Xc, fs, NN_t, NN, cr, mopt)
    out['warnings'] = out['warnings'] + out['comod']['warnings']
    L, chk, _, R = coupling_links(out, S)
    lines = report_coupling(out, S, False)
    return S, out, L, chk, R, lines


def compare_sim(path, skip_boot=False):
    case = load_case(path)
    S, out, L, chk, R, lines = run_sim(case)
    D = Diff()
    mS = case['S']
    for k in ('t', 'grid', 'fs_out', 'eeg', 'heart', 'resp', 'resp_source', 'vasc', 'vasc_names', 'regions',
              'band_names', 'cfa'):
        D.tree(S[k], mS[k], f'S.{k}')
    mc = case['coupling']
    skip = {'comod', 'opt', 'series'}
    if skip_boot:                                  # bootstrap with another random stream
        skip |= {'table', 'spectra'}
    for k, v in mc.items():
        if k not in skip:
            D.tree(out[k], v, f'coupling.{k}')
    C = mc['comod']
    for k, v in C.items():
        if k != 'chanlocs':
            D.tree(out['comod'][k], v, f'comod.{k}')
    if not skip_boot:
        D.tree(L, case['links'], 'links')
        D.tree(R, case['resp_links'], 'resp_links')
        D.tree([x for c in chk for x in c], list(np.ravel(case['checks'])), 'checks')
        D.tree(lines, list(np.atleast_1d(case['report'])), 'report')
    return D, case, out


@pytest.mark.skipif(not (INPUT and SIM), reason='no coupling reference files')
@pytest.mark.parametrize('path', [f for f in SIM if f.stem != 'sim_boot_zig'], ids=lambda f: f.stem)
def test_sim_matches_matlab(path):
    D = compare_sim(path)[0]
    assert not D.fail, '\n'.join(D.fail[:30])


@pytest.mark.skipif(not (INPUT and any(f.stem == 'sim_boot_zig' for f in SIM)), reason='no sim_boot_zig')
def test_bootstrap_statistically():
    """MATLAB's default stream (ziggurat): deterministic outputs equal, the
    bootstrap p-values and null medians within their Monte Carlo error."""
    path = next(f for f in SIM if f.stem == 'sim_boot_zig')
    D, case, out = compare_sim(path, skip_boot=True)
    assert not D.fail, '\n'.join(D.fail[:30])
    mt = case['coupling']['table']
    py = out['table']
    assert [r['measure'] for r in py] == list(mt['measure'])
    nb = case['copt']['nboot']
    pm, pp = np.asarray(mt['p'], float), np.array([r['p'] for r in py])
    boot = np.array([r['measure'] == 'GC' and r['model'] == 'conditional' and r['freq'] != 'all' or
                     (r['measure'] == 'GC' and r['model'] == 'conditional' and r['freq'] == 'all') for r in py])
    ok = boot & np.isfinite(pm)
    se = np.sqrt(np.maximum(pm[ok] * (1 - pm[ok]), 1 / nb) / nb)
    assert np.all(np.abs(pp[ok] - pm[ok]) < 5 * se + 2 / nb)
    vm, vp = np.asarray(mt['value'], float), np.array([r['value'] for r in py])
    np.testing.assert_allclose(vp, vm, rtol=1e-6, atol=1e-9 * np.nanmax(np.abs(vm)))


# ------------------------------------------------------------------ engine
@pytest.mark.skipif(not ENGINE, reason='no engine.mat')
def test_engine_matches_matlab():
    R = load_case(ENGINE[0])
    D = Diff()
    X, U = R['X'], np.atleast_2d(R['U'])
    pB, pA, crit = var_order(X, 6)
    D.tree({'pB': pB, 'pA': pA, 'crit': crit}, {'pB': R['pB'], 'pA': R['pA'], 'crit': R['crit']}, 'var_order')
    pB, pA, crit = var_order(X, 6, U, 8, 30)
    D.tree({'pB': pB, 'pA': pA, 'crit': crit}, {'pB': R['pBu'], 'pA': R['pAu'], 'crit': R['critu']}, 'var_order_u')
    A, V, info = var_fit(X, 2)
    D.tree({'A': A, 'V': V}, {'A': R['A'], 'V': R['V']}, 'var_fit')
    D.tree(info['nObs'], R['info']['nObs'], 'var_fit.nObs')
    Au, Vu, infou = var_fit(X, crit['P'], None, U, crit['qx'])
    D.tree({'A': Au, 'V': Vu}, {'A': R['Au'], 'V': R['Vu']}, 'var_fit_u')
    F, f, chk = var_ssgc(A, V, 1, 0, [2, 3], 64)
    D.tree({'F': F, 'f': f}, {'F': R['F'], 'f': R['f']}, 'var_ssgc')
    F, f, _ = var_ssgc(A, V, 1, 0, [], 64)
    D.tree({'F': F, 'f': f}, {'F': R['Fp'], 'f': R['fp']}, 'var_ssgc_pair')
    F, f, _ = var_ssgc(A, V, [1, 3], [0, 2], [], 64)
    D.tree({'F': F, 'f': f}, {'F': R['Fm'], 'f': R['fm']}, 'var_ssgc_multi')
    D.tree(var_spectral(Au, Vu, 64), R['sp'], 'var_spectral')
    assert not D.fail, '\n'.join(D.fail[:30])


# ------------------------------------------------------------------ sample recording
def _sample(case):
    from pathlib import Path
    pop_loadset = pytest.importorskip('eegprep').pop_loadset
    up = Path(__file__).resolve().parents[2]
    for f in (up / 'BrainBeats' / 'sample_data' / 'dataset.set', up / 'BrainBeats-bhi' / 'sample_data' / 'dataset.set'):
        if f.exists():
            break
    else:
        pytest.skip('sample_data/dataset.set not found')
    args = list(np.atleast_1d(case['args']))
    kw = dict(zip(args[::2], args[1::2]))
    return pop_loadset(str(f)), kw, {k: v for k, v in kw.items() if k.startswith('coupling_')}


# A lag is the phase slope of the coherency over a band, unwrapped: where two
# neighbouring frequencies are pi apart (the coherency near 0 at one of them),
# 1e-6 decides the unwrap. On sample_ecg, 1 of 504 channel lags (2.89207 -
# -0.24952 = 3.14159 rad, |C| = 0.007): allowed once per array.
LAG_UNWRAP = {k: 1 for k in ('band.lag', 'band.lag_lo', 'band.lag_hi', 'band.coh_lag', 'band.coh_lag_lo',
                             'band.coh_lag_hi', 'chan.lag')}


def _compare_coupling(out, mc):
    D = Diff(LAG_UNWRAP)
    for k in ('t', 'eeg', 'heart', 'resp', 'resp_source', 'regions', 'cfa'):
        D.tree(out['series'][k], mc['series'][k], f'series.{k}')
    for k, v in mc.items():
        if k not in ('comod', 'opt', 'series'):
            D.tree(out[k], v, f'coupling.{k}')
    for k, v in mc.get('comod', {}).items():
        D.tree(out['comod'][k], v, f'comod.{k}')
    return D


@pytest.mark.skipif(not SAMPLE, reason='no sample coupling references (full set only)')
@pytest.mark.parametrize('path', SAMPLE, ids=lambda f: f.stem)
def test_sample_matches_matlab(path):
    """brainbeats_process 'coupling' on the sample recording: run_coupling from
    MATLAB's heartbeats and ECG-derived respiration (the heart pipeline is
    compared by the heart parity tests)."""
    from brainbeats.run_coupling import run_coupling
    case = load_case(path)
    EEG, kw, opts = _sample(case)
    mc, pre = case['coupling'], case['preprocessings']
    fs = float(EEG['srate'])
    labels = [c['labels'] for c in EEG['chanlocs']]
    data = np.asarray(EEG['data'], float)
    keep = [i for i, lab in enumerate(labels) if lab.upper() not in ('ECG', 'PPG')]
    NN, NN_t = np.asarray(pre['NN'], float), np.asarray(pre['NN_times'], float)
    syn = np.asarray(pre['interpolated_heartbeats'], bool)
    beats = np.round(NN_t * fs).astype(int)[~syn]          # the real beats closing each interval
    S = mc['series']
    resp = [{'source': 'ecg', 't': S['t'], 'amp': S['resp']}]  # the QRS amplitudes, at the beats
    out = run_coupling(data[keep], fs, beats, NN_t, NN, [EEG['chanlocs'][i] for i in keep], resp,
                       ecg=data[labels.index('ECG')], synthetic=syn, verbose=False, **opts)
    D = _compare_coupling(out, mc)
    assert not D.fail, '\n'.join(D.fail[:30])


@pytest.mark.skipif(not SAMPLE, reason='no sample coupling references (full set only)')
def test_sample_pop_run_coupling():
    """pop_run_coupling end to end, when the heart pipeline of the MATLAB checkout
    finds the same beats (as since the merge of the brain-heart branch
    into main)."""
    path = next(f for f in SAMPLE if f.stem == 'sample_ecg') if any(f.stem == 'sample_ecg' for f in SAMPLE) else SAMPLE[0]
    case = load_case(path)
    EEG, kw, opts = _sample(case)
    out = pop_run_coupling(EEG, heart_signal=kw['heart_signal'], heart_channels=['ECG'], verbose=False, **opts)
    pre = case['preprocessings']
    nn = np.asarray(EEG['brainbeats']['preprocessings']['NN'], float)
    if nn.size != np.size(pre['NN']) or np.abs(nn - pre['NN']).max() > 1e-9:
        pytest.skip('the MATLAB checkout finds other heartbeats (its get_RR / clean_rr differ from main)')
    D = _compare_coupling(out, case['coupling'])
    assert not D.fail, '\n'.join(D.fail[:30])


# ------------------------------------------------------------------ dataset entry
@pytest.mark.skipif(not INPUT, reason='no input_sim.mat')
def test_pop_run_coupling_runs():
    """pop_run_coupling on the simulated recording as an EEGLAB dataset: channels
    picked by label (respiration, ECG; the PPG left aside), beats found, the
    outputs named as in MATLAB."""
    d, X, sig, locs = sim_input()
    data = np.vstack([X, sig['resp'], sig['ecg'], sig['ppg']])
    locs = locs + [{'labels': lab} for lab in ('RESP', 'ECG', 'PPG')]
    EEG = {'data': data, 'srate': float(d['fs']), 'chanlocs': locs, 'nbchan': data.shape[0],
           'pnts': data.shape[1], 'event': []}
    C = pop_run_coupling(EEG, heart_signal='ecg', heart_channels=['ECG'], coupling_nboot=0,
                         coupling_comod_nnull=20, verbose=False)
    assert C is EEG['brainbeats']['coupling']
    assert C['series']['resp_source'] == 'channel'
    assert [r['name'] for r in C['series']['regions']] == ['frontal', 'central', 'temporal', 'posterior']
    assert abs(np.isfinite(C['series']['heart']).sum() - np.size(d['beats'])) < 15
    assert C['comod']['cond_names'] == ['resp', 'breath_amp', 'breath_rate'] and 'ecg_ref' in C['comod']
    assert C['report'][0].startswith('Data: ')
    with pytest.raises(ValueError, match='needs an ECG'):
        pop_run_coupling(EEG, heart_signal='ppg', heart_channels=['PPG'], coupling_resp='ecg', verbose=False)


# ------------------------------------------------------------------ coupling from a PPG
def _sim_dataset(names=('ECG', 'PPG')):
    """The simulated recording as an EEGLAB dataset (single precision, as in MATLAB)."""
    d, X, sig, locs = sim_input()
    data = np.vstack([X] + [sig[n.lower()] for n in names]).astype(np.float32)
    return d, {'data': data, 'srate': float(d['fs']), 'chanlocs': locs + [{'labels': n} for n in names],
               'nbchan': data.shape[0], 'pnts': data.shape[1], 'event': []}


def _ppg_kw(case):
    a = list(np.atleast_1d(case['args']))
    kw = dict(zip(a[::2], a[1::2]))
    return {k: v for k, v in kw.items() if k.startswith(('coupling_', 'ppg_'))}


def _compare_ppg(EEG, case):
    """pop_run_coupling against brainbeats_process, from the raw PPG."""
    out = pop_run_coupling(EEG, heart_signal='ppg', heart_channels=['PPG'], verbose=False, **_ppg_kw(case))
    pre, ref = EEG['brainbeats']['preprocessings'], case['preprocessings']
    np.testing.assert_allclose(pre['NN'], ref['NN'], rtol=0, atol=1e-9)
    assert ('ppg_transit' in pre) == ('ppg_transit' in ref)
    if 'ppg_transit' in ref:
        assert pre['ppg_transit']['median'] == pytest.approx(ref['ppg_transit']['median'], abs=1e-9)
        assert pre['ppg_transit']['method'] == ref['ppg_transit']['method']
    D = _compare_coupling(out, case['coupling'])
    assert not D.fail, '\n'.join(D.fail[:30])


@pytest.mark.skipif(not (INPUT and POP), reason='no pop_* coupling references')
@pytest.mark.parametrize('path', POP, ids=lambda f: f.stem)
def test_ppg_matches_matlab(path):
    """End to end from the PPG: upslopes or onsets, shifted back by the default or
    the measured pulse arrival time or not, with the PPG-derived respiration."""
    _compare_ppg(_sim_dataset()[1], load_case(path))


@pytest.mark.skipif(not SAMPLE_PPG, reason='no sample_ppg reference (full set only)')
def test_sample_ppg_matches_matlab():
    case = load_case(SAMPLE_PPG[0])
    _compare_ppg(_sample(case)[0], case)


@pytest.mark.skipif(not INPUT, reason='no input_sim.mat')
@pytest.mark.filterwarnings('ignore::UserWarning')
def test_ppg_beat_grid_on_the_heartbeats():
    """The PPG's beat grid sits on the heartbeats once shifted by the measured
    delay, about that delay late without the shift; the PPG-derived respiration
    is found either way (a window that did not move with the beats lost it)."""
    kw = dict(heart_signal='ppg', heart_channels=['PPG'], coupling_nboot=0, coupling_comod=False,
              coupling_regions='all', verbose=False)
    late, resp = {}, {}
    for mode in ('upslope', 'valleys'):
        for transit in ('auto', 'off'):
            d, EEG = _sim_dataset()
            S = pop_run_coupling(EEG, ppg_detect_mode=mode, ppg_transit=transit, **kw)['series']
            true = np.asarray(d['beats'], float) / float(d['fs'])
            late[mode, transit] = np.median([x - true[np.argmin(np.abs(true - x))] for x in S['t']])
            assert S['resp_source'] == 'ppg_riiv+ppg_riav'
            assert np.isfinite(S['resp']).mean() > 0.95
            np.testing.assert_allclose(S['cfa']['window'], (-0.6, 0.6) if transit == 'off' else (-0.3, 0.7))
            resp[mode, transit] = S['resp']
    for mode in ('upslope', 'valleys'):
        assert abs(late[mode, 'auto']) < 0.02 and late[mode, 'off'] > 0.1
        k = np.isfinite(resp[mode, 'auto']).all(axis=0) & np.isfinite(resp[mode, 'off']).all(axis=0)
        np.testing.assert_allclose(resp[mode, 'auto'][:, k], resp[mode, 'off'][:, k], rtol=1e-12)


@pytest.mark.skipif(not INPUT, reason='no input_sim.mat')
def test_ppg_transit_refused():
    EEG = _sim_dataset(('PPG',))[1]
    with pytest.raises(ValueError, match='No ECG channel'):
        pop_run_coupling(EEG, heart_signal='ppg', ppg_transit='auto', verbose=False)
    with pytest.raises(ValueError, match="only applies to 'heart_signal' 'ppg'"):
        pop_run_coupling(_sim_dataset()[1], heart_signal='ecg', ppg_transit='default', verbose=False)
