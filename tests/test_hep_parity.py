"""Parity of run_hep, compute_hep_tf and cfa_map with MATLAB main (v1.7).

References: tests/matlab/export_hep_reference.m writes <REF_ROOT>/hep/:
input_<rec>.mat (EEG channels of a sample recording, high-passed at 0.5 Hz,
cropped to 150 s, with its ECG, PPG and heartbeats), one .mat per run_HEP
case (clean_eeg off), tf_direct.mat (compute_hep_tf alone) and units.mat
(RandStream rand and randperm, linspace). Skipped when missing, unless
BB_PARITY_REQUIRE is set.

The whole output struct is compared, field by field (MATLAB's sample and
heartbeat indices minus 1). Tolerances:
- epochs, latencies, heartbeat selection, strings: equal;
- values from the same arithmetic in another order (FFT, sums): rtol 1e-9
  of each array's largest value;
- the time-frequency surrogate statistics: the nulls are single precision
  in MATLAB (float32 here), so a value rounded to the other float32
  neighbour moves z by ~1e-7: rtol 1e-5;
- counts of surrogates at or beyond a value (p_emp, p_tmax, p_tfce): a
  near-tie can fall the other way, so they may differ by one surrogate on
  at most 0.5% of the points.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from heart_reference import case_files, load_case
from brainbeats.compute_hep_tf import compute_hep_tf
from brainbeats.mlrand import RandStream
from brainbeats.mlspec import linspace
from brainbeats.run_hep import run_hep

FILES = case_files('hep')
CASES = [f for f in FILES if not f.stem.startswith(('input_', 'units', 'tf_'))]
TF_CASES = [f for f in FILES if f.stem.startswith('tf_')]
UNITS = [f for f in FILES if f.stem == 'units']
_INPUTS: dict = {}

RTOL = 1e-9
RTOL_F32 = 1e-5
INDEX_KEYS = {'beats', 'ic', 'removed_ics'}         # 1-based in MATLAB, 0-based here
COUNT_KEYS = {'p_emp', 'p_tmax', 'p_tfce'}
SKIP_KEYS = {'chanlocs'}


def _input(case):
    rec = case['input']
    if rec not in _INPUTS:
        path = next(f for f in FILES if f.stem == f'input_{rec}')
        _INPUTS[rec] = load_case(path)
    return _INPUTS[rec]


def _list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray):
        return list(x.ravel())
    return [x]


def _eeg(S, case):
    ev = [dict(e) for e in _list(case.get('event', S['event']))]
    for i, e in enumerate(ev):
        e['urevent'] = i + 1
    data = np.asarray(S['data'], float)
    E = {'data': data, 'srate': float(S['srate']), 'nbchan': data.shape[0], 'pnts': data.shape[1],
         'trials': 1, 'xmin': 0.0, 'xmax': (data.shape[1] - 1) / float(S['srate']),
         'chanlocs': [dict(c) for c in _list(S['chanlocs'])], 'event': ev, 'ref': S['ref'],
         'setname': S['rec']}
    if 'icaweights' in case:
        Wt = np.atleast_2d(case['icaweights'])
        E.update(icaweights=Wt, icasphere=np.eye(Wt.shape[1]), icawinv=np.linalg.pinv(Wt),
                 icachansind=np.arange(1, Wt.shape[1] + 1))
    return E


def _cardio(S, labels):
    rows = [np.asarray(S[l.lower()], float) for l in labels]
    return {'data': np.vstack(rows), 'srate': float(S['srate']), 'nbchan': len(rows),
            'pnts': rows[0].size, 'trials': 1, 'xmin': 0.0,
            'chanlocs': [{'labels': l} for l in labels], 'event': []}


def run_case(path):
    """The MATLAB case and run_hep's output on the same input."""
    c = load_case(path)
    S = _input(c)
    kind = c['kind']
    params = dict(c['opts'])
    for k in ('heart_channels', 'hep_roi'):
        if k in params:
            params[k] = [str(v) for v in _list(params[k])]
    beats = np.asarray(S[f'{kind}_beats'], float).ravel() - 1
    if 'nodetected' not in c['name']:
        params['detected_beats'] = np.asarray(S[f'{kind}_detected'], float).ravel() - 1
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        HEP = run_hep(_eeg(S, c), _cardio(S, params['heart_channels']), params, beats)
    return c, HEP


# ------------------------------------------------------------- comparison
def _num(x):
    if x is None:
        return np.zeros(0)
    a = np.asarray(x)
    if a.dtype == bool:
        a = a.astype(float)
    return np.squeeze(a.astype(float))


def _compare(py, ml, path, out, key=''):
    """Append to out the differences of py from the MATLAB value ml."""
    if key in SKIP_KEYS:
        return
    if isinstance(ml, dict):
        if not isinstance(py, dict):
            out.append(f'{path}: struct in MATLAB, {type(py).__name__} here')
            return
        for k, v in ml.items():
            if k not in py:
                out.append(f'{path}.{k}: missing')
                continue
            _compare(py[k], v, f'{path}.{k}', out, k)
        return
    if isinstance(ml, str):
        if str(py) != ml:
            out.append(f'{path}: {str(py)[:200]!r} vs MATLAB {ml[:200]!r}')
        return
    if isinstance(ml, list) or (isinstance(ml, np.ndarray) and ml.dtype == object):
        ml_l = _list(ml)
        py_l = _list(py)
        if ml_l and all(isinstance(v, dict) for v in ml_l):
            if len(py_l) != len(ml_l):
                out.append(f'{path}: {len(py_l)} elements vs MATLAB {len(ml_l)}')
                return
            for i, (p, m) in enumerate(zip(py_l, ml_l)):
                _compare(p, m, f'{path}[{i}]', out, key)
            return
        ml_l = ['' if isinstance(v, np.ndarray) and v.size == 0 else v for v in ml_l]   # MATLAB ''
        if ml_l and all(isinstance(v, str) for v in ml_l):
            py_s = [str(v) for v in py_l]
            if py_s != ml_l:
                if len(py_s) != len(ml_l):
                    out.append(f'{path}: {len(py_s)} strings vs MATLAB {len(ml_l)}')
                for i, (p, m) in enumerate(zip(py_s, ml_l)):
                    if p != m:
                        out.append(f'{path}[{i}]: {p[:300]!r}\n    vs MATLAB {m[:300]!r}')
            return
    m = _num(ml)
    try:
        p = _num(py)
    except (TypeError, ValueError):
        out.append(f'{path}: not numeric here ({type(py).__name__})')
        return
    if key in INDEX_KEYS:
        m = m - 1
    if p.size != m.size or (p.ndim and m.ndim and p.shape != m.shape and p.size > 1):
        out.append(f'{path}: shape {p.shape} vs MATLAB {m.shape}')
        return
    p, m = p.ravel(), m.ravel()
    if not np.array_equal(np.isnan(p), np.isnan(m)):
        out.append(f'{path}: NaN pattern differs ({int(np.isnan(p).sum())} vs {int(np.isnan(m).sum())})')
        return
    ok = ~np.isnan(m)
    if not ok.any():
        return
    f32 = 'surrogate' in path and any(s in path for s in ('.hrsp', '.hrpc'))
    if key in COUNT_KEYS:
        tol = m[ok].min() + 1e-12                    # one surrogate: 1/(n+1)
        bad = np.abs(p[ok] - m[ok]) > 1e-12
        if (np.abs(p[ok] - m[ok]) > tol).any() or bad.mean() > .005:
            out.append(f'{path}: {int(bad.sum())}/{bad.size} counts differ (max '
                       f'{np.abs(p[ok] - m[ok]).max():.3g})')
        return
    rtol = RTOL_F32 if f32 or key == 'iclabel' else RTOL      # ICLabel: float32 network
    if key in ('times', 'hep_times', 'xmin', 'xmax', 'hep_window', 'hep_beats', 'kept', 'total'):
        rtol = 0
    scale = np.max(np.abs(m[ok]))
    err = np.max(np.abs(p[ok] - m[ok]))
    if err > rtol * max(scale, 1e-300):
        i = int(np.argmax(np.abs(p[ok] - m[ok])))
        out.append(f'{path}: max abs error {err:.3g} (scale {scale:.3g}; {p[ok][i]!r} vs {m[ok][i]!r})')


def _report(diffs):
    assert not diffs, f'{len(diffs)} differences:\n' + '\n'.join(diffs[:60])


# ------------------------------------------------------------------- tests
@pytest.mark.parametrize('path', CASES, ids=[f.stem for f in CASES])
def test_run_hep(path):
    if 'ics' in path.stem:                                  # IC labels need ICLabel
        pytest.importorskip('eegprep', reason='the IC case needs ICLabel (the hep extra)')
    c, H = run_case(path)
    assert not np.size(c['err']), c['err']
    diffs = []
    _compare(H['times'], c['times'], 'times', diffs, 'times')
    _compare(H['xmin'], c['xmin'], 'xmin', diffs, 'xmin')
    _compare(H['xmax'], c['xmax'], 'xmax', diffs, 'xmax')
    _compare([e['beat'] for e in H['event']], np.asarray(c['beat']) - 1, 'beat', diffs, 'times')
    _compare([l['labels'] for l in H['chanlocs']], _list(c['labels']), 'labels', diffs)
    _compare(H['data'], c['data'], 'data', diffs, 'data')
    _compare(H['brainbeats'], c['bb'], 'bb', diffs)
    _report(diffs)


@pytest.mark.parametrize('path', TF_CASES, ids=[f.stem for f in TF_CASES])
def test_compute_hep_tf(path):
    c = load_case(path)
    assert not np.size(c['err']), c['err']
    o = dict(c['opts'])
    o['allBeats'] = np.asarray(o['allBeats'], float) - 1
    o['boundaries'] = np.asarray(o['boundaries'], float) - 1
    o['exclude'] = np.atleast_2d(o['exclude']) - 1
    o['prestim'] = dict(o['prestim'])
    o['prestim']['names'] = _list(o['prestim']['names'])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tf, surr = compute_hep_tf(np.atleast_2d(c['X']), float(c['fs']),
                                  np.asarray(c['beats'], float) - 1, c['win'], o)
    diffs = []
    _compare(tf, c['tf'], 'tf', diffs)
    _compare(surr, c['surr'], 'surrogate', diffs)
    _report(diffs)


@pytest.mark.skipif(not UNITS, reason='no units.mat')
def test_randstream_units():
    U = load_case(UNITS[0])
    seeds = np.atleast_1d(U['seeds']).astype(int)
    nk = np.atleast_2d(U['nk']).astype(int)
    perm = np.asarray(U['perm'], dtype=object).reshape(seeds.size, nk.shape[0])
    for i, s in enumerate(seeds):
        np.testing.assert_array_equal(RandStream(int(s)).rand(10), np.atleast_2d(U['rand'])[i])
        for j, (n, k) in enumerate(nk):
            rs = RandStream(int(s))
            got = rs.randperm(int(n), int(k))
            np.testing.assert_array_equal(np.atleast_1d(got), np.atleast_1d(perm[i, j]),
                                          err_msg=f'seed {s}, randperm({n}, {k})')
            assert rs.rand() == np.atleast_2d(U['next'])[i, j], f'seed {s}, after randperm({n}, {k})'
        rs = RandStream(int(s))
        np.testing.assert_array_equal(rs.randperm(37), np.atleast_1d(U['full'][i]))
        assert rs.rand() == np.atleast_1d(U['full_next'])[i]
    for (a, b, n), ref in zip([(-952, 1248, 551), (-300, 596, 225), (0, 123, 6), (-1, 1, 7),
                               (-0.3, 0.3, 4)], U['lin']):
        np.testing.assert_array_equal(linspace(a, b, n), np.atleast_1d(ref))


INPUTS = [f for f in FILES if f.stem == 'input_sample']


@pytest.mark.skipif(not INPUTS, reason='no input_sample.mat')
def test_run_hep_clean_eeg_runs():
    """clean_eeg with eegprep (bad epochs, extended Infomax, ICLabel, IC removal), the
    continuous data cleaned the same way, IC level and CSD: runs and gives finite,
    consistent outputs (not compared with MATLAB: the ICA differs)."""
    pytest.importorskip('eegprep')
    S = dict(load_case(INPUTS[0]))
    keep = [i for i, l in enumerate(_list(S['labels'])) if l in
            ('Fp1', 'Fp2', 'F3', 'F4', 'Fz', 'FC1', 'FC2', 'C3', 'C4', 'Cz', 'CP1', 'CP2', 'P3', 'P4',
             'Pz', 'O1', 'O2', 'T7', 'T8', 'FCz')]
    S['data'] = np.asarray(S['data'], float)[keep]
    S['chanlocs'] = [_list(S['chanlocs'])[i] for i in keep]
    c = {'event': S['event']}
    params = {'heart_signal': 'ecg', 'heart_channels': ['ECG'], 'clean_eeg': True,
              'hep_level': 'both', 'ref': 'csd', 'hep_surrogates': 2, 'hep_tf_freqs': [6, 9],
              'save': False, 'vis_outputs': False,
              'detected_beats': np.asarray(S['ecg_detected'], float) - 1}
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        H = run_hep(_eeg(S, c), _cardio(S, ['ECG']), params, np.asarray(S['ecg_beats'], float) - 1)
    pre = H['brainbeats']['preprocessings']
    n_tr = H['data'].shape[2]
    assert n_tr == pre['hep_beats']['kept'] > 100
    assert H['ref'] == 'csd-transform' and H['brainbeats']['prestim']['unit'] == 'uV/cm^2'
    assert np.isfinite(H['data']).all()
    assert np.isfinite(pre['cfa_before']) and np.isfinite(pre['cfa_after'])
    ics = H['brainbeats']['ics']
    assert np.shape(ics['iclabel'])[1] == 7
    n_rm = np.size(pre['removed_eeg_components'])
    assert ics['ic'].size == ics['maps'].shape[1] and ics['ic'].max() < ics['ic'].size + n_rm
    assert H['brainbeats']['hrsp']['power'].shape[0] == len(keep)
    assert np.isfinite(H['brainbeats']['surrogate']['hep']['z']).all()
