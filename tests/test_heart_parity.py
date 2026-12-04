"""Parity of the Python heart functions with MATLAB main: get_rr (ECG and PPG),
clean_rr (each ectopic rule) and rr_alternation, on the reference cases of
tests/matlab/export_heart_reference.m (sample data and synthetic variants,
ds003838 ECG and PPG, MIT-BIH). Skipped when the reference files are absent.

Each stage gets MATLAB's inputs (clean_rr gets MATLAB's RR, not Python's), so
a difference points at the stage that made it.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions.get_rr import get_rr                  # noqa: E402
from functions.clean_rr import clean_rr               # noqa: E402
from functions.rr_alternation import rr_alternation   # noqa: E402
from tests.heart_reference import case_files, load_case, vec, opts_of  # noqa: E402

CASES = [f for part in ('sample', 'ds003838', 'mitdb') for f in case_files(part)]
if not CASES:
    pytest.skip('no MATLAB heart reference files (see tests/heart_reference.py)',
                allow_module_level=True)
IDS = [f'{f.parent.name}/{f.stem}' for f in CASES]


def _params(c):
    p = dict(opts_of(c))
    p['fs'] = float(c['fs'])
    p['heart_signal'] = c['kind']
    return p


def _times_ms(c):
    return np.arange(vec(c['x']).size) / float(c['fs']) * 1000.0


@pytest.mark.parametrize('path', CASES, ids=IDS)
def test_get_rr(path, capsys):
    c = load_case(path)
    x = vec(c['x'])
    if _err(c):
        with pytest.raises(ValueError) as e:
            get_rr(x, _times_ms(c), _params(c))
        assert str(e.value) == _err(c)
        return
    rr, rr_t, peaks, sig, _, pol, hr = get_rr(x, _times_ms(c), _params(c))
    sig_m = vec(c['sig'])
    assert np.allclose(sig, sig_m, rtol=0, atol=1e-9 * np.max(np.abs(sig_m))), \
        f'filtered signal: max diff {np.max(np.abs(sig - sig_m)):.3g}'
    np.testing.assert_array_equal(peaks + 1, vec(c['peaks']).astype(int))
    np.testing.assert_allclose(rr_t, vec(c['RR_t']), rtol=0, atol=1e-9)
    np.testing.assert_allclose(rr, vec(c['RR']), rtol=0, atol=1e-9)
    np.testing.assert_allclose(hr, vec(c['HR']), rtol=1e-9)
    assert np.isclose(pol, float(c['polarity']), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize('path', CASES, ids=IDS)
def test_clean_rr(path, capsys):
    c = load_case(path)
    if _err(c) or 'clean_adaptive' not in c:
        pytest.skip('no beats in MATLAB')
    rr, rr_t, peaks = vec(c['RR']), vec(c['RR_t']), vec(c['peaks']).astype(int) - 1
    sig, fs = vec(c['sig']), float(c['fs'])
    sig_t = np.arange(sig.size) / fs
    for rule in ('adaptive', 'ratio', 'none'):
        out = clean_rr(rr_t, rr, sig[peaks], peaks, interpolate_missing=True, ecg_signal=sig,
                       sig_t=sig_t, fs=fs, ectopic_rule=rule, verbose=False)
        _same_nn(out, c[f'clean_{rule}'], rule)
    out = clean_rr(rr_t, rr, None, peaks, verbose=False)
    _same_nn(out, c['clean_nosig'], 'no signal')


def _same_nn(out, ref, what):
    nn, nn_t, npk, bad, interp = out
    np.testing.assert_allclose(nn, vec(ref['nn']), rtol=0, atol=1e-12, err_msg=what)
    np.testing.assert_allclose(nn_t, vec(ref['nn_t']), rtol=0, atol=1e-12, err_msg=what)
    np.testing.assert_array_equal(npk + 1, vec(ref['npeaks']), err_msg=what)
    np.testing.assert_array_equal(bad, vec(ref['idx_bad']).astype(bool), err_msg=what)
    np.testing.assert_array_equal(interp, vec(ref['idx_interp']).astype(bool), err_msg=what)


@pytest.mark.parametrize('path', CASES, ids=IDS)
def test_rr_alternation(path):
    c = load_case(path)
    if _err(c) or 'clean_adaptive' not in c:
        pytest.skip('no beats in MATLAB')
    f = rr_alternation(vec(c['clean_adaptive']['nn']))
    ref = float(c['rr_alternation'])
    assert (np.isnan(f) and np.isnan(ref)) or abs(f - ref) < 1e-12


def _err(c):
    """MATLAB's get_RR error message ('' when it ran)."""
    e = c.get('err', '')
    return e if isinstance(e, str) else ''


# --- end to end: the heart block of brainbeats_process (features mode) -------
E2E = case_files('e2e')


@pytest.mark.skipif(not E2E, reason='no e2e reference files')
@pytest.mark.parametrize('path', E2E, ids=[f.stem for f in E2E])
def test_process_heart(path, capsys):
    from functions.run_features import run_features
    c = load_case(path)
    args = list(c['args'])
    opts = {args[i]: args[i + 1] for i in range(0, len(args), 2)}
    params = {'heart_signal': opts['heart_signal']}
    if 'ectopic_rule' in opts:
        params['ectopic_rule'] = opts['ectopic_rule']
    data = np.atleast_2d(np.asarray(c['data'], float))
    labels = [str(s) for s in np.atleast_1d(c['labels'])]
    hp = {k: c['params'][k] for k in ('hrv_time', 'hrv_frequency', 'hrv_nonlinear',
                                      'hrv_spec', 'hrv_norm', 'hrv_overlap')}
    hp = {k: (bool(v) if k in ('hrv_time', 'hrv_frequency', 'hrv_nonlinear', 'hrv_norm') else v)
          for k, v in hp.items()}
    F, _ = run_features(ECG=data, params={**params, **hp, 'fs': float(c['fs']),
                                          'heart_channels': labels})
    pre, ref = F['heart'], c['pre']
    assert pre['heart_channel_used'] == ref['heart_channel_used']
    np.testing.assert_allclose(pre['NN'], vec(ref['NN']), rtol=0, atol=1e-12)
    np.testing.assert_allclose(pre['NN_times'], vec(ref['NN_times']), rtol=0, atol=1e-12)
    for k in ('bad_heartbeats', 'interpolated_heartbeats'):
        np.testing.assert_array_equal(pre[k], vec(ref[k]).astype(bool), err_msg=k)
    for k in ('abnormal_heartbeats_percent', 'heart_SQI_mean', 'heart_SQI_badportion',
              'rr_alternation'):
        assert abs(pre[k] - float(ref[k])) < 1e-9, k
    if 'rpeak_qa' in ref:
        for k, v in ref['rpeak_qa'].items():
            if isinstance(v, str):
                assert pre['rpeak_qa'][k] == v, k
            else:
                assert np.isclose(pre['rpeak_qa'][k], float(v), rtol=1e-9, equal_nan=True), k
    # HRV features, with the parameters brainbeats_process used, and the heart rate
    _same_tree(F['HRV'], c['hrv'], 'HRV')


def _same_tree(a, b, where):
    """Nested dicts of features equal to MATLAB's (scalars exactly, after
    MATLAB's rounding; arrays to 1e-9 relative)."""
    if isinstance(b, dict):
        assert isinstance(a, dict), where
        for k in b:
            assert k in a, f'{where}.{k} missing'
            _same_tree(a[k], b[k], f'{where}.{k}')
    elif isinstance(b, str):
        assert a == b, where
    elif np.ndim(b) == 0:
        assert (np.isnan(float(b)) and np.isnan(float(a))) or float(a) == float(b), \
            f'{where}: {a} vs {b}'
    else:
        np.testing.assert_allclose(np.asarray(a, float).ravel(), vec(b), rtol=1e-9,
                                   atol=0, err_msg=where)
