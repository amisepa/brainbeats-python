"""Parity of get_eeg_features (and the helpers it uses) with MATLAB main.

References: tests/matlab/export_eeg_reference.m writes <REF_ROOT>/eeg/*.mat
(get_eeg_features of main on EEG channels of the sample data, high-passed at
0.5 Hz, with several option sets) and units.mat (resample, rat). Skipped
when missing, unless BB_PARITY_REQUIRE is set.

Tolerances: values computed by the same arithmetic in a different order
(FFT, sums) agree to ~1e-13 relative; rtol 1e-9 leaves room for the
Savitzky-Golay and least-squares solves. Values MATLAB rounds (IAF, alpha
asymmetry, fuzzy entropy, fractal dimension: 3 decimals) must be equal.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from heart_reference import case_files, load_case, vec
from brainbeats.get_eeg_features import get_eeg_features
from brainbeats.mlspec import rat, resample

CASES = [f for f in case_files('eeg') if f.stem != 'units']
RTOL = 1e-9


def _chanlocs(case):
    loc = case['chanlocs']
    return [loc] if isinstance(loc, dict) else list(loc)


def _close(a, b, name, rtol=RTOL):
    a = np.atleast_1d(np.asarray(a, float)).ravel()
    b = np.atleast_1d(np.asarray(b, float)).ravel()
    assert a.shape == b.shape, f'{name}: shape {a.shape} vs MATLAB {b.shape}'
    assert np.array_equal(np.isnan(a), np.isnan(b)), f'{name}: NaN pattern differs'
    ok = ~np.isnan(a)
    scale = np.max(np.abs(b[ok])) if ok.any() else 0.0
    err = np.max(np.abs(a[ok] - b[ok])) if ok.any() else 0.0
    assert err <= rtol * max(scale, 1e-300), f'{name}: max abs error {err:.3g} (scale {scale:.3g})'


def run_case(path):
    """The MATLAB case and get_eeg_features' (features, params) on its input."""
    c = load_case(path)
    params = dict(c['opts'])
    params.update(fs=float(c['fs']), chanlocs=_chanlocs(c))
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return (c, *get_eeg_features(np.atleast_2d(c['data']), params))


@pytest.mark.parametrize('path', CASES, ids=[f.stem for f in CASES])
def test_eeg_features(path):
    c, F, P = run_case(path)
    R = c['features']
    assert not np.size(c['err']), c['err']
    if 'time' in R:
        for k in ('rms', 'var', 'skewness', 'kurtosis', 'iqr'):
            _close(F['time'][k], R['time'][k], f'time.{k}')
    if 'frequency' in R:
        Rf, Ff = R['frequency'], F['frequency']
        _close(Ff['freqs'], Rf['freqs'], 'freqs', 0)
        _close(Ff['bands'], np.atleast_2d(Rf['bands']), 'bands')
        _close(Ff['pwr'], Rf['pwr'], 'pwr')
        for k in ('delta', 'theta', 'alpha', 'beta', 'gamma'):
            _close(Ff[k], Rf[k], f'frequency.{k}')
        _close(Ff['IAF'], Rf['IAF'], 'IAF', 0)
        _close(Ff['IAF_mean'], Rf['IAF_mean'], 'IAF_mean', 0)
        if 'asymmetry' in Rf:
            _close(Ff['asymmetry'], Rf['asymmetry'], 'asymmetry', 0)
            assert list(Ff['asymmetry_pairs_labels']) == list(np.atleast_1d(Rf['asymmetry_pairs_labels']))
            _close(Ff['asymmetry_pairs_num'] + 1, np.atleast_2d(Rf['asymmetry_pairs_num']), 'pairs', 0)
        else:
            assert 'asymmetry' not in Ff
        for k, v in R['qeeg'].items():
            _close(F['qeeg'][k], v, f'qeeg.{k}')
    if 'nonlinear' in R:
        _close(F['nonlinear']['FE'], R['nonlinear']['FE'], 'FE', 0)
        _close(F['nonlinear']['FD'], R['nonlinear']['FD'], 'FD', 0)
    for k in ('eeg_frange', 'eeg_wintype', 'eeg_winlen', 'eeg_winoverlap', 'eeg_freqbounds',
              'eeg_norm', 'asy_norm'):
        if k in c['params']:
            a, b = P[k], c['params'][k]
            assert (a == b if isinstance(b, str) else np.allclose(a, b)), f'params.{k}: {a} vs {b}'


def test_units():
    files = case_files('eeg')
    u = [f for f in files if f.stem == 'units']
    if not u:
        pytest.skip('units.mat missing')
    R = load_case(u[0])
    for i, (p, q) in enumerate(np.atleast_2d(R['pq'])):
        for xk, yk in (('x', 'y'), ('x2', 'y2')):
            _close(resample(vec(R[xk]), p, q), R[yk][i], f'resample {p}/{q} {xk}', 1e-13)
    for fs, (pp, qq) in zip(vec(R['fs']), np.atleast_2d(R['rat'])):
        assert rat(90 / fs, 1e-4) == (pp, qq), fs
