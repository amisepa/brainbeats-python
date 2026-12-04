"""Parity of the Python signal-quality functions with MATLAB main: get_sqi_ecg
(with get_rwave3), get_sqi_ppg and rpeak_qa, on the reference cases of
tests/matlab/export_heart_reference.m (sample data and variants, ds003838 ECG
and PPG, MIT-BIH). Skipped when the reference files are absent.

Each function gets MATLAB's inputs: the raw signal (ECG SQI) or get_RR's
filtered signal (PPG SQI, rpeak_qa) and get_RR's beats (minus 1, 0-based), so
a difference comes from the port only. MATLAB is deterministic here and the
outputs match exactly (labels, SQI scores) or to rounding (rpeak_qa
correlations, ~1e-15).
"""
import io
import contextlib
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions.get_sqi_ecg import get_sqi_ecg                  # noqa: E402
from functions.get_sqi_ppg import get_sqi_ppg, _pla, _colon    # noqa: E402
from functions.rpeak_qa import rpeak_qa                         # noqa: E402
from tests.heart_reference import case_files, load_case, vec   # noqa: E402

CASES = [f for part in ('sample', 'ds003838', 'mitdb') for f in case_files(part)]
IDS = [f'{f.parent.name}/{f.stem}' for f in CASES]
RTOL = 1e-9
QA_FIELDS = ('NBeats', 'MedCorr', 'FracLowCorr', 'FracLowAmp', 'RRlag1', 'MedRR')


def _need_cases():
    if not CASES:
        pytest.skip('no MATLAB heart reference files (see tests/heart_reference.py)')


def _scored(c, kind):
    """MATLAB ran the SQI on this case (get_RR found beats)."""
    if c['kind'] != kind:
        pytest.skip(f'not a {kind.upper()} case')
    err = c.get('err')
    if isinstance(err, str) and err:
        pytest.skip('get_RR failed in MATLAB')
    if 'sqi' not in c and 'sqi_err' not in c:
        pytest.skip('fewer than 3 beats: no SQI in MATLAB')


def _close(a, b, what):
    a = np.atleast_1d(np.asarray(a, float))
    b = np.atleast_1d(np.asarray(b, float))
    assert a.shape == b.shape, f'{what}: {a.shape} vs {b.shape}'
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f'{what}: NaN')
    ok = ~np.isnan(a)
    np.testing.assert_allclose(a[ok], b[ok], rtol=RTOL, atol=0, err_msg=what)


@pytest.mark.parametrize('path', CASES, ids=IDS)
def test_get_sqi_ecg(path):
    _need_cases()
    c = load_case(path)
    _scored(c, 'ecg')
    x, fs = vec(c['x']), float(c['fs'])
    peaks = vec(c['peaks']) - 1
    with contextlib.redirect_stdout(io.StringIO()):
        if 'sqi_err' in c:
            # MATLAB errored on this case (e.g. an ECG with no finite sample)
            with pytest.raises(ValueError):
                get_sqi_ecg(peaks, x, fs)
            return
        sqi, t_sqi = get_sqi_ecg(peaks, x, fs)
    _close(sqi, vec(c['sqi']['sqi']), 'sqi')
    _close(t_sqi, vec(c['sqi']['t_sqi']), 't_sqi')


@pytest.mark.parametrize('path', CASES, ids=IDS)
def test_rpeak_qa(path):
    _need_cases()
    c = load_case(path)
    _scored(c, 'ecg')
    if 'rpeak_qa' not in c:
        pytest.skip('not run in MATLAB (SQI error)')
    qa = rpeak_qa(vec(c['sig']), vec(c['peaks']) - 1, float(c['fs']))
    ref = c['rpeak_qa']
    assert qa['flag'] == ref['flag']
    for k in QA_FIELDS:
        _close(qa[k], ref[k], k)


@pytest.mark.parametrize('path', CASES, ids=IDS)
def test_get_sqi_ppg(path):
    _need_cases()
    c = load_case(path)
    _scored(c, 'ppg')
    sig, fs = vec(c['sig']), float(c['fs'])
    peaks = vec(c['peaks']) - 1
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if 'sqi_err' in c:
            with pytest.raises(ValueError):
                get_sqi_ppg(peaks, sig, fs)
            return
        sqi, sqi_mu, annot = get_sqi_ppg(peaks, sig, fs)
    ref = c['sqi']
    assert len(annot) == peaks.size
    assert ''.join(annot) == str(ref['annot'])
    _close(sqi, vec(ref['sqi']), 'sqi')
    _close(sqi_mu, vec(ref['sqi_mu']), 'sqi_mu')


# --------------------------------------------------------------------------
# Helpers that do not need the reference files
# --------------------------------------------------------------------------

def _pla_loop(x, s=1, th=1):
    """PLA.m line by line (the reference for the vectorised _pla)."""
    x = list(x)
    n = len(x)
    s1 = s
    pla = [1]
    i = 1
    while i < n:
        i_plus_s = n if i + s1 >= n else i + s1
        interrupt = 0
        while interrupt == 0:
            j = i + 1
            while j <= i_plus_s:
                distance = x[i_plus_s - 1] - x[i - 1]
                dcur = x[j - 1] - x[i - 1] - (distance * (j - i) / (i_plus_s - i))
                if abs(dcur) > th:
                    s1 = j - i
                    i_plus_s = i + s1
                    j = i + 1
                    interrupt = 1
                    continue
                j += 1
            if interrupt == 1:
                pla.append(j - 1)
                i = j - 2
                s1 = s
            else:
                if i_plus_s >= n:
                    break
                i_plus_s = n if i_plus_s + s1 >= n else i_plus_s + s1
        i += 1
    pla.append(n)
    return np.asarray(pla)


def test_pla_matches_loop():
    rng = np.random.default_rng(0)
    for trial in range(120):
        n = int(rng.integers(2, 600))
        t = np.linspace(0, rng.uniform(1, 6) * np.pi, n)
        x = [np.sin(t) + 0.05 * rng.standard_normal(n),
             np.cumsum(rng.standard_normal(n)),
             np.round(np.sin(t) * 20) / 20,
             np.exp(-((t - 2) ** 2))][trial % 4]
        x = (x - x.min()) / (x.max() - x.min()) * 100
        s = 1 if trial % 5 else int(rng.integers(2, 5))
        np.testing.assert_array_equal(_pla(x, s, 1), _pla_loop(x, s, 1))


def test_colon_matlab_semantics():
    # end point snaps to b within 2*eps*max(|a|,|b|); counts as MATLAB
    assert _colon(0, 0.1, 0.3).size == 4 and _colon(0, 0.1, 0.3)[-1] == 0.3
    assert _colon(1, 0.2, 3).size == 11 and _colon(1, 0.2, 3)[-1] == 3
    assert _colon(1, np.inf, 5).tolist() == [1.0]
    assert _colon(5, 1, 1).size == 0 and _colon(1, 0, 5).size == 0
    assert np.isnan(_colon(1, np.nan, 5)).all()
    np.testing.assert_array_equal(_colon(1, 2, 6), [1, 3, 5])
