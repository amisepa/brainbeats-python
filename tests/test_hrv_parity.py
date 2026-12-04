"""Parity of get_hrv_features with MATLAB main (v1.7) on real NN series.

The reference files (tests/matlab/export_heart_reference.m, see
heart_reference.py) hold, for each case, the NN series given to MATLAB's
get_hrv_features (clean_adaptive.nn / nn_t) and its outputs for each
spectrum option: fields hrv_<spec> / hrv_<spec>_norm (the HRV struct),
<field>_params (params after the call) and <field>_err (MATLAB's error
message, when it failed). The input params are rebuilt as the exporter
built them: hrv_frequency on, hrv_time and hrv_nonlinear only for
'LombScargle' without hrv_norm. The spectrum option and hrv_norm of each
field are read from its _params (in files exported before 2026-12-03 the
field names collided: 'hrv_LombScargle_norm' was written for LombScargle with
hrv_norm, then overwritten by LombScargle_norm without; the exporter now
names hrv_norm fields hrv_<spec>_hrvnorm).

Python gets MATLAB's NN, so differences come from the port only. Scalar
features (rounded by MATLAB) must be identical; the exported spectra
(pwr, pwr_freqs) and ttlpwr within rtol 1e-9.

Every part present is tested (sample, ds003838, mitdb); tests are skipped
when the reference files are missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from functions.get_hrv_features import get_hrv_features  # noqa: E402
from heart_reference import case_files, load_case, vec  # noqa: E402

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

PARTS = ('sample', 'ds003838', 'mitdb')
CASES = [(part, p) for part in PARTS for p in case_files(part)]

RTOL = 1e-9
SCALAR_FREQ = ('ulf', 'vlf', 'lf', 'hf', 'lfhf')
PARAM_KEYS = ('hrv_spec', 'hrv_norm', 'hrv_overlap', 'hrv_band_freqs', 'hrv_band_names',
              'entropy_m', 'entropy_r', 'entropy_tau', 'entropy_n', 'ascent_version',
              'prsa_thresh')

# MATLAB errors that are bugs of get_hrv_features.m with an obvious intended
# result; Python computes that result. Fixed in MATLAB since 47d6583: only
# references exported before then hold this error.
KNOWN_MATLAB_BUGS = {
    # prsa_capacity: with a single PRSA anchor, NN(anchor + (-2:1)) was a
    # column, its mean over dim 1 a scalar, and X(3) failed
    'Index exceeds the number of array elements. Index must not exceed 1.': 'prsa_one_anchor',
}


def _hrv_fields(case):
    return sorted(k for k in case if k.startswith('hrv_')
                  and not k.endswith('_params') and not k.endswith('_err'))


def _input_params(spec, norm):
    full = spec == 'LombScargle' and not norm
    return {'hrv_time': full, 'hrv_frequency': True, 'hrv_nonlinear': full,
            'hrv_spec': spec, 'hrv_norm': norm}


def _same_scalar(a, b):
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or a == b


def _close(a, b, rtol=RTOL):
    a, b = vec(a), vec(b)
    if a.shape != b.shape:
        return False, f'shape {a.shape} vs {b.shape}'
    if a.size == 0:
        return True, ''
    nan = np.isnan(a) | np.isnan(b)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False, 'NaN pattern'
    a, b = a[~nan], b[~nan]
    if a.size == 0:
        return True, ''
    err = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
    return bool(np.all(err <= rtol)), f'max rel diff {err.max():.3g}'


def compare_hrv(py, ml, py_params, ml_params):
    """Mismatches between a Python and a MATLAB HRV output (list of str)."""
    bad = []
    if set(py) != set(ml):
        bad.append(f'domains {sorted(py)} vs {sorted(ml)}')
    if 'time' in ml:
        for k in ('SDNN', 'RMSSD', 'pNN50'):
            if not _same_scalar(py['time'][k], ml['time'][k]):
                bad.append(f'time.{k}: {py["time"][k]!r} vs {ml["time"][k]!r}')
    if 'frequency' in ml:
        pf, mf = py['frequency'], ml['frequency']
        # references exported before 2026-12-03 have no heart rhythm coherence
        # (its own parity test: test_coherence_parity.py)
        pkeys = set(pf) - ({'coherence'} if 'coherence' not in mf else set())
        if pkeys != set(mf):
            bad.append(f'frequency fields {sorted(pf)} vs {sorted(mf)}')
        if 'coherence' in mf:
            pc, mc = pf['coherence'], mf['coherence']
            for k in ('score', 'ratio', 'freq'):
                if not _same_scalar(pc[k], mc[k]):
                    bad.append(f'frequency.coherence.{k}: {pc[k]!r} vs {mc[k]!r}')
            for k in ('scores', 'ratios', 'freqs'):
                if np.size(mc[k]):
                    ok, msg = _close(pc[k], mc[k])
                    if not ok:
                        bad.append(f'frequency.coherence.{k}: {msg}')
        for k in SCALAR_FREQ:
            if k in mf and k in pf and not _same_scalar(pf[k], mf[k]):
                bad.append(f'frequency.{k}: {pf[k]!r} vs {mf[k]!r}')
        for k in ('ttlpwr', 'pwr', 'pwr_freqs'):
            if k in mf and k in pf:
                ok, msg = _close(pf[k], mf[k])
                if not ok:
                    bad.append(f'frequency.{k}: {msg}')
        if not np.array_equal(np.asarray(pf['bands']), np.asarray(mf['bands'])):
            bad.append('frequency.bands')
    if 'nonlinear' in ml:
        pn, mn = py['nonlinear'], ml['nonlinear']
        for k in ('SD1', 'SD2', 'SD1SD2'):
            if not _same_scalar(pn['Poincare'][k], mn['Poincare'][k]):
                bad.append(f'nonlinear.Poincare.{k}: {pn["Poincare"][k]!r} vs '
                           f'{mn["Poincare"][k]!r}')
        for k in ('FE', 'FD', 'PRSA_AC', 'PRSA_DC'):
            if not _same_scalar(pn[k], mn[k]):
                bad.append(f'nonlinear.{k}: {pn[k]!r} vs {mn[k]!r}')
    for k in PARAM_KEYS:
        if k not in ml_params:
            continue
        a, b = py_params.get(k), ml_params[k]
        if isinstance(b, str) or isinstance(a, str):
            same = str(a) == str(b)
        elif k == 'hrv_band_names':
            same = [str(s) for s in np.atleast_1d(b)] == list(a)
        else:
            same = np.array_equal(np.asarray(a, float), np.asarray(b, float))
        if not same:
            bad.append(f'params.{k}: {a!r} vs {b!r}')
    return bad


def _nn(case):
    ca = case.get('clean_adaptive')
    if not isinstance(ca, dict) or vec(ca['nn']).size == 0:
        return None
    return vec(ca['nn']), vec(ca['nn_t'])


@pytest.mark.parametrize('part,path', CASES, ids=[f'{p}/{f.stem}' for p, f in CASES])
def test_hrv_features_match_matlab(part, path):
    """Every HRV output of the case equal to MATLAB's; where MATLAB failed,
    a known MATLAB bug (Python returns the intended result) or Python fails
    too."""
    case = load_case(path)
    nn = _nn(case)
    fields = _hrv_fields(case)
    errs = {k[:-4]: str(v) for k, v in case.items()
            if k.startswith('hrv_') and k.endswith('_err')}
    if nn is None or not (fields or errs):
        pytest.skip('no NN series or no HRV reference in this case')
    bad = []
    for fld in fields:
        mlp = case[f'{fld}_params']
        spec, norm = str(mlp['hrv_spec']), bool(mlp['hrv_norm'])
        py, pyp = get_hrv_features(nn[0], nn[1], _input_params(spec, norm))
        bad += [f'{fld}: {m}' for m in compare_hrv(py, case[fld], pyp, mlp)]
    for fld, msg in errs.items():
        bad += _check_matlab_error(nn, fld, msg)
    assert not bad, '\n'.join(bad)


def _check_matlab_error(nn, fld, msg):
    """Mismatches for a run where MATLAB failed (list of str)."""
    # spec and hrv_norm of the failing run from the field name, as the
    # exporter names it ('_hrvnorm' suffix = hrv_norm)
    norm = fld.endswith('_hrvnorm')
    spec = fld[4:-len('_hrvnorm')] if norm else fld[4:]
    params = _input_params(spec, norm)
    bug = KNOWN_MATLAB_BUGS.get(msg)
    if bug is None:
        try:
            get_hrv_features(nn[0], nn[1], params)
        except Exception:
            return []
        return [f'{fld}: MATLAB failed ({msg}), Python did not']
    # prsa_one_anchor: exactly one valid PRSA anchor (AC or DC), and Python
    # returns its capacity
    NN = nn[0]
    drr = NN[1:] / NN[:-1]
    ac = np.flatnonzero((drr > 1 - 0.2 - 0.0001) & (drr <= .9999)) + 1
    dc = np.flatnonzero((drr > 1) & (drr <= 1.2)) + 1
    n_ok = [int(np.sum((a >= 2) & (a <= NN.size - 2))) for a in (ac, dc)]
    if 1 not in n_ok:
        return [f'{fld}: {msg} without a single PRSA anchor ({n_ok})']
    hrv, _ = get_hrv_features(NN, nn[1], params)
    caps = [hrv['nonlinear']['PRSA_AC'], hrv['nonlinear']['PRSA_DC']]
    if not all(np.isfinite(c) for c, k in zip(caps, n_ok) if k == 1):
        return [f'{fld}: PRSA capacity of the single anchor not computed ({caps})']
    return []


def test_matlab_round_and_colon_examples():
    """MATLAB R2026a outputs that numpy's rounding and arange do not give."""
    from functions.mlmath import colon, round_dec, round_sig
    # round(x, n): a scaled value within one ulp below the half rounds away
    for x, n, ml in [(-19766.649999999998, 1, -19766.7), (-40766.049999999996, 1, -40766.1),
                     (-8297.649999999998, 1, -8297.6), (-49988.44999999999, 1, -49988.4)]:
        assert round_dec(x, n) == ml, (x, n)
    for x, ml in [(2.5885000000000003e-06, 2.589e-06), (9.489500000000001e-06, 9.49e-06),
                  (7.363748750851089e-07, 7.364e-07), (0.0009911499999999999, 0.0009912)]:
        assert round_sig(x, 4) == ml, x
    # a:d:b: a + k*d, then last - k*d, middle point a + (last - a)/2
    for (a, d, b), size, mid, last, second, before_last in [
            ((0.04, 1 / 512, 0.4), 185, 0.2196875, 0.399375, 0.041953125, 0.397421875),
            ((0.15, 1 / (4 * 96.7), 0.4), 97, 0.2740951396070321, 0.39819027921406414,
             0.15258531540847983, 0.3956049638055843),
            ((47.40307600824748, 1 / 7, 386.37526811570615), 2373, 216.8316474368189,
             386.2602188653903, 47.54593315110463, 386.11736172253313)]:
        v = colon(a, d, b)
        assert v.size == size
        assert (v[(size - 1) // 2], v[-1], v[1], v[-2]) == (mid, last, second, before_last)


def test_prsa_single_anchor_is_that_anchor():
    """One anchor: the capacity of its own segment (as MATLAB since 47d6583)."""
    NN = np.array([0.80, 0.82, 0.84, 0.80, 0.80])    # one DC anchor (2), one AC (3)
    hrv, _ = get_hrv_features(NN, np.cumsum(NN), {'hrv_nonlinear': True})
    assert hrv['nonlinear']['PRSA_DC'] == round(1000 * (0.84 + 0.80 - 0.82 - 0.80) / 4, 2)
    assert hrv['nonlinear']['PRSA_AC'] == round(1000 * (0.80 + 0.80 - 0.84 - 0.82) / 4, 2)
