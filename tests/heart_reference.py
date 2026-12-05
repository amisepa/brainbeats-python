"""Load the MATLAB reference outputs of the heart pipeline.

Written by tests/matlab/export_heart_reference.m (one .mat per case) with the
MATLAB functions of the BrainBeats main branch. The full set is not in the
repository (participant data from ds003838 and MIT-BIH, ~650 MB): set
BB_PARITY_DIR, or it is looked for in ../BrainBeats-validation/python_parity
next to this repository. Without it, the tests use the subset in
tests/data/parity, made from BrainBeats' own sample recording
(sample_data/dataset.set, public): the ECG and PPG cases of 'sample' and the
four 'e2e' cases. Tests whose files are missing are skipped, unless
BB_PARITY_REQUIRE is set (to anything but 0): then the full set is required and
a missing part is an error.

Layout: <root>/<part>/<case>.mat, part in {'sample', 'ds003838', 'mitdb',
'e2e', 'coherence'}.
Sample indices in the files are 1-based (MATLAB); the Python port uses 0-based.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import scipy.io as sio

_HERE = Path(__file__).resolve().parent
_DEFAULT = _HERE.parents[1] / 'BrainBeats-validation' / 'python_parity'
REF_ROOT = Path(os.environ.get('BB_PARITY_DIR', _DEFAULT))
BUNDLED = _HERE / 'data' / 'parity'
REQUIRE = os.environ.get('BB_PARITY_REQUIRE', '0') not in ('', '0')


def case_files(part: str = 'sample') -> list[Path]:
    """Reference files of one part, sorted by name: the full set when present,
    else the bundled subset ([] when neither; an error when the full set is
    absent and BB_PARITY_REQUIRE is set)."""
    d = REF_ROOT / part
    files = sorted(d.glob('*.mat')) if d.is_dir() else []
    if REQUIRE and not files:
        raise FileNotFoundError(f'BB_PARITY_REQUIRE is set and {d} holds no reference file')
    if not files and (BUNDLED / part).is_dir():
        files = sorted((BUNDLED / part).glob('*.mat'))
    return files


def load_case(path) -> dict:
    """One case as nested dicts (MATLAB structs) of numpy arrays/scalars."""
    d = sio.loadmat(str(path), squeeze_me=True, simplify_cells=True)
    return {k: v for k, v in d.items() if not k.startswith('__')}


def vec(x) -> np.ndarray:
    """1-D float array from a loaded field (scalars and empties included)."""
    return np.atleast_1d(np.asarray(x, dtype=float)).ravel()


def opts_of(case: dict) -> dict:
    """The get_RR options of a case ({} when none)."""
    o = case.get('opts', {})
    return o if isinstance(o, dict) else {}


def same_tree(a, b, where):
    """Nested dicts of features equal to MATLAB's (scalars exactly, after
    MATLAB's rounding; arrays to 1e-9 relative)."""
    if isinstance(b, dict):
        assert isinstance(a, dict), where
        for k in b:
            assert k in a, f'{where}.{k} missing'
            same_tree(a[k], b[k], f'{where}.{k}')
    elif isinstance(b, str):
        assert a == b, where
    elif np.ndim(b) == 0:
        assert (np.isnan(float(b)) and np.isnan(float(a))) or float(a) == float(b), \
            f'{where}: {a} vs {b}'
    else:
        np.testing.assert_allclose(np.asarray(a, float).ravel(), vec(b), rtol=1e-9,
                                   atol=0, err_msg=where)
