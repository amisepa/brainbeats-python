"""Load the MATLAB reference outputs of the heart pipeline.

Written by tests/matlab/export_heart_reference.m (one .mat per case) with the
MATLAB functions of the main checkout. The files are not in the repository
(participant data, ~16 MB for the sample cases): set BB_PARITY_DIR, or they are
looked for in ../BrainBeats-validation/python_parity next to this worktree.
Tests that need them are skipped when they are missing, unless
BB_PARITY_REQUIRE is set (to anything but 0): then a missing part is an error.

Layout: <root>/<part>/<case>.mat, part in {'sample', 'ds003838', 'mitdb',
'e2e', 'coherence'}.
Sample indices in the files are 1-based (MATLAB); the Python port uses 0-based.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import scipy.io as sio

_DEFAULT = Path(__file__).resolve().parents[3] / 'BrainBeats-validation' / 'python_parity'
REF_ROOT = Path(os.environ.get('BB_PARITY_DIR', _DEFAULT))
REQUIRE = os.environ.get('BB_PARITY_REQUIRE', '0') not in ('', '0')


def case_files(part: str = 'sample') -> list[Path]:
    """Reference files of one part, sorted by name ([] when absent; an error
    when absent and BB_PARITY_REQUIRE is set)."""
    d = REF_ROOT / part
    files = sorted(d.glob('*.mat')) if d.is_dir() else []
    if REQUIRE and not files:
        raise FileNotFoundError(f'BB_PARITY_REQUIRE is set and {d} holds no reference file')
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
