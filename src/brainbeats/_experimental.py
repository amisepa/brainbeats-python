"""Warning for the parts of the Python port not yet checked against MATLAB."""
from __future__ import annotations

import warnings

__all__ = ['ExperimentalWarning', 'warn_experimental']


class ExperimentalWarning(UserWarning):
    """A BrainBeats Python function that is not yet checked against MATLAB."""


def warn_experimental(name: str) -> None:
    """Warn once per call site that `name` is experimental."""
    warnings.warn(f'brainbeats.{name} is experimental: the HEP and EEG side of the Python '
                  f'port is behind the MATLAB plugin and not checked against it. Use the '
                  f'MATLAB BrainBeats for results.', ExperimentalWarning, stacklevel=3)
