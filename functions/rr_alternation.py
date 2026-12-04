"""rr_alternation - Share of heartbeats in a short-long alternation.

Python port of BrainBeats functions/rr_alternation.m: the share of heartbeats
whose interval change reverses at the next heartbeat, both changes larger than
15% of the median of the 11 intervals around them (frequent ectopic beats,
atrial fibrillation), which clean_rr does not correct. MATLAB validation
(2026-11-06): 11-44% on the 15 MIT-BIH records with frequent ectopic beats,
AF or flutter, at most 4.5% on the other 29; at most 6.9% on 66 healthy
resting recordings (95th percentile 1.0%). BrainBeats warns above 10%.

Copyright (C) Cedric Cannard, 2026 (MATLAB); Python port 2026-12.
"""
from __future__ import annotations

import numpy as np

from .mlsignal import movmedian

__all__ = ['rr_alternation']


def rr_alternation(nn):
    """Share (0-1) of alternating heartbeats in NN intervals (s); NaN with
    fewer than 3 intervals."""
    nn = np.asarray(nn, float).ravel()
    if nn.size < 3:
        return np.nan
    d = np.diff(nn) / movmedian(nn, 11)[1:]
    return float(np.mean((np.sign(d[:-1]) != np.sign(d[1:])) &
                         (np.fmin(np.abs(d[:-1]), np.abs(d[1:])) > 0.15)))   # min skips NaN
