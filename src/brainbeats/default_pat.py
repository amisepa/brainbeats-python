"""default_pat - Default PPG pulse arrival time (PAT), to shift the PPG
beats back to the heartbeats for the HEP when no ECG was recorded
(run_hep's 'ppg_transit' 'default').

Python port of BrainBeats functions/default_pat.m. The defaults are the
medians of 64 resting recordings of OpenNeuro ds003838 (ECG and finger PPG;
R-peaks and PPG beats from get_rr, pairs from estimate_pat;
tests/validate_pat.py):
  'valleys' (pulse onsets, default): 113 ms (IQR 100-124 ms); within 40 ms
            of the recording's own PAT on 95% of the recordings
  'peaks'   (systolic peaks): 407 ms (IQR 384-423 ms); within 40 ms on 70%
The PAT changes with the sensor site (ear, wrist), age, blood pressure and
posture: when possible, measure it with an ECG on the same device and site.

Copyright (C) Cedric Cannard, 2026.
"""
from __future__ import annotations

__all__ = ['default_pat']


def default_pat(detect_mode='valleys'):
    """(pat in ms, info) for get_rr's ppg_detect_mode ('valleys' or 'peaks').
    info: median, method ('default'), fiducial, source, note (the warning
    text, without its reason)."""
    if str(detect_mode or 'valleys').lower() == 'peaks':
        pat, fiducial, fit = 407.0, 'systolic peaks', 'within 40 ms of their own value on 70% of them'
    else:
        pat, fiducial, fit = 113.0, 'pulse onsets', 'within 40 ms of their own value on 95% of them'
    source = (f'median of 64 resting recordings of OpenNeuro ds003838 (ECG and finger PPG, '
              f'{fiducial})')
    note = (f'the PPG beats are shifted back by a default pulse arrival time of {pat:.0f} ms '
            f'({source}; {fit}). It can be wrong for another sensor site, age group or '
            "condition: set 'ppg_transit' to the delay in ms if it was measured (e.g. with an "
            'ECG on the same device and sensor site).')
    return pat, {'median': pat, 'method': 'default', 'fiducial': fiducial, 'source': source,
                 'note': note}
