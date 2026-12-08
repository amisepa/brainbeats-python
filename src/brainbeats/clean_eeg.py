"""clean_eeg - First step of BrainBeats' EEG cleaning: filters, average
reference and bad channels, with eegprep.

Python port of the step 0 of functions/clean_eeg.m (main, v1.7), which
brainbeats_process runs before the HEP and the EEG features:
  - high-pass at params['highpass'] (default 0.5 Hz for 'hep', 1 Hz otherwise)
    and low-pass at params['lowpass'] (30 Hz for 'hep', 40 Hz otherwise):
    eegprep's pop_eegfiltnew (FIR, zero-phase; minimum-phase with
    params['filttype'] 'causal');
  - average reference with 30 channels or more (params['ref'] 'average', or
    'csd', whose surface Laplacian run_hep applies later), keeping the rank:
    the implicit online reference counts as a zero channel in the average
    (apply_car.m); fewer channels keep their reference, with a warning;
  - bad channels: flat lines (clean_flatlines, params['flatline'] s) and
    channels poorly predicted by their neighbors (clean_channels:
    params['corrThresh'] 0.65, line noise 15 SD, params['maxBad'] 0.33,
    100 RANSAC samples), removed (not interpolated, as for the HEP in
    MATLAB);
  - band-stop at params['linenoise'] +/- 3 Hz if it is below the low-pass.
Not ported: the reference to infinity (REST; the average is used, with a
warning), the location-free clean_channels_nolocs, GEDAI, and the second step
of clean_eeg.m for the EEG features (ASR, ICA and ICLabel; run_hep has its own,
on the epochs). Not compared with MATLAB channel for channel: eegprep's RANSAC
draws differ from EEGLAB's.

Copyright (C) Cedric Cannard, 2023 (MATLAB); Python port 2026.
"""
from __future__ import annotations

import warnings

import numpy as np

__all__ = ['clean_eeg_continuous', 'average_reference']


def _out(r):
    return r[0] if isinstance(r, tuple) else r


def average_reference(X):
    """Common average reference that keeps the rank (apply_car.m): the
    average includes the implicit online reference as a zero channel.
    X: channels x samples."""
    X = np.asarray(X, float)
    return X - X.sum(axis=0, keepdims=True) / (X.shape[0] + 1)


def clean_eeg_continuous(EEG, params=None, verbose=True):
    """Filters, average reference and bad channels of a continuous EEG
    dataset (dict, EEG channels only), as clean_eeg.m step 0. Returns
    (EEG, removed channel labels)."""
    import eegprep
    p = dict(params or {})
    hep = str(p.get('analysis', 'hep')).lower() == 'hep'
    hp = p.get('highpass') if p.get('highpass') is not None else (0.5 if hep else 1.0)
    lp = p.get('lowpass') if p.get('lowpass') is not None else (30.0 if hep else 40.0)
    causal = str(p.get('filttype', 'noncausal')).lower() == 'causal'
    fs = float(EEG['srate'])
    E = _out(eegprep.pop_eegfiltnew(dict(EEG), locutoff=float(hp), minphase=causal))
    E = _out(eegprep.pop_eegfiltnew(E, hicutoff=float(lp), minphase=causal))

    ref = str(p.get('ref', 'average')).lower()
    if ref != 'off':
        n = np.asarray(E['data']).shape[0]
        if n < 30:
            warnings.warn(f'Fewer than 30 EEG channels ({n}): the data are not re-referenced (average, '
                          'infinity and surface Laplacian need a dense, even coverage of the head) and keep '
                          'the reference they were recorded with.')
        else:
            if ref == 'infinity':
                warnings.warn('The reference to infinity (REST) is not ported: average reference instead.')
            if verbose:
                print('Re-referencing EEG data to average.')
            E['data'] = average_reference(E['data'])
            E['ref'] = 'average'

    labels = [str(c['labels']) for c in np.asarray(E['chanlocs'], dtype=object).ravel()]
    E = _out(eegprep.clean_flatlines(E, float(p.get('flatline', 5))))
    try:
        E = _out(eegprep.clean_channels(E, corr_threshold=float(p.get('corrThresh', 0.65)),
                                        noise_threshold=15.0,
                                        max_broken_time=float(p.get('maxBad', 0.33)), num_samples=100))
    except Exception as exc:                       # no usable channel locations
        warnings.warn(f'Bad channels not detected (clean_channels failed: {exc}); the location-free '
                      'method of MATLAB is not ported.')
    kept = {str(c['labels']) for c in np.asarray(E['chanlocs'], dtype=object).ravel()}
    removed = [lab for lab in labels if lab not in kept]
    if verbose:
        print('Bad EEG channels removed from data: ' + (' '.join(removed) if removed else 'none'))

    ln = p.get('linenoise') or 0
    if ln and ln < lp and ln + 3 < fs / 2:
        E = _out(eegprep.pop_eegfiltnew(E, locutoff=ln - 3, hicutoff=ln + 3, revfilt=1,
                                        filtorder=2 * int(round(fs))))
    return E, removed
