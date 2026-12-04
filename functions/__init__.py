"""
brainbeats-py -- Python port of the BrainBeats EEGLAB plugin, HEP/HRSP/HRPC mode.

This package is an eegprep extension: it adds the BrainBeats heart analyses
(heartbeat-evoked potentials, heartbeat-related spectral perturbation and
heartbeat-evoked phase coupling) to the Python EEGLAB (eegprep, sccn).

Layout mirrors the MATLAB plugin:

    functions/          one module per MATLAB function (same names, snake_case)
    tests/              parity and unit tests against the MATLAB reference output

Heart signal (ported from main, v1.7 in development; parity with MATLAB on the
sample data, 64 ds003838 ECG and PPG recordings and 48 MIT-BIH records in
tests/test_heart_parity.py and tests/test_sqi_parity.py):
    get_rr         beats of an ECG (Pan-Tompkins) or PPG (pulse onsets)
    clean_rr       NN series: limits, ectopic beats (Lipponen & Tarvainen), gaps
    rr_alternation share of short-long alternating beats
    get_sqi_ecg    ECG signal quality (bSQI: agreement with get_rwave3, 10-s windows)
    get_sqi_ppg    PPG signal quality per beat (Li & Clifford templates)
    rpeak_qa       R-peak QA report (beats on the wrong wave)
    process_heart  the heart block of brainbeats_process (best channel kept)

HRV (parity in tests/test_hrv_parity.py and tests/test_coherence_parity.py):
    get_hrv_features   time, frequency (with heart rhythm coherence), nonlinear
    get_hrv_coherence  heart rhythm coherence (HeartMath coherence score and ratio)
"""
from __future__ import annotations

__version__ = '0.1.0'
from .csd_transform import csd_transform_data, csd_matrix, get_gh  # noqa: E401
from .estimate_pat import estimate_pat  # noqa: E401
from .estimate_pat_eeg import estimate_pat_eeg  # noqa: E401
from .remove_heart_regression import remove_heart_regression, cfa_amplitude  # noqa: E401
from .compute_fe import compute_fe  # noqa: E401
from .fractal_volatility import fractal_volatility  # noqa: E401
from .resample_NN import resample_NN  # noqa: E401
from .compute_psd import compute_psd, nextpow2  # noqa: E401
from .resting_iaf import resting_iaf, get_freqBounds, findF1, findF2  # noqa: E401
from .compute_asymmetry import compute_asymmetry  # noqa: E401
from .get_hrv_features import get_hrv_features  # noqa: E401
from .get_eeg_features import get_eeg_features  # noqa: E401
from .extract_features import extract_features  # noqa: E401
from .run_features import run_features, pop_run_features  # noqa: E401
from .get_rr import get_rr  # noqa: E401
from .clean_rr import clean_rr  # noqa: E401
from .rr_alternation import rr_alternation  # noqa: E401
from .process_heart import process_heart  # noqa: E401
from .get_rwave3 import get_rwave3  # noqa: E401
from .get_sqi_ecg import get_sqi_ecg  # noqa: E401
from .get_sqi_ppg import get_sqi_ppg  # noqa: E401
from .rpeak_qa import rpeak_qa  # noqa: E401
from .get_hrv_coherence import get_hrv_coherence  # noqa: E401
from .bb_fuzzy_fractal import bb_fuzzy_fractal  # noqa: E401
