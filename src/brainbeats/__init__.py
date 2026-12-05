"""
brainbeats -- Python port of BrainBeats, the EEGLAB plugin for joint analysis of
EEG and cardiovascular signals (ECG, PPG). Alpha.

Checked against MATLAB (identical results on the parity references: BrainBeats'
sample recording, 64 ds003838 ECG and PPG recordings, 48 MIT-BIH records; see
tests/): the heart and HRV side.

    analyze_heart      ECG/PPG array in -> beats, SQI, NN intervals, HRV features
                       (time, frequency with heart rhythm coherence, nonlinear)
    get_rr             beats of an ECG (Pan-Tompkins) or PPG (pulse onsets)
    clean_rr           NN series: limits, ectopic beats (Lipponen & Tarvainen), gaps
    rr_alternation     share of short-long alternating beats
    get_sqi_ecg        ECG signal quality (bSQI: agreement with get_rwave3, 10-s windows)
    get_sqi_ppg        PPG signal quality per beat (Li & Clifford templates)
    rpeak_qa           R-peak QA report (beats on the wrong wave)
    process_heart      the heart block of brainbeats_process (best channel kept)
    get_hrv_features   time, frequency (with heart rhythm coherence), nonlinear
    get_hrv_coherence  heart rhythm coherence (HeartMath coherence score and ratio)
    run_features       features mode driver (HRV from a heart signal, NN or beat times)

Experimental (behind the MATLAB plugin, not checked against it; they issue an
ExperimentalWarning): heartbeat-evoked potentials (run_hep, needs eegprep:
pip install brainbeats[hep], Python >= 3.12) and the EEG features
(get_eeg_features), with their helpers (csd_transform, estimate_pat,
estimate_pat_eeg, remove_heart_regression, compute_hep_tf, resting_iaf, ...).

One module per MATLAB function (same names, snake_case). Sample indices are
0-based; times in s unless named otherwise.
"""
from __future__ import annotations

__version__ = '0.1.0'

from .heart import analyze_heart, HeartResult  # noqa: E401
from ._experimental import ExperimentalWarning  # noqa: E401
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
