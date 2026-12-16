"""
brainbeats -- Python port of BrainBeats, the EEGLAB plugin for joint analysis of
EEG and cardiovascular signals (ECG, PPG). Alpha.

Checked against MATLAB (identical results on the parity references: BrainBeats'
sample recording, 64 ds003838 ECG and PPG recordings, 48 MIT-BIH records; see
tests/).

Heart and HRV:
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

Real time (brainbeats.stream: plain NumPy/SciPy, causal; tests/test_stream.py,
tests/validate_stream.py):
    HeartStream        ECG chunks (or R-R intervals) in -> beats ~0.4 s after each
                       R peak, NN intervals, heart rhythm coherence every 5 s
    QRSDetector, NNCleaner, CoherenceTracker   its three steps

EEG features (tests/test_eeg_parity.py):
    get_eeg_features   time, frequency (bb_compute_psd, resting_iaf, asymmetry), nonlinear

Heartbeat-evoked potentials (tests/test_hep_parity.py; 0-based samples and heartbeats):
    run_hep            HEP epochs, QRS map, prestim values, HRSP, HRPC, surrogates
    compute_hep_tf     HRSP, HRPC and the surrogate heartbeat control (MATLAB's random draws)
    cfa_map            QRS map of the cardiac field artifact and its stability
    pop_run_hep        brainbeats_process 'hep' on an EEGLAB dataset (heart channels
                       in it): process_heart, then run_hep

Brain-heart coupling (tests/test_coupling_parity.py, test_comod.py,
test_coupling_engine.py; 0-based samples, channels and variables):
    pop_run_coupling   brainbeats_process 'coupling' on an EEGLAB dataset (heart
                       channels, respiration, PPG in it)
    run_coupling       the same from arrays (EEG, heartbeats, respiration)
    get_coupling_series  EEG band power per region, heart period, respiration, PPG
    compute_coupling   Granger causality (state space, F-tests, bootstrap), transfer
                       entropy, time-reversed GC, per window and over the recording
    compute_comod      comodulation coherence of EEG envelopes with the heart period,
                       partial given respiration, lags, circular-shift null
    coupling_links, report_coupling   the links sorted into classes, the checks, and
                       the report in sentences (no figure)
    var_fit, var_order, var_ssgc, var_spectral, var_sim, var_design   VAR engine
    comod_envelopes, comod_segments, comod_stats   steps of compute_comod
    view_coupling      interactive view (the MATLAB plugin's page): coherence, partial
                       coherence, total and direct Granger, transfer entropy, respiration

Figures (brainbeats.plots, matplotlib: pip install brainbeats[plot]): the MATLAB
plugin's heartbeat, HEP, QRS-map, IC, spectrum, scalp-map and coherence figures.
Sample data: fetch_sample (BrainBeats' sample recordings, for the tutorial).

run_hep needs eegprep (pip install brainbeats[hep], Python >= 3.12) for the EEG
cleaning (clean_eeg), ICA and ICLabel at the IC level, keep_heart and saving.
Not checked against MATLAB: clean_eeg (the ICA differs), and the v1.6 ports
remove_heart_regression and estimate_pat_eeg.

One module per MATLAB function (same names, snake_case). Sample indices are
0-based; times in s unless named otherwise.
"""
from __future__ import annotations

__version__ = '0.2.1'

from .heart import analyze_heart, HeartResult  # noqa: E401
from .csd_transform import csd_transform_data, csd_matrix, get_gh  # noqa: E401
from .estimate_pat import estimate_pat  # noqa: E401
from .estimate_pat_eeg import estimate_pat_eeg  # noqa: E401
from .default_pat import default_pat  # noqa: E401
from .remove_heart_regression import remove_heart_regression  # noqa: E401
from .cfa import cfa_map, cfa_amplitude, cfa_report  # noqa: E401
from .compute_hep_tf import compute_hep_tf  # noqa: E401
from .run_hep import run_hep, pop_run_hep  # noqa: E401
from .datasets import fetch_sample  # noqa: E401
from .clean_eeg import clean_eeg_continuous  # noqa: E401
from .mlrand import RandStream  # noqa: E401
from .resample_NN import resample_NN  # noqa: E401
from .bb_compute_psd import bb_compute_psd  # noqa: E401
from .mlmath import nextpow2  # noqa: E401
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
from .var_model import var_design, var_fit, var_order, var_sim, var_spectral, var_ssgc  # noqa: E401
from .get_coupling_series import get_coupling_series  # noqa: E401
from .compute_coupling import compute_coupling  # noqa: E401
from .comod import comod_envelopes, comod_segments, comod_stats  # noqa: E401
from .compute_comod import compute_comod  # noqa: E401
from .coupling_links import coupling_links  # noqa: E401
from .report_coupling import report_coupling  # noqa: E401
from .run_coupling import run_coupling, pop_run_coupling  # noqa: E401
from .view_coupling import view_coupling  # noqa: E401
from .stream import HeartStream, QRSDetector, NNCleaner, CoherenceTracker  # noqa: E401
