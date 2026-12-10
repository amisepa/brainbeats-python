"""PARAMS - parameter defaults mirroring getparams_cmd.m / run_checks.m.

One place for every default the MATLAB sets (run_checks.m fills fs, icamethod,
ref; clean_eeg.m fills highpass/lowpass/ref/ASR/ICA thresholds; run_HEP.m fills
the HEP window and ROI; compute_hep_tf.m the TF grid). Main v1.7: 'hep_baseline'
(regression correction), 'hep_surrogate_mode' and 'hep_surrogate_shift' were
removed; the surrogate seed is compute_hep_tf's default (1).
"""
from __future__ import annotations


class Params(dict):
    """Dict with attribute access; unknown keys are added by callers like params.x = v."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def default_params(**over):
    """Defaults matching the MATLAB command-line path with analysis='hep'.

    brainbeats_process(EEG, 'analysis','hep', 'heart_signal','ECG',
                       'heart_channels',{'ECG'}, ...) equivalents.
    Values that MATLAB fills in run_checks/clean_eeg placeholders are noted.
    For analysis='features', the HRV/EEG-feature defaults of getparams_cmd.m
    apply (all domains ON); pass analysis='features' to switch.
    """
    analysis = over.get('analysis', 'hep')
    features_on = (analysis == 'features')
    p = Params(
        analysis=analysis,
        heart_signal='ecg',          # 'ecg' | 'ppg' | 'rr' | 'off'
        heart_channels=['ECG'],      # labels of the heart channel(s)
        # --- clean_eeg (stage 0) ---
        clean_eeg=True,
        highpass=0.5 if analysis == 'hep' else 1,   # HEP keeps slow components; ICA 1-Hz copy
        lowpass=30 if analysis == 'hep' else 40,    # clean_eeg.m: 30 Hz for HEP, 40 Hz otherwise
        filttype='noncausal',        # 'noncausal' (zero-phase) | 'causal'
        ref='average',               # 'average' | 'off' | 'csd' | 'infinity'
        linenoise=0,                 # 0 = no notch; 50|60 adds a band-stop
        flatline=5, corrThresh=0.65, maxBad=0.33,  # channel cleaning
        # --- clean_eeg (stage 1) ---
        detectMethod='grubbs',       # bad epochs for HEP
        asr_cutoff=50,               # unused by HEP (find_badTrials instead)
        icamethod=2,                 # 1 picard | 2 infomax | 3 replicable infomax
        conf_thresh=0.75,            # ICLabel heart-probability removal threshold
        heart_removal='none',        # 'none' (MATLAB's default) | 'ica' | 'ecg_regression'
        ppg_transit='off',           # PPG only: 'off' | 'auto' | label | ms | 'default' | 'eeg'
        clean_method='asr_ica',      # 'asr_ica' | 'gedai' (gedai not ported yet)
        # --- run_HEP ---
        hep_window=(-300, 600),      # ms, or 'adaptive'
        hep_level='channels',        # 'channels' | 'ics' | 'both'
        hep_roi=['F1','F2','F3','F4','Fz','FC1','FC2','FC3','FC4','FCz',
                 'C1','C2','C3','C4','Cz'],
        hep_baseline_win=(-150, -50),  # ms: each heartbeat's exported baseline (prestim)
        hep_tf_freqs=(4, 30),
        hep_surrogates=0,            # 0 = none (random cardiac phases; >= 1000 for the HEP)
        hep_surr_stat='tmax',        # 'tmax' | 'tfce' | 'fdr' (statistic of the plots)
        hep_tf_power='induced',      # HRSP plotted: 'induced' | 'total' (both stored)
        hep_cfa=True,                # QRS map of the cardiac field artifact (cfa_map)
        keep_heart=False,
        # --- features mode (getparams_cmd.m defaults: all domains ON) ---
        hrv_time=features_on,
        hrv_frequency=features_on,
        hrv_nonlinear=features_on,
        hrv_norm=False,
        hrv_spec='LombScargle',        # (ms^2) | 'LombScargle_norm' | 'welch' | 'fft'
        hrv_overlap=0.25,
        eeg=(over.get('eeg', True)),
        eeg_time=features_on,
        eeg_frequency=features_on,
        eeg_nonlinear=features_on,
        eeg_frange=(1, 40),
        eeg_wintype='hamming',
        eeg_winlen=2,                  # s
        eeg_winoverlap=50,             # %
        eeg_freqbounds='conventional',  # 'conventional' | 'individualized'
        eeg_norm=1,                    # 0 uV^2/Hz, 1 dB, 2 relative power
        asy_norm=False,
        # --- run_checks ---
        fs=None,                     # filled from EEG.srate
        vis_cleaning=False,
        vis_outputs=False,
        save=True,
        hrv_features=features_on,
        eeg_features=features_on,
        parpool=False,
        gong=False,
    )
    p.update(over)
    return p