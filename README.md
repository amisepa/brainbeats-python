# BrainBeats for Python (alpha)

<p align="center" width="100%">
  <img width="30%" alt="BrainBeats logo"
       src="https://raw.githubusercontent.com/amisepa/BrainBeats/main/brainbeats_logo2.png">
</p>

`brainbeats` is the Python port of [BrainBeats](https://github.com/amisepa/BrainBeats), the
EEGLAB plugin to analyze EEG together with an ECG or PPG recorded at the same time, for
brain-heart research. It provides:

1. **Heartbeat-locked EEG**: heartbeat-evoked potentials (HEP), with their time-frequency
   power (HRSP) and phase consistency (HRPC), on channels or independent components, tested
   against surrogate heartbeats, with the heart's own electrical artifact measured.
2. **Heart rate variability (HRV) and EEG features** in the time, frequency and nonlinear
   domains, including heart rhythm coherence.
3. **Real time**: heartbeats, NN intervals and heart rhythm coherence from an ECG or R-R
   intervals streamed chunk by chunk (Python only).

**Status, version 0.3 (alpha).** The heart and HRV side gives the same results as the
MATLAB plugin on the parity references: BrainBeats' sample recording, 64 ECG and PPG
recordings of ds003838 and 48 MIT-BIH records (beats, signal quality, NN intervals, HRV
features, heart rhythm coherence). The EEG features and the HEP steps after the EEG cleaning
(epochs, QRS map, HRSP, HRPC, surrogate heartbeats with MATLAB's random draws) give the same
results on BrainBeats' sample recording and a ds003838 recording. The EEG cleaning is not the
same as MATLAB's: see [Good to know](#good-to-know). Brain-heart coupling (0.2) ports the plugin's (BrainBeats 1.7):
the same results on simulated recordings and, end to end, on the sample recording.

## Installation

Python 3.10 or later; needs NumPy and SciPy. Not on PyPI yet; from GitHub, with the optional
parts the tutorial uses:

```
pip install "brainbeats[hep,plot] @ git+https://github.com/amisepa/brainbeats-python"
```

- `hep`: eegprep and PyTorch, to load EEGLAB datasets and clean the EEG (filters, bad
  channels, ICA, ICLabel). Use Python 3.12: eegprep needs 3.12 or later, and its pyedflib
  has ready-made packages up to 3.12 only, so later versions compile it (a C compiler is
  needed; on macOS, the Xcode command-line tools).
- `plot`: matplotlib, for the figures (`brainbeats.plots`).
- `tables`: pandas, for the feature tables (`extract_features`).

The heart and HRV functions need neither (`pip install "brainbeats @ git+..."`), and work on
any array: see [Heart and HRV from an array](#heart-and-hrv-from-an-array).

## Quick tutorial

The sample data are those of the MATLAB plugin, downloaded once by `fetch_sample` (into
`~/brainbeats_data`, or the folder in the environment variable `BRAINBEATS_DATA`): 63-channel
EEG with ECG and PPG at rest, eyes open, from
[ds003838](https://nemar.org/dataexplorer/detail?dataset_id=ds003838), `sub-047_rest.set`
(5 min, a clear heartbeat-evoked response), and `sub-022_ses-2_meditation.set`, the ECG and
respiration of a meditator from [ds008836](https://openneuro.org/datasets/ds008836) (section
5). The figures below come from these commands (made by `docs/make_readme_figures.py`).

### 1. Load a dataset

```python
import eegprep
from brainbeats import (fetch_sample, pop_run_hep, pop_run_features, pop_run_coupling,
                        analyze_heart, plots)

EEG = eegprep.pop_loadset(fetch_sample('sub-047_rest.set'))   # an EEGLAB dataset (dict)
```

Any EEGLAB dataset works the same way: `eegprep.pop_loadset('my_file.set')`, or a dict with
`data` (channels x samples), `srate`, `chanlocs` (with the EEGLAB locations) and `event`.

### 2. Heartbeat-evoked potentials from the ECG

```python
HEP = pop_run_hep(eegprep.pop_select(EEG, nochannel=['PPG']), heart_signal='ecg',
                  heart_channels=['ECG'], clean_eeg=True, hep_level='both', hep_surrogates=100)
```

About 20 minutes on a laptop, most of it for the ICA and the surrogate heartbeats.
BrainBeats first finds the heartbeats: R-peaks of the ECG, with false, missed and ectopic
beats corrected.

```python
plots.plot_heartbeats(HEP['brainbeats']['heart'], EEG['srate'])
```

<p align="center" width="100%">
  <img width="70%" alt="ECG, R-peaks and RR/NN intervals" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/heartbeats_ecg.png">
</p>
<p align="center"><em>The ECG with its R-peaks, and the inter-beat intervals before (RR) and after correction (NN).</em></p>

It cleans the EEG (filters, average reference, bad channels, bad epochs, ICA), cuts it from
-300 to 600 ms around each heartbeat, and averages: the HEP.

```python
plots.plot_hep(HEP)
```

<p align="center" width="100%">
  <img width="60%" alt="HEP from ECG" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/hep_ecg.png">
</p>
<p align="center"><em>HEP at every electrode, with scalp maps at the R-peak and at the largest later deflections (r<sub>CFA</sub>: how much each map resembles the heart artifact), and the single heartbeats of the frontocentral region.</em></p>

The surrogate control asks whether the activity is locked to the heartbeats: the same
analysis at random times of the cardiac cycle.

```python
plots.plot_hep_tf(HEP)
```

<p align="center" width="100%">
  <img width="70%" alt="HEP, HRSP and HRPC of the ROI" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/hep_tf.png">
</p>
<p align="center"><em>Frontocentral HEP against 1000 surrogate heartbeat trains (gray: 95% of them; red: different, family-wise p < .05), its time-frequency power (HRSP) and phase consistency (HRPC). Here the HEP differs at the QRS, around 180 ms, at 245 ms and at 400-430 ms. Between the dashed lines, the time-frequency values include the QRS.</em></p>

The heart's electrical field reaches the scalp at every heartbeat, like the HEP. BrainBeats
maps it and checks that it stayed the same during the recording.

```python
plots.plot_cfa(HEP)
```

<p align="center" width="100%">
  <img width="60%" alt="QRS map and its stability" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/hep_cfa.png">
</p>
<p align="center"><em>QRS map: the scalp map of the heart artifact, and its stability over the recording (here stable).</em></p>

With `hep_level='both'`, the same is done for each independent component.

```python
figs = plots.plot_hep_ics(HEP)          # one figure per 24 components
```

<p align="center" width="100%">
  <img width="90%" alt="HEP of the independent components, ECG" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/hep_ics_ecg.png">
</p>
<p align="center"><em>Map, ICLabel class and HEP of each component against the surrogates. Some components labeled brain follow the QRS: heart artifact that ICLabel did not catch.</em></p>

These are the results of the MATLAB plugin on the same file: 368 heartbeats kept in both;
frontocentral HEP r = 0.999 (largest difference 0.06 µV); QRS map at 8 ms in both (GFP
1.98 µV, MATLAB 1.90), r = 0.987 between the maps; the same significant latencies within
4 ms. The EEG cleaning is not the same (see [Good to know](#good-to-know)): here the ICA
removed 2 components, MATLAB's 1.

### 3. The same from a PPG

The pulse reaches the finger about 110 ms after the heartbeat (here 112 ms). With
`ppg_transit='auto'`, BrainBeats shifts the PPG pulses back by this delay, measured from
the ECG of the file. Without an ECG, give the delay in ms, or `'default'` (113 ms to the
pulse onsets, the median of 64 recordings at the finger). Without `ppg_transit`, the HEP
stays time-locked to the pulses.

```python
HEP_ppg = pop_run_hep(EEG, heart_signal='ppg', heart_channels=['PPG'], ppg_transit='auto',
                      clean_eeg=True)
```

<p align="center" width="100%">
  <img width="60%" alt="HEP from the ECG and the PPG" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/hep_ecg_ppg.png">
</p>
<p align="center"><em>Frontocentral HEP from the ECG (black), from the PPG shifted back (blue), and from the PPG without the shift (orange, <code>ppg_transit='off'</code>), which comes one pulse arrival time too early.</em></p>

### 4. HRV and EEG features

```python
EEG, F = pop_run_features(eegprep.pop_select(EEG, nochannel=['PPG']), heart_signal='ecg',
                          heart_channels=['ECG'], clean_eeg=True)
plots.plot_features_psd(F)
plots.plot_eeg_features(F, EEG['brainbeats']['eeg_chanlocs'])
```

- HRV: SDNN, RMSSD, pNN50; VLF, LF, HF power and LF/HF; heart rhythm coherence (HeartMath's
  coherence score and ratio); Poincaré, fuzzy entropy, fractal dimension, PRSA.
- EEG: RMS, variance, skewness, kurtosis; band power, individual alpha frequency, alpha
  asymmetry, band ratios, spectral edges; fuzzy entropy, fractal dimension.

The EEG nonlinear features take most of the time (about 20 min for these 63 channels;
`eeg_nonlinear=False` leaves them out).

<p align="center" width="100%">
  <img width="60%" alt="HRV and EEG power spectra" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/features_psd.png">
</p>
<p align="center"><em>Power spectra of the heart rate variability and of the EEG, with the frequency bands and the individual alpha frequency (IAF).</em></p>

<p align="center" width="100%">
  <img width="80%" alt="EEG features" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/features_eeg.png">
</p>
<p align="center"><em>EEG features on the scalp: band power, individual alpha frequency, fuzzy entropy, fractal dimension and alpha asymmetry (one value per electrode pair, shown on the left hemisphere).</em></p>

### 5. Heart rhythm coherence

Heart rhythm coherence is high when the heart rhythm is one slow, regular wave, as with slow
breathing. `sub-022_ses-2_meditation.set` holds 5 min of rest, then 5 min of meditation with
slow, deep breathing, from an experienced meditator.

```python
M = eegprep.pop_loadset(fetch_sample('sub-022_ses-2_meditation.set'))
ecg = M['data'][[c['labels'] for c in M['chanlocs']].index('ECG')]
lat = {e['type']: e['latency'] for e in M['event']}          # EEGLAB samples, from 1
for block in ('baseline', 'pre-meditation'):
    seg = ecg[int(round(lat[block + '-begin'])) - 1:int(round(lat[block + '-end']))]
    res = analyze_heart(seg, M['srate'])
    c = res.hrv['frequency']['coherence']
    print(f"{block}: coherence score {c['score']:.2f}, at {c['freq']:.3f} Hz")
```

```
baseline: coherence score 1.82, at 0.148 Hz
pre-meditation: coherence score 5.65, at 0.092 Hz
```

The same scores as the MATLAB plugin. `plots.plot_coherence(res)` draws the NN intervals and
the score of each window.

<p align="center" width="100%">
  <img width="80%" alt="Heart rhythm coherence at rest and with slow breathing" src="https://raw.githubusercontent.com/amisepa/brainbeats-python/main/docs/figures/coherence.png">
</p>
<p align="center"><em>At rest, the heart rate follows fast, irregular breathing (coherence score 1.82). With one breath every 11 s, it becomes a regular wave at the breathing frequency (5.65, at 0.092 Hz). Bottom: the score of each 64-s window, every 5 s.</em></p>

### 6. Brain-heart coupling

How EEG power and the heart period fluctuate together at the time scales of heart rate
variability (LF 0.04-0.15 Hz, HF 0.15-0.4 Hz), beyond what respiration drives in both:

```python
EEG = eegprep.pop_loadset(fetch_sample('sub-047_rest.set'))
C = pop_run_coupling(EEG, heart_signal='ecg', heart_channels=['ECG'])
print('\n'.join(C['report']))
```

- Strength (`C['comod']`): comodulation coherence of each channel's EEG power envelopes
  with the heart period, total and partial given respiration, with its lag (> 0 when EEG
  power changes first) and a circular-shift null (`p_corr`: corrected over the tests).
- Direction (`C['table']`): Granger causality per region and band (conditional on the
  other bands and respiration, pairwise, in LF and HF), transfer entropy and time-reversed
  Granger causality; `C['windows']` per 5-min window.
- Respiration: a channel labelled resp/rsp/breath when there is one, otherwise derived from
  the ECG (R-S amplitude) or the PPG (`coupling_resp`). The cardiac field is removed from
  the EEG before the band powers (`coupling_cfa`).
- From a PPG (`heart_signal='ppg'`): the pulses are timed at the steepest point of their
  rise and shifted back to the heartbeats by the default pulse arrival time (252 ms;
  `ppg_transit='auto'` measures it on an ECG channel, `'off'` leaves the pulses as they
  are).

On `sub-047_rest.set` (about 40 s), no EEG-heart link survives the corrections; the report
says so, and lists the three found only before correction. The tables are lists of dicts
(`pandas.DataFrame(C['comod']['table'])`). `run_coupling` does the same from arrays.
`view_coupling(C)` opens the MATLAB plugin's interactive page (the same file), with buttons
for coherence, partial coherence, total and direct Granger causality, transfer entropy and
respiration's influence; in a notebook it shows inline. The other figures are not ported.

### Outputs

- `pop_run_hep` returns the HEP dataset (epochs); everything else is in
  `HEP['brainbeats']`: heartbeats (`heart`), cleaning (`preprocessings`), HEP, HRSP and
  HRPC of the ROI (`roi`) and of each channel (`hrsp`), surrogate statistics (`surrogate`),
  QRS map (`cfa`), independent components (`ics`), and values of each heartbeat before its
  QRS for group-level models (`prestim`). With `save=True`, the results are saved next to
  the input file, as in MATLAB.
- `pop_run_features` returns the dataset and the features, also in
  `EEG['brainbeats']['features']` (`HRV`, `EEG`); `extract_features` makes tables of them.
- Sample indices are 0-based (MATLAB's minus 1); times in s, epoch latencies in ms.

## Heart and HRV from an array

`analyze_heart` takes an ECG or PPG as a NumPy array, in any unit, without eegprep. Five
minutes of synthetic ECG:

```python
import numpy as np
from brainbeats import analyze_heart

# 5 minutes of synthetic ECG at 250 Hz: about 70 bpm, with a 0.1-Hz heart rhythm
fs = 250
rng = np.random.default_rng(0)
beats = [0.5]
while beats[-1] < 298:
    beats.append(beats[-1] + 0.85 + 0.08 * np.sin(2 * np.pi * 0.1 * beats[-1])
                 + 0.005 * rng.standard_normal())
t = np.arange(300 * fs) / fs
ecg = 0.02 * rng.standard_normal(t.size)
for b in beats:                   # Q, R, S and T waves
    for dt, width, amp in ((-0.03, 0.01, -0.1), (0, 0.01, 1.0), (0.03, 0.01, -0.25), (0.25, 0.04, 0.3)):
        ecg += amp * np.exp(-0.5 * ((t - b - dt) / width) ** 2)

res = analyze_heart(ecg, fs)      # heart_signal='ppg' for a PPG
print(f'{res.nn.size} NN intervals, mean SQI {res.sqi_mean}, {res.abnormal_percent:.1f}% abnormal')
print(res.hrv['time'])            # SDNN, RMSSD (ms), pNN50 (%), heart_rate (bpm)
print(res.hrv['frequency']['lf'], res.hrv['frequency']['hf'])   # band powers (ms^2)
coh = res.hrv['frequency']['coherence']
print(f"coherence score {coh['score']} at {coh['freq']} Hz")
```

```
352 NN intervals, mean SQI 1.0, 0.0% abnormal
{'SDNN': 56.4, 'RMSSD': 30.4, 'pNN50': 1.7, 'heart_rate': 71.2}
3100.44 50.31
coherence score 10.97 at 0.0996 Hz
```

The warnings the MATLAB plugin gives are given here too (here: the recording is too short
for the ULF and VLF bands). With your own data, pass any 1-D array, or
`(n_channels, n_samples)` for several heart channels (the one with the fewest abnormal
beats is used, then the best signal quality):

```python
ecg = np.loadtxt('ecg.txt')               # one sample per line
res = analyze_heart(ecg, fs=500, ectopic_rule='ratio', hrv_spec='welch')
```

## What `analyze_heart` returns

| field | content |
|---|---|
| `channel` | heart channel used |
| `beats`, `rr`, `rr_times` | detected beats (0-based sample indices), RR intervals and their times (s, sub-sample) |
| `sqi`, `sqi_mean`, `sqi_bad_percent` | signal quality: ECG per 10-s window, PPG per beat |
| `nn`, `nn_times`, `nn_beats` | NN intervals (s) after removal of artifacts and ectopic beats, gaps filled |
| `interpolated`, `bad` | intervals made up to fill gaps; gaps left unfilled |
| `abnormal_percent`, `rr_alternation` | % of abnormal intervals; % of beats alternating short-long (> 10: ectopy or arrhythmia) |
| `rpeak_qa` | ECG: R-peak QA report (beats on the wrong wave) |
| `hrv` | HRV features: `time`, `frequency` (band powers, spectrum, `coherence`), `nonlinear` (Poincaré, fuzzy entropy, fractal dimension, PRSA) |
| `params` | settings used |

Options keep the MATLAB names (`ecg_peakthresh`, `ppg_detect_mode`, `ectopic_rule`,
`hrv_spec`, `hrv_overlap`, ...): see `help(analyze_heart)`. The lower-level functions are
there too, one module per MATLAB function: `get_rr`, `clean_rr`, `get_sqi_ecg`,
`get_sqi_ppg`, `get_hrv_features`, `get_hrv_coherence`, `run_features` (HRV from beat times
with `heart_signal='rr'`). Sample indices are 0-based.

A PPG is timed at the steepest point of each pulse's rise (`ppg_detect_mode='upslope'`), as
in the MATLAB plugin since December 2026: on 62 recordings of ds003838, the pulse intervals
follow the ECG's RR intervals more closely than from the pulse onsets (`'valleys'`, the
default up to 0.2.1 and still the HEP's). HRV values from a PPG change slightly with it.

## Real time

`HeartStream` takes the ECG chunk by chunk, as it arrives (an LSL stream, a Polar H10 at
130 Hz, a BITalino at 1000 Hz), or R-R intervals, and gives each heartbeat about 0.4 s
after its R peak, the NN intervals, and the heart rhythm coherence of the last 64 s every
5 s. Continuing the example above:

```python
from brainbeats import HeartStream

hs = HeartStream(fs)                    # HeartStream(kind='rr') and push_rr(rr) for R-R intervals
beats, windows = [], []
for i in range(0, ecg.size, 73):        # samples as they arrive; push(x, t) with their timestamps
    up = hs.push(ecg[i:i + 73])
    beats += list(up.beats)             # R-peak times (s), ~0.4 s after each R peak
    windows += up.coherence             # one 64-s window every 5 s
w = windows[-1]
print(f'{len(beats)} beats; {len(windows)} coherence windows, the last ({w.start:.1f}-'
      f'{w.start + 64:.1f} s): score {w.score:.2f} at {w.freq:.4f} Hz')
```

```
353 beats; 47 coherence windows, the last (231.4-295.4 s): score 11.61 at 0.0996 Hz
```

Every step is causal, with a fixed look-ahead, in plain NumPy and SciPy (no MATLAB
emulation), to be ported to other languages: `brainbeats/stream.py` describes the method.
Beat times are interpolated between the timestamps given, never rebuilt from the nominal
rate; a dropout comes back as a gap in the NN intervals. The beats do not depend on how
the samples are chunked. Against the batch functions (`tests/validate_stream.py`):

- Beats, 64 ECG recordings of OpenNeuro ds003838 (4.5 h): median 99.7% of the batch beats
  found (lowest 92.3%), median timing difference 0.03 ms at the recording's rate and 0.15 ms
  resampled to 130 Hz (a Polar H10).
- MIT-BIH Arrhythmia Database (48 records), against the cardiologists' annotations:
  sensitivity 98.85%, positive predictive value 99.57% (batch: 99.00%, 99.67%).
- Coherence score, ds003838: median difference 1e-4 from the batch score (95th percentile
  0.006) on 2337 of 2395 windows; from R-R intervals as a Polar H10 sends them, median
  0.004 (95th percentile 0.1). On MIT-BIH, with many ectopic beats, the 95th percentile is
  0.9: the streaming cleaner applies only the 'ratio' ectopic rule.
- Latency: a beat comes out 0.40 s after its R peak, plus the wait for the chunk that brings
  that sample.
- Time per push on a laptop CPU (x86, one core): median 0.34 ms for 100 samples at 1000 Hz,
  0.78 ms for 73 samples at 130 Hz; 0.18 ms per coherence window. Not measured on ARM.

## Good to know

**HEP, HRSP and HRPC** (`pop_run_hep`, sections 2 and 3)
- The heart artifact is not removed by default (`heart_removal='none'`), as in MATLAB. On
  our test data, every removal method either found nothing to remove or also removed
  heartbeat-locked brain activity. Check the QRS map (`HEP['brainbeats']['cfa']`) and
  compare the ECG between conditions. `heart_removal='ica'` or `'ecg_regression'` remove it.
- The surrogate control (`hep_surrogates`, `HEP['brainbeats']['surrogate']`) tests whether
  the HEP is locked to the heartbeats. It does not test a brain origin (the heart artifact
  is heartbeat-locked too) or a difference between conditions.
- Without `clean_eeg=True`, and with the lower-level `run_hep`, the EEG must already be
  high-pass filtered (MATLAB's cleaning band-passes it at 0.5-30 Hz). MATLAB stops on
  unfiltered EEG; the Python port does not check it yet.

**EEG cleaning: not the same as MATLAB's**
- Bad channels come from eegprep's `clean_channels` with MATLAB's settings, but its RANSAC
  draws differ from EEGLAB's: a borderline channel can be kept in one and removed in the
  other.
- HEP: the ICA runs on the epochs (on a 1-Hz high-passed copy), not on an ASR-cleaned
  continuous copy as in MATLAB. The results above match MATLAB's; on other files the
  components removed can differ.
- EEG features: `clean_eeg=True` runs only the filters, average reference, bad channels and
  notch. ASR and ICA are not ported: clean a noisy recording before (with eegprep). The
  tutorial uses `sub-047_rest.set`, a clean recording, where MATLAB's tutorial uses
  `dataset.set`.
- Not ported: the reference to infinity (REST; the average reference is used, with a
  warning), GEDAI, and the EEGLAB menus.

**HRV features** (`pop_run_features`, `analyze_heart`, sections 4 and 5)
- Occasional ectopic beats are corrected. Frequent ones (e.g. bigeminy) or atrial
  fibrillation give a warning: all HRV values are then unreliable.
- Heart rhythm coherence (`hrv['frequency']['coherence']`) follows HeartMath's published
  method with a wider peak (0.0625 Hz instead of 0.030 Hz, to hold the whole peak of the
  spectrum computed here), and their devices' spectral settings are not published: compare
  the scores within BrainBeats, not with emWave or Inner Balance scores.
- Fuzzy entropy is that of BrainBeats v1.7 (from ASCENT): do not pool it with values from
  MATLAB versions before 1.7.

## Tests

```
pip install -e ".[test]"
pytest
```

The synthetic tests and a subset of the MATLAB parity references (BrainBeats' sample
recording, in `tests/data/parity`: heart and HRV) run anywhere. The full references
(~650 MB, with the EEG-feature and HEP cases, written by
`tests/matlab/export_*_reference.m` from the MATLAB plugin) are not in the repository:
point `BB_PARITY_DIR` at them, and set `BB_PARITY_REQUIRE=1` to make a missing part an
error instead of skipped tests.

## Citation

Cannard, C., Wahbeh, H., & Delorme, A. (2024). BrainBeats as an Open-Source EEGLAB Plugin
to Jointly Analyze EEG and Cardiovascular Signals. Journal of visualized experiments: JoVE,
(206).

## License

GPL-3.0 or later (see LICENSE), as the MATLAB plugin, whose README lists the third-party
code it includes.
