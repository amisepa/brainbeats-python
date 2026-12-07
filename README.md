# brainbeats (Python) — alpha

Heartbeat detection, signal quality, RR cleaning and heart-rate variability, including
heart rhythm coherence, from ECG and PPG: the Python port of
[BrainBeats](https://github.com/amisepa/BrainBeats), the EEGLAB plugin for joint
analysis of EEG and cardiovascular signals.

**Status, version 0.1 (alpha).** The heart and HRV side gives the same results as the
MATLAB plugin on the parity references: BrainBeats' sample recording, 64 ECG and PPG
recordings of ds003838 and 48 MIT-BIH records (beats, signal quality, NN intervals, HRV
features, heart rhythm coherence). The EEG features (`get_eeg_features`) and the
heartbeat-evoked potentials (`run_hep`: epochs, QRS map of the cardiac field artifact,
HRSP, HRPC and the surrogate heartbeat control, with MATLAB's random draws) give the same
results on BrainBeats' sample recording and a ds003838 recording. Not checked against
MATLAB: `run_hep`'s EEG cleaning (`clean_eeg`: bad epochs, ICA, ICLabel; the ICA differs),
and its regression removal of the heart field and EEG estimate of the pulse arrival time
(ports of BrainBeats 1.6). New in the Python package: a real-time path for an ECG or R-R
intervals (`brainbeats.stream`, see Real time), checked against the batch functions on the
same recordings, not yet on devices.

## Install

Python 3.10 or later; needs NumPy and SciPy. Not on PyPI yet; from GitHub:

```
pip install "brainbeats @ git+https://github.com/amisepa/brainbeats-python"
```

or from a clone of this repository, `pip install .`

Optional parts: `pip install ".[tables]"` adds pandas for the feature tables
(`extract_features`); `pip install ".[hep]"` adds eegprep, which `run_hep` needs for EEG
cleaning, ICA and ICLabel at the IC level, `keep_heart` and saving (Python 3.12 or later).

## Quick example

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
