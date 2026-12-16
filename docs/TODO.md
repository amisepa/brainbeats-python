# TODO

## Release of the alpha (0.1.0)
- On GitHub since 2026-12-07: amisepa/brainbeats-python (public), with the project URLs
  and the install line from GitHub. CI (`.github/workflows/tests.yml`: Linux, Windows,
  macOS, Python 3.10 and 3.14, oldest NumPy/SciPy, wheel in a clean venv): first run passed (2026-12-07, all 8 jobs).
  `actions/upload-artifact@v4` runs on Node.js 20, deprecated: GitHub forces Node 24 on it.
- PyPI (`brainbeats` was free on 2026-12-04): trusted publishing from a tagged release
  (GitHub environment `pypi`, `pypa/gh-action-pypi-publish`), TestPyPI first.
- The `python-port` branch of amisepa/BrainBeats, where the port began, was deleted on
  2026-12-07 (tip 642c7b6): its `python/` was carried over here on 2026-12-04.
- `tests/data/*.npz` (6 MB: reference_hep_tf, regen_ica, regen_reference, v1.6) are used
  by no test: the HEP tests compare with the v1.7 references (tests/test_hep_parity.py).
- CI runs no EEG-feature or HEP parity: the bundled subset is heart and HRV only. Small
  public candidates from the full set: eeg/sample_1chan (70 kB), eeg/units (0.3 MB),
  hep/units (34 kB), hep/tf_direct (1.1 MB); the run_hep cases are 14-63 MB each.
- tests/test_hep_parity.py::test_run_hep[sample_ics] fails instead of skipping without the `hep`
  extra (no ICLabel: bb.ics.iclabel empty vs MATLAB 63 x 7); seen in a clean venv with the full
  references (2026-12-15).
- `import brainbeats` takes ~2 s (SciPy submodules imported by every module).
- CI does not install `hep` (eegprep, PyTorch): the HEP and EEG cleaning run on Windows
  (this laptop) and once by hand on an M1 Mac (2026-12-09, Python 3.14: the README
  tutorial equal to Windows within 1e-7). pyedflib, an eegprep dependency, has wheels up
  to Python 3.12 only: on 3.13+ it compiles (on that Mac only with SDKROOT set to an SDK
  that its Xcode's linker reads).

## Real time (brainbeats.stream, 2026-12-07; for the goofi tablet app)
- Check on real devices: a Polar H10 ECG (130 Hz, its own filtering) and its R-R
  notifications, a BITalino at 1000 Hz, through LSL with its timestamps (jitter, chunk
  timestamps back-extrapolated or dejittered). Validated so far on recordings resampled to
  130 Hz and on simulated H10 notifications (tests/validate_stream.py).
- Time per update on an ARM tablet: not measured (this laptop: validate_stream.py timing).
- PPG: no streaming detector (get_RR's PPG path needs its whole-recording rules).
- Ectopic beats: the 'ratio' rule only; clean_rr's default ('adaptive') scales its
  thresholds over the 91 beats around each one. On MIT-BIH, most coherence differences from
  the batch come from that (validate_stream.py: batch 'ratio' vs 'adaptive').
- Polarity is the vote of the QRSs so far: with a biphasic QRS the vote can flip during
  the recording, and the beats after it are located on the other wave. ds003838 sub-033
  (batch vote 57% negative): the first quarter within 0.1 ms of the batch, then 65% of the
  beats 25 ms off; with `polarity=-1` the median is 0.09 ms throughout. Give `polarity` when
  the device's is known (fixed electrodes: Polar H10); a sticky vote (keep the polarity
  once a clear majority is reached) is untested.

## Python port (from the python-port TODO, 2026-12-04)
- The parity references (tests/matlab/export_*_reference.m, run on MATLAB main) are not in
  the repository, except the sample-recording subset in tests/data/parity: regenerate them
  whenever main's heart or HRV code changes (the exporters skip existing files: write to a
  new folder); BB_PARITY_REQUIRE=1 makes missing references an error.
- HEP, open: pop_run_hep with clean_eeg (step 0 of clean_eeg.m, then run_hep's bad epochs,
  ICA, ICLabel, IC removal) compared with MATLAB on one file only (sub-047 ECG, 100
  surrogates, 2026-12-08): 368 beats in both, ROI HEP r = 0.9993 (max 0.058 uV), all-channel
  HEP r = 0.974, QRS map r = 0.987 (8 ms in both, GFP 1.98 vs 1.90 uV), significant ROI spans
  within 4 ms; ICA removed 2 ICs (MATLAB 1). Compare on ds003838 files too. Not ported: the
  ICA-copy options (ica_cont, ica_asr, ica_epochs, ica_srate), GEDAI, the 'ica_ecg' and
  'ica_caracas' heart removals. Without Picard (pip install eegprep[picard]) icamethod 1
  fails (runica works).
- MATLAB stops when the EEG given to the HEP without clean_eeg is not high-passed; Python
  does not check it (run_hep on unfiltered EEG: QRS-map GFP in the thousands of uV, no
  effect).
- EEG features: clean_eeg runs step 0 only; step 1 of clean_eeg.m (ASR, ICA, ICLabel) is
  not ported. The README tutorial uses sub-047_rest.set for that reason (MATLAB's uses
  dataset.set). REST (reference to infinity) not ported: average used, with a warning.
- EEG fuzzy entropy is slow: ~20 min for 63 channels x 5 min at 90 Hz (README tutorial,
  section 4).
- Figures (brainbeats.plots, 2026-12-08): the README's, drawn by
  docs/make_readme_figures.py. Not ported: the 3-D head of the asymmetry, the interactive
  plots (plot_NN's review window), the PPG IC figure. Topographies use a thin-plate RBF,
  not EEGLAB's v4 interpolation; parula is approximated.
- remove_heart_regression is still a v1.6 port, and estimate_pat_eeg keeps its 1-based beats
  (its search window and text are v1.7 since 2026-12-10;
  run_hep passes Rpeaks + 1); keep_heart's filter is eegprep's pop_eegfiltnew.
- compute_fe, fractal_volatility and compute_psd (v1.6) are no longer exported or used
  (bb_fuzzy_fractal, bb_compute_psd replace them): delete them and their tests in
  test_features_mode.py.
- Heart channels come in the user's order (pop_select: dataset order), which decides exact
  ties.
- Long recordings: clean_rr's adaptive rule re-classifies the series for each ectopic beat
  (32 s for 20k beats with 200, as MATLAB's algorithm); Lomb-Scargle on a 24-h series took
  23 s (MATLAB 5 s).
- Tests: the references never vary hrv_overlap or prsa_thresh and hold no 60-120-s
  recording and no ULF case; test_heart_parity compares the keys of the MATLAB reference
  only, and not hep_beats or Npeaks in the e2e cases.

## Brain-heart coupling (port of the brain-heart branch, 2026-12-14)
- Ported from BrainBeats-bhi (branch brain-heart, uncommitted files included): get_coupling_series,
  compute_coupling and the var_* engine, compute_comod and the comod_* steps, coupling_links,
  the text of report_coupling, and brainbeats_process mode 3 as run_coupling /
  pop_run_coupling. Regenerate the references (tests/matlab/export_coupling_reference.m)
  when the MATLAB functions change: the exporter skips existing files, write to a new folder.
- view_coupling writes the MATLAB plugin's page (src/brainbeats/view_coupling.html, a byte
  copy: tests/test_view_coupling.py checks it against a MATLAB checkout next door; copy it
  again after each change there). Not ported: plot_coupling, report_coupling's figure, the GUI,
  saving; clean_eeg=True runs step 0 only (no ASR, ICA): artifacts removed beforehand can
  be given as NaN samples.
- compute_comod with an ECG reference matches MATLAB to ~1e-5 only: MATLAB's ECG envelopes
  (single) make the heart period and respiration series single and their spectra are
  computed in single arithmetic (Y = [Y; ec] in compute_comod.m). Python rounds the series
  to single as MATLAB does but transforms them in double. Without an ECG: ~1e-8.
- The sample references (sample_ecg, sample_ecg_boot) are in the full set only.
- Possible MATLAB issue, ported as it is: a flat channel as its own region (log10(0) = -Inf)
  drops respiration and the vascular series from every model. Fixed in both (2026-12-14/15):
  a skipped region shifted the region names of the residual checks; the report's "Data" line
  and the view's subtitle counted grid samples as heartbeats with coupling_grid 'uniform', and
  heart samples where the EEG is missing (data_summary; the references' report line was
  recomputed).
