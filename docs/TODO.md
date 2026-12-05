# TODO

## Release of the alpha (0.1.0)
- Create the GitHub repository and push `main` (history of `python/` from the
  `python-port` branch of amisepa/BrainBeats, then the packaging). Then: set the project
  URLs in `pyproject.toml` (now the MATLAB repository) and the install line in README.md
  (`pip install "brainbeats @ git+https://github.com/<owner>/<repo>"` until it is on
  PyPI); check the first CI run (`.github/workflows/tests.yml`: Linux, Windows, macOS,
  Python 3.10 and 3.14, oldest NumPy/SciPy, wheel in a clean venv: never run yet).
- PyPI (`brainbeats` was free on 2026-12-04): trusted publishing from a tagged release
  (GitHub environment `pypi`, `pypa/gh-action-pypi-publish`), TestPyPI first.
- The HEP and EEG update to main was carried over from BrainBeats-py (`python-port`) on
  2026-12-04: nothing there is newer than here. Retire `python/` on that branch.
- `tests/data/*.npz` (6 MB: reference_hep_tf, regen_ica, regen_reference, v1.6) are used
  by no test: the HEP tests compare with the v1.7 references (tests/test_hep_parity.py).
- CI runs no EEG-feature or HEP parity: the bundled subset is heart and HRV only. Small
  public candidates from the full set: eeg/sample_1chan (70 kB), eeg/units (0.3 MB),
  hep/units (34 kB), hep/tf_direct (1.1 MB); the run_hep cases are 14-63 MB each.
- `import brainbeats` takes ~2 s (SciPy submodules imported by every module).

## Python port (from the python-port TODO, 2026-12-04)
- The parity references (tests/matlab/export_*_reference.m, run on MATLAB main) are not in
  the repository, except the sample-recording subset in tests/data/parity: regenerate them
  whenever main's heart or HRV code changes (the exporters skip existing files: write to a
  new folder); BB_PARITY_REQUIRE=1 makes missing references an error.
- HEP, open: run_hep's clean_eeg (eegprep: bad epochs, ICA, ICLabel, IC removal) is tested
  to run only, not against MATLAB (different ICA). Not ported: the figures, the ICA-copy
  options (ica_cont, ica_asr, ica_epochs, ica_srate), GEDAI, the 'ica_ecg' and
  'ica_caracas' heart removals. Without Picard (pip install eegprep[picard]) icamethod 1
  fails (runica works).
- remove_heart_regression and estimate_pat_eeg are still v1.6 ports (1-based beats inside;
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
