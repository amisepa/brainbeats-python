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
- Carry over what changed in BrainBeats-py (`python-port` branch) after 2026-12-04 15:40,
  e.g. the HEP and EEG update to main: imports `functions.` -> `brainbeats.`, package in
  `src/brainbeats`, tests without the `sys.path` lines. Then retire `python/` there.
- `tests/data/*.npz` (6 MB: reference_hep_tf, regen_ica, regen_reference) are used by no
  test: keep for the HEP tests to come, or drop.
- `import brainbeats` takes ~2 s (SciPy submodules imported by every module).

## Python port (from the python-port TODO, 2026-12-04)
- The parity references (tests/matlab/export_*_reference.m, run on MATLAB main) are not in
  the repository, except the sample-recording subset in tests/data/parity: regenerate them
  whenever main's heart or HRV code changes (the exporters skip existing files: write to a
  new folder); BB_PARITY_REQUIRE=1 makes missing references an error.
- run_hep has no test and is behind main (v1.6+: HRPC p-values from an exponential tail,
  'hep_surrogate_mode' 'shuffle' renamed 'random', cfa_amplitude [QRS late], 0.5-Hz HEP
  high-pass, surrogates, 'hep_level', 'heart_removal'); get_eeg_features still uses the old
  fuzzy entropy and fractal volatility (main: bb_fuzzy_fractal; do not pool the two);
  command-line default low-pass 40 Hz for features; eeg_norm 2 = relative power; band
  values no longer rounded.
- process_heart returns 0-based hep_beats and detected_beats, run_hep expects 1-based;
  heart channels come in the user's order (pop_select: dataset order), which decides exact
  ties.
- Long recordings: clean_rr's adaptive rule re-classifies the series for each ectopic beat
  (32 s for 20k beats with 200, as MATLAB's algorithm); Lomb-Scargle on a 24-h series took
  23 s (MATLAB 5 s).
- Tests: the references never vary hrv_overlap or prsa_thresh and hold no 60-120-s
  recording and no ULF case; test_heart_parity compares the keys of the MATLAB reference
  only, and not hep_beats or Npeaks in the e2e cases.
