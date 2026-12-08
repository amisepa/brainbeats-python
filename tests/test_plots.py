"""pop_run_hep, fetch_sample and the figures (brainbeats.plots) on synthetic data.

pop_run_hep gives what process_heart and run_hep give on the same channels; each
figure is drawn without error from the outputs of the package (Agg backend; the
figure tests are skipped without matplotlib)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from brainbeats import fetch_sample, pop_run_hep, run_hep, run_features
from brainbeats.process_heart import process_heart
from synthetic_signals import beat_times, ecg

FS = 250.0
# EEGLAB polar locations (theta in degrees, radius) and Cartesian ones (for the asymmetry)
LOCS = {'Fz': (0, .25), 'F3': (-39, .33), 'F4': (39, .33), 'FC1': (-46, .18), 'FC2': (46, .18),
        'Cz': (0, 0), 'C3': (-90, .25), 'C4': (90, .25), 'Pz': (180, .25), 'P3': (-141, .33),
        'P4': (141, .33), 'Oz': (180, .5)}


def _chanlocs():
    out = []
    for lab, (th, rd) in LOCS.items():
        a = np.deg2rad(th)
        out.append({'labels': lab, 'theta': float(th), 'radius': float(rd),
                    'X': float(np.cos(a) * (0.5 - rd)), 'Y': float(-np.sin(a) * rd * 2),
                    'Z': float(0.5 - rd)})
    return out


def _dataset(n_sec=120, seed=3):
    rng = np.random.default_rng(seed)
    n = int(n_sec * FS)
    beats = beat_times(n_sec, seed)
    heart = ecg(beats, n, seed)
    locs = _chanlocs()
    eeg = rng.standard_normal((len(locs), n))
    t = np.arange(n) / FS
    eeg += 2 * np.sin(2 * np.pi * 10 * t)                     # alpha
    for b in beats:                                            # a heartbeat-locked wave
        i = (t > b + 0.2) & (t < b + 0.4)
        eeg[:4, i] += 0.8 * np.sin(np.pi * (t[i] - b - 0.2) / 0.2)
    data = np.vstack([eeg, heart[None]])
    return {'data': data, 'srate': FS, 'nbchan': data.shape[0], 'pnts': n, 'trials': 1,
            'xmin': 0.0, 'xmax': (n - 1) / FS, 'chanlocs': locs + [{'labels': 'ECG'}],
            'event': [], 'ref': 'average', 'setname': 'synthetic'}


@pytest.fixture(scope='module')
def hep():
    E = _dataset()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pop_run_hep(E, heart_channels=['ECG'], clean_eeg=False, hep_surrogates=10,
                           save=False)


def test_pop_run_hep_is_process_heart_then_run_hep(hep):
    E = _dataset()
    eeg = dict(E, data=E['data'][:-1], chanlocs=E['chanlocs'][:-1], nbchan=E['nbchan'] - 1)
    cardio = dict(E, data=E['data'][-1:], chanlocs=E['chanlocs'][-1:], nbchan=1)
    params = dict(heart_signal='ecg', heart_channels=['ECG'], clean_eeg=False, hep_surrogates=10,
                  save=False, analysis='hep')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h = process_heart(cardio['data'], ['ECG'], FS, params)
        params['detected_beats'] = h['detected_beats']
        ref = run_hep(eeg, cardio, params, h['hep_beats'])
    np.testing.assert_array_equal(hep['data'], ref['data'])
    np.testing.assert_array_equal(hep['brainbeats']['roi']['hep'], ref['brainbeats']['roi']['hep'])
    np.testing.assert_array_equal(hep['brainbeats']['heart']['hep_beats'], h['hep_beats'])
    assert [c['labels'] for c in hep['chanlocs']] == list(LOCS)


def test_pop_run_hep_errors():
    with pytest.raises(ValueError, match='Heart channel'):
        pop_run_hep(_dataset(30), heart_channels=['PPG'])


def test_fetch_sample_local(tmp_path, monkeypatch):
    f = tmp_path / 'dataset.set'
    f.write_bytes(b'x')
    monkeypatch.setenv('BRAINBEATS_DATA', str(tmp_path))
    assert fetch_sample('dataset.set') == str(f)               # present: not downloaded
    with pytest.raises(ValueError, match='Unknown sample'):
        fetch_sample('other.set')


def test_figures(hep):
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from brainbeats import plots
    figs = [plots.plot_heartbeats(hep['brainbeats']['heart'], FS), plots.plot_hep(hep),
            plots.plot_hep_tf(hep), plots.plot_cfa(hep)]
    # IC figure from made-up components (no ICA without clean_eeg)
    rng = np.random.default_rng(0)
    R = hep['brainbeats']['roi']
    n_ic, nt = 5, np.size(R['hep_times'])
    S = R['surrogate']['hep']
    hep['brainbeats']['ics'] = {
        'ic': np.arange(n_ic), 'maps': rng.standard_normal((len(LOCS), n_ic)),
        'chanlocs': hep['chanlocs'], 'iclabel': rng.dirichlet(np.ones(7), n_ic),
        'iclabel_classes': ['Brain', 'Muscle', 'Eye', 'Heart', 'Line Noise', 'Channel Noise', 'Other'],
        'hep': np.repeat(np.atleast_2d(R['hep']), n_ic, 0), 'hep_times': R['hep_times'],
        'surrogate': {'stat': 'tmax', 'nSurrHep': 1000,
                      'hep': {k: np.repeat(np.atleast_2d(S[k]), n_ic, 0)
                              for k in ('null_lo', 'null_hi', 'p_tmax')}}}
    figs += plots.plot_hep_ics(hep, per_fig=4)
    assert len(figs) == 6
    E = _dataset(seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        F, p = run_features(ECG=E['data'][-1:], EEG=E['data'][:-1],
                            params={'fs': FS, 'chanlocs': E['chanlocs'][:-1], 'hrv_frequency': True,
                                    'eeg_frequency': True})
    figs += [plots.plot_features_psd(F, p), plots.plot_eeg_features(F, E['chanlocs'][:-1], p)]
    from brainbeats import analyze_heart
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = analyze_heart(E['data'][-1], FS)
    figs += [plots.plot_coherence(res), plots.plot_heartbeats(res, FS, E['data'][-1])]
    for f in figs:
        assert f.axes
        plt.close(f)


def test_average_reference_keeps_rank():
    from brainbeats.clean_eeg import average_reference
    rng = np.random.default_rng(1)
    X = rng.standard_normal((32, 2000))
    Y = average_reference(X)
    assert np.linalg.matrix_rank(Y) == 32                     # a plain average loses one
    np.testing.assert_allclose(Y, X - X.sum(0) / 33)
    assert np.linalg.matrix_rank(X - X.mean(0)) == 31


def test_clean_eeg_continuous():
    pytest.importorskip('eegprep')
    from brainbeats import clean_eeg_continuous
    E = _dataset(60)
    E = dict(E, data=E['data'][:-1], chanlocs=E['chanlocs'][:-1], nbchan=E['nbchan'] - 1)
    E['data'][3] = 0.0                                         # a flat channel
    E['data'] += 50.0                                          # an offset the high-pass removes
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        C, removed = clean_eeg_continuous(E, {'analysis': 'hep'}, verbose=False)
    assert 'FC1' in removed
    assert abs(np.median(C['data'])) < 1
    assert np.asarray(C['data']).shape[0] == len(LOCS) - len(removed)
