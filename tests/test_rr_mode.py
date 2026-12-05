"""'heart_signal' 'rr' (beat latencies detected elsewhere): process_heart and
run_features work without any signal, beats after the data are dropped when
the data are given, and non-finite latencies are left out with a warning (as
brainbeats_process)."""

import numpy as np
import pytest

from brainbeats.process_heart import process_heart
from brainbeats.run_features import run_features

FS = 250.0


def _latencies(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return 0.5 + np.cumsum(0.85 + 0.04 * np.sin(np.arange(n) / 3) + 0.01 * rng.standard_normal(n))


def test_without_data():
    lat = _latencies()
    h = process_heart(None, [], FS, {'heart_signal': 'rr', 'beat_latencies': lat})
    pk = np.round(lat * FS).astype(int)
    np.testing.assert_array_equal(h['peaks'], pk)
    np.testing.assert_allclose(h['NN'], np.diff(pk) / FS)
    np.testing.assert_allclose(h['NN_t'], pk[1:] / FS)


def test_beats_after_the_data_dropped():
    lat = _latencies()
    n = int(lat[200] * FS)                              # data end before beat 201
    h = process_heart(np.zeros((1, n)), ['x'], FS, {'heart_signal': 'rr', 'beat_latencies': lat})
    assert h['peaks'].size == 200 and h['peaks'].max() <= n - 1


def test_non_finite_left_out():
    lat = _latencies()
    ref = process_heart(None, [], FS, {'heart_signal': 'rr', 'beat_latencies': lat})
    bad = np.insert(lat, [10, 100], [np.nan, np.inf])
    with pytest.warns(UserWarning, match='2 beat latencies are not finite'):
        h = process_heart(None, [], FS, {'heart_signal': 'rr', 'beat_latencies': bad})
    np.testing.assert_array_equal(h['peaks'], ref['peaks'])
    np.testing.assert_array_equal(h['NN'], ref['NN'])


def test_run_features_from_latencies():
    lat = _latencies()
    F, _ = run_features(params={'fs': FS, 'heart_signal': 'rr', 'beat_latencies': lat,
                                'hrv_time': True})
    pk = np.round(lat * FS)
    G, _ = run_features(NN=np.diff(pk) / FS, NN_times=pk[1:] / FS,
                        params={'fs': FS, 'hrv_time': True})
    assert F['HRV']['time']['RMSSD'] == G['HRV']['time']['RMSSD']
    with pytest.raises(ValueError, match='beat_latencies'):
        run_features(params={'fs': FS, 'hrv_time': True})
