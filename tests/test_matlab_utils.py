"""Unit tests for the MATLAB-semantics primitives and the HEP time-frequency
helpers (no MATLAB needed; test_hep_parity.py compares them with MATLAB)."""

import numpy as np

from brainbeats.matlab_utils import (matlab_round, fdr_bh, grubbs_outliers,
                                     percentile_matlab)
from brainbeats.compute_hep_tf import (valid_beats, _tf_stats, _tf_stats_many, morlet_kernels,
                                       run_extent, tfce_time, compute_hep_tf)


def test_matlab_round():
    assert np.allclose(matlab_round(np.array([-2.5, 2.5, 3.5, -3.5])),
                       [-3, 3, 4, -4])
    assert np.allclose(matlab_round(np.array([0.5, -0.5, 1.4, 1.6])),
                       [1, -1, 1, 2])


def test_percentile():
    # MATLAB prctile of 1..10: P5=1, P50=5.5, P95=10
    x = np.arange(1, 11)
    assert percentile_matlab(x, 5) == 1.0
    assert percentile_matlab(x, 50) == 5.5
    assert percentile_matlab(x, 95) == 10.0


def test_fdr_bh():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205,
                  0.212, 0.216, 0.222, 0.251, 0.269, 0.275, 0.34])
    q = fdr_bh(p)
    m = len(p)
    s = np.sort(p)
    adj = np.minimum.accumulate((s * m / np.arange(1, m + 1))[::-1])[::-1]
    assert np.allclose(q, np.minimum(adj, 1))
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)
    assert np.isnan(fdr_bh(np.array([np.nan])))[0]


def test_grubbs_matches_isoutlier_semantics():
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    x[[10, 150]] += 20          # two clear outliers (isoutlier finds both, iterated)
    mask = grubbs_outliers(x)
    assert set(np.flatnonzero(mask)) == {10, 150}
    assert not grubbs_outliers(rng.normal(size=200)).any()
    assert not grubbs_outliers(np.array([1.0, 2.0])).any()


def test_valid_beats():
    # 0-based beats; window [-10 10] samples, half 5, 100 samples (0..99)
    v = valid_beats(np.array([14, 15, 84, 85]), (-10, 10), 5, 100)
    assert list(v) == [False, True, True, False]          # a = b - 15 >= 0, z = b + 15 <= 99
    # a discontinuity strictly inside the window (a, z) excludes the beat
    assert not valid_beats(np.array([25]), (-10, 10), 5, 100, [30]).any()
    assert valid_beats(np.array([45]), (-10, 10), 5, 100, [30])[0]       # window 30..60: at its edge


def test_tf_stats():
    fs = 100.0
    t = np.arange(0, 4, 1 / fs)
    beats = np.arange(20, 300, 7)
    t_idx = np.arange(0, 10)
    co = np.exp(2j * np.pi * 10 * t)                        # unit amplitude
    pw, pc, pwi = _tf_stats(co, beats, t_idx)
    assert np.allclose(pw, 1.0)
    pw1, pc1, pwi1 = _tf_stats(np.ones(t.size, complex), beats, t_idx)
    assert np.allclose(pc1, 1.0) and np.allclose(pwi1, 0.0)  # phase-locked: PPC 1, no induced power
    rng = np.random.default_rng(0)
    vals = [_tf_stats(np.exp(1j * rng.uniform(0, 2 * np.pi, t.size)), beats, t_idx)[1].mean()
            for _ in range(20)]
    assert abs(np.mean(vals)) < 0.05                        # PPC is unbiased: ~0 for random phases
    # several beat sets at once (padded columns) = one set at a time
    B = np.column_stack([beats, np.r_[beats[:-3], [beats[0]] * 3]])
    n = np.array([beats.size, beats.size - 3])
    co = np.exp(1j * rng.uniform(0, 2 * np.pi, t.size)) * (1 + rng.random(t.size))
    pwS, pcS, pwiS = _tf_stats_many(co, B, n, t_idx)
    for s in range(2):
        ref = _tf_stats(co, B[:n[s], s], t_idx)
        for got, r in zip((pwS[:, s], pcS[:, s], pwiS[:, s]), ref):
            assert np.allclose(got, r, rtol=1e-12, atol=1e-14)


def test_morlet_amplitude():
    # a sinusoid of amplitude A gives |coefficient| = A at its frequency
    fs, f, A = 250.0, 8.0, 3.0
    n = 4096
    sig = 5 / (2 * np.pi * np.array([f]))
    W = morlet_kernels([f], sig, fs, n)
    x = A * np.cos(2 * np.pi * f * np.arange(n) / fs)
    co = np.fft.ifft(np.fft.fft(x) * W[0])
    assert abs(np.abs(co[n // 2]) - A) < 0.01 * A


def test_run_extent_and_tfce():
    M = np.array([[1, 1, 0, 1, 1, 1, 0, 0, 1]], bool).T
    assert list(run_extent(M)[:, 0]) == [2, 2, 0, 3, 3, 3, 0, 0, 1]
    Z = np.zeros((2, 20))
    Z[0, 5:10] = 3.0
    Z[1, 5:10] = -3.0
    T = tfce_time(Z)
    assert np.allclose(T[0], -T[1])                         # signed, symmetric
    assert (T[0, 5:10] > 0).all() and (T[0, :5] == 0).all()
    # a longer cluster of the same height scores higher
    Z2 = np.zeros((1, 20))
    Z2[0, 5:15] = 3.0
    assert tfce_time(Z2)[0, 7] > T[0, 7]


def test_compute_hep_tf_end_to_end():
    """Synthetic 8-Hz bursts time-locked to the heartbeats: the HRSP and the
    surrogate control find them; the same seed gives the same surrogates."""
    fs = 250.0
    n_pts = 60000
    t = np.arange(n_pts) / fs
    rng = np.random.default_rng(42)
    x = 0.5 * np.sin(2 * np.pi * 10 * t) + 0.05 * rng.normal(size=n_pts)
    ibi = np.random.default_rng(7).integers(200, 271, size=230)      # 0.8-1.08 s
    beats = 500 + np.cumsum(ibi)
    beats = beats[beats < n_pts - 500]
    for b in beats:
        x[b:b + 50] += 2.0 * np.sin(2 * np.pi * 8 * np.arange(50) / fs)
    tf, surr = compute_hep_tf(x, fs, beats, [-300, 600], {'freqs': np.arange(4, 21)})
    assert surr is None
    assert tf['hep'].shape == (1, tf['hep_times'].size)
    assert tf['hrsp'].shape == (1, 17, tf['times'].size)
    opts = {'freqs': np.arange(4, 13), 'nSurr': 20, 'nSurrHep': 200, 'seed': 3}
    tf2, s2 = compute_hep_tf(x, fs, beats, [-300, 600], opts)
    _, s3 = compute_hep_tf(x, fs, beats, [-300, 600], opts)
    assert s2['nSurr'] == 20 and s2['nSurrHep'] == 200
    np.testing.assert_array_equal(s2['hrsp']['z'], s3['hrsp']['z'])
    assert np.nanmax(s2['hrsp']['p_fdr']) <= 1.0 and (s2['hep']['p_fdr'] <= 1.0).all()
    i_f = list(tf2['freqs']).index(8.0)
    in_burst = (tf2['times'] >= 0) & (tf2['times'] <= 200)
    assert (s2['hrsp']['p_tmax'][0, i_f, in_burst] < .05).any()
    assert (s2['hep']['p_tmax'][0] < .05).any()
