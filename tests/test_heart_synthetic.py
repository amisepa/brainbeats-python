"""Heart functions on synthetic signals with known beats (no reference files
needed): get_rr finds every beat of an ECG and a PPG, upright or inverted, to a
fraction of a sample; clean_rr fills a missed beat and replaces a premature
beat; rr_alternation flags alternation, not slow sinus arrhythmia."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions.get_rr import get_rr                  # noqa: E402
from functions.clean_rr import clean_rr               # noqa: E402
from functions.rr_alternation import rr_alternation   # noqa: E402

FS = 250.0


def _beats(n_sec, seed):
    """Beat times (s): 70 bpm with a 0.25-Hz respiratory modulation and jitter."""
    rng = np.random.default_rng(seed)
    t, out = 0.5, []
    while t < n_sec - 1:
        out.append(t)
        t += 0.857 + 0.05 * np.sin(2 * np.pi * 0.25 * t) + 0.01 * rng.standard_normal()
    return np.array(out)


def _ecg(beats, n, seed):
    """P, Q, R, S, T Gaussian waves at each beat, baseline wander and noise."""
    rng = np.random.default_rng(seed)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    for b in beats:
        for mu, sd, a in ((-0.2, 0.025, 0.15), (-0.03, 0.01, -0.1), (0, 0.01, 1.2),
                          (0.03, 0.01, -0.25), (0.25, 0.04, 0.3)):
            x += a * np.exp(-(tt - b - mu) ** 2 / (2 * sd ** 2))
    return x + 0.1 * np.sin(2 * np.pi * 0.25 * tt) + 0.02 * rng.standard_normal(n)


def _ppg(beats, n, seed):
    """Blood-volume pulse: fast rise from each onset, slow decay."""
    rng = np.random.default_rng(seed)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    for b in beats:
        u = tt - b
        m = u > 0
        x[m] += (u[m] / 0.12) ** 2 * np.exp(-2 * (u[m] / 0.12 - 1)) * np.exp(-u[m] / 0.6)
    return x + 0.01 * rng.standard_normal(n)


def _match(found, true, tol):
    """Error of each true beat's closest detection (s)."""
    return np.array([np.min(np.abs(found - t)) for t in true])


@pytest.mark.parametrize('sign', [1, -1])
def test_ecg_beats(sign, capsys):
    beats = _beats(120, 1)
    n = int(120 * FS)
    rr, rr_t, peaks, sig, _, pol, hr = get_rr(sign * _ecg(beats, n, 2), np.arange(n) / FS * 1000,
                                              {'fs': FS, 'heart_signal': 'ecg'})
    assert pol > 0                                    # inverted lead flipped
    assert rr_t.size == beats.size - 1                # every beat, the first dropped
    assert np.max(_match(rr_t, beats[1:], 0.01)) < 0.004
    np.testing.assert_allclose(rr, np.diff(beats), atol=0.003)
    # the peak samples themselves on the true R waves (rr_t is refined from them)
    assert np.max(_match(peaks / FS, beats[1:], 0.01)) < 0.004 + 0.5 / FS


@pytest.mark.parametrize('sign', [1, -1])
def test_ppg_onsets(sign, capsys):
    beats = _beats(120, 3)
    n = int(120 * FS)
    rr, rr_t, *_ , pol, _ = get_rr(sign * _ppg(beats, n, 4), np.arange(n) / FS * 1000,
                                   {'fs': FS, 'heart_signal': 'ppg'})
    assert pol == sign                                 # light-intensity PPG detected
    assert abs(rr_t.size - (beats.size - 1)) <= 1
    # each detection sits at the same distance from its nearest synthetic
    # onset (the valley of the band-passed pulse), so the intervals are right
    dt = np.array([r - beats[np.argmin(np.abs(beats - r))] for r in rr_t])
    assert np.mean(np.abs(dt) < 0.3) > 0.95
    dt = dt[np.abs(dt) < 0.3]
    assert np.std(dt) < 0.005


def test_seconds_refused():
    with pytest.raises(ValueError, match='seconds'):
        get_rr(np.zeros(1000), np.arange(1000) / FS, {'fs': FS, 'heart_signal': 'ecg'})


def test_clean_rr_missed_and_premature(capsys):
    beats = _beats(300, 5)
    rr = np.diff(beats)
    t = beats[1:].copy()
    # a missed beat: merge intervals 50 and 51
    rr_m = np.delete(rr, 51)
    rr_m[50] = rr[50] + rr[51]
    t_m = np.delete(t, 50)
    nn, nn_t, _, bad, interp = clean_rr(t_m, rr_m, None, np.arange(rr_m.size), verbose=False)
    assert interp.sum() == 1 and not bad.any()
    assert abs(nn_t[interp][0] - (t_m[49] + rr_m[50] / 2)) < 1e-12
    # a premature beat with a full compensatory pause at beat 100
    rr_e = rr.copy()
    rr_e[100] *= 0.7
    rr_e[101] += 0.3 * rr[100]
    nn, nn_t, _, bad, interp = clean_rr(t, rr_e, None, np.arange(rr.size), verbose=False)
    assert nn.size == rr.size and interp.sum() == 1
    assert abs(nn[100] - (rr_e[100] + rr_e[101]) / 2) < 1e-12


def test_rr_alternation():
    rr = 0.8 + 0.06 * np.sin(2 * np.pi * np.arange(300) / 15)    # sinus arrhythmia
    assert rr_alternation(rr) == 0
    rr[::2] *= 0.75                                               # bigeminy
    assert rr_alternation(rr) > 0.9
