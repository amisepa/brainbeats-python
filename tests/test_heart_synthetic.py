"""Heart functions on synthetic signals with known beats (no reference files
needed): get_rr finds every beat of an ECG and a PPG, upright or inverted, to a
fraction of a sample; clean_rr fills a missed beat and replaces a premature
beat; rr_alternation flags alternation, not slow sinus arrhythmia."""

import numpy as np
import pytest

from brainbeats.get_rr import get_rr
from brainbeats.clean_rr import clean_rr
from brainbeats.rr_alternation import rr_alternation
from synthetic_signals import FS, beat_times as _beats, ecg as _ecg, ppg as _ppg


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


@pytest.mark.parametrize('sign', [1, -1])
def test_ppg_upslopes(sign, capsys):
    """'upslope': the pulses of 'valleys', each timed later, on its rise and
    before its systolic peak, with intervals closer to the true ones."""
    beats = _beats(120, 3)
    n = int(120 * FS)
    out = {m: get_rr(sign * _ppg(beats, n, 4), np.arange(n) / FS * 1000,
                     {'fs': FS, 'heart_signal': 'ppg', 'ppg_detect_mode': m})
           for m in ('valleys', 'upslope', 'peaks')}
    on, up = out['valleys'][2], out['upslope'][2]
    assert on.size == up.size
    d = (up - on) / FS
    assert d.min() > 0 and 0.03 < np.median(d) < 0.3
    pk = out['peaks'][2]
    assert np.all(pk[np.minimum(np.searchsorted(pk, up), pk.size - 1)][:-1] - up[:-1] < 0.3 * FS)
    err = {}
    for m in ('valleys', 'upslope'):
        t = out[m][1]
        lag = t - beats[np.searchsorted(beats, t) - 1]
        err[m] = np.std(lag)
    assert err['upslope'] < err['valleys']


def test_ppg_detect_mode_checked():
    n = int(60 * FS)
    with pytest.raises(ValueError, match='ppg_detect_mode'):
        get_rr(_ppg(_beats(60, 3), n, 4), np.arange(n) / FS * 1000,
               {'fs': FS, 'heart_signal': 'ppg', 'ppg_detect_mode': 'upslopes'})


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
