"""get_hrv_coherence against MATLAB main (references written by
tests/matlab/export_coherence_reference.m): the clean NN series of every
heart reference case (sample, ds003838, MIT-BIH) and synthetic series (pure
rhythm, noise, 64.5 s, 60 s, a gap left or filled by clean_rr, rhythms
just outside 0.04-0.26 Hz, NaN intervals, constant NN), with clean_rr's
synthetic intervals where the reference has them. Per-window scores, ratios and peak
frequencies to 1e-9 relative, session values exactly (after MATLAB's
rounding); plus checks on known rhythms that need no reference."""
import warnings

import numpy as np
import pytest

from brainbeats.get_hrv_coherence import get_hrv_coherence
from heart_reference import case_files, load_case, vec

FILES = case_files('coherence')


@pytest.mark.skipif(not FILES, reason='no MATLAB coherence references')
@pytest.mark.parametrize('path', FILES, ids=[p.stem for p in FILES])
def test_coherence_matches_matlab(path):
    c = load_case(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        syn = vec(c['syn']) != 0 if 'syn' in c else None
        py = get_hrv_coherence(vec(c['NN']), vec(c['NN_t']), syn)
    ml = c['coh']
    for k in ('times', 'scores', 'ratios', 'freqs'):
        np.testing.assert_allclose(np.asarray(py[k], float), vec(ml[k]), rtol=1e-9, atol=1e-12,
                                   equal_nan=True, err_msg=k)
    for k in ('score', 'ratio', 'freq'):
        a, b = float(py[k]), float(ml[k])
        assert (np.isnan(a) and np.isnan(b)) or a == b, f'{k}: {a} vs {b}'


def _nn_series(bpm, dur, rhythms, noise_sd, rng):
    t, out = 0.0, []
    while t < dur:
        nn = 60 / bpm + sum(a * np.sin(2 * np.pi * f * t) for f, a in rhythms) \
            + noise_sd * rng.standard_normal()
        out.append(nn)
        t += nn
    nn = np.array(out)
    return nn, np.cumsum(nn)


@pytest.mark.parametrize('f0', [0.05, 0.1, 0.2, 0.25])
@pytest.mark.parametrize('bpm', [60, 90])
def test_pure_rhythm(f0, bpm):
    nn, t = _nn_series(bpm, 300, [(f0, 0.05)], 0, np.random.default_rng(0))
    c = get_hrv_coherence(nn, t)
    # without noise, almost all the power is in the 0.0625-Hz integral
    assert c['score'] > 8
    assert np.max(np.abs(c['freqs'] - f0)) < 0.002


def test_rises_with_rhythm():
    m = []
    for amp in (0, 0.01, 0.02, 0.04, 0.08):
        s = [get_hrv_coherence(*_nn_series(70, 300, [(0.1, amp)], 0.02,
                                           np.random.default_rng(i)))['score'] for i in range(10)]
        m.append(np.mean(s))
    assert np.all(np.diff(m) > 0), m


def test_short_and_gap():
    nn, t = _nn_series(70, 60, [(0.1, 0.03)], 0, np.random.default_rng(0))
    with pytest.warns(UserWarning, match='too short'):
        c = get_hrv_coherence(nn, t)
    assert np.isnan(c['score']) and c['scores'].size == 0
    nn, t = _nn_series(70, 300, [(0.1, 0.03)], 0, np.random.default_rng(0))
    keep = ~((t > 150) & (t <= 165))
    with pytest.warns(UserWarning, match='windows left out'):
        c = get_hrv_coherence(nn[keep], t[keep])
    bad = np.isnan(c['scores'])
    assert bad.any() and not bad.all() and np.all(np.abs(c['times'][bad] - 157.5) < 64)


@pytest.mark.parametrize('f0', [0.02, 0.03, 0.265, 0.28, 0.3])
def test_rhythm_outside_range(f0):
    # the flank of a peak outside 0.04-0.26 Hz is not a coherence peak: it
    # scores below beat-to-beat noise alone
    nn, t = _nn_series(70, 300, [(f0, 0.04)], 0.005, np.random.default_rng(3))
    noise = get_hrv_coherence(*_nn_series(70, 300, [(0.1, 0)], 0.02, np.random.default_rng(3)))
    assert get_hrv_coherence(nn, t)['score'] < noise['score']


def test_constant_and_times():
    with pytest.warns(UserWarning, match='without variability'):
        c = get_hrv_coherence(np.full(400, 0.8), 0.8 * np.arange(1, 401))
    assert np.isnan(c['score']) and np.all(np.isnan(c['scores']))
    t = np.arange(1, 101) * 0.8
    t[11] = t[10]
    with pytest.raises(ValueError, match='increasing'):
        get_hrv_coherence(np.full(100, 0.8), t)
