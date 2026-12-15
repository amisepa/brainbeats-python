"""Ground truth for compute_comod (brain-heart comodulation coherence), after
BrainBeats tests/test_comod.m.

20 min, 250 Hz, 8 channels of 1/f noise (regions A = channels 0-3, B = 4-7), a
respiration channel, an ECG-like channel, and planted links:
  alpha (10 Hz, A): envelope driven by an LF rhythm that reaches the heart period
      3 s later                                  -> PCOH LF significant, lag ~ +3 s
  delta (3 Hz, A): envelope and heart period share an LF rhythm at lag 0
                                                 -> PCOH LF significant, lag ~ 0
      (at the closing beat, nn_stamp 'end', the lag grows by about half a beat)
  theta (6 Hz, B): envelope driven by respiration 1.5 s later, which also drives
      the heart period 1 s later (common driver) -> COH HF significant, little of it
      left in PCOH HF
  beta (20 Hz, B): envelope leads the heart period's HF part by 3 s
                                                 -> PCOH HF significant, lag ~ +3 s
  beta (20 Hz, A): envelope follows the heart period's LF part 2 s later
                                                 -> PCOH LF significant, lag ~ -2 s
ECG reference: coherent with the heart period at a lag near 0. Then the same
without any link: nothing after correction. Last, one link alone among 32 tests
passes the correction, and degraded inputs give results instead of errors.
The random numbers are NumPy's (the checks are statistical, as in MATLAB).
"""
import numpy as np
import pytest

from brainbeats.compute_comod import compute_comod
from brainbeats.mlsignal import interp1

FS = 250
OPT = {'regions': [{'name': 'A', 'chans': np.arange(4)}, {'name': 'B', 'chans': np.arange(4, 8)}],
       'bands': [[2, 4], [4.5, 8], [8.5, 12.5], [15, 25]], 'band_names': ['delta', 'theta', 'alpha', 'beta'],
       'nnull': 200}
DELTA, THETA, ALPHA, BETA = range(4)


def bandnoise(rng, n, band):
    F = np.fft.fft(rng.standard_normal(n))
    f = np.arange(n) * FS / n
    f = np.minimum(f, FS - f)
    F[(f < band[0]) | (f > band[1])] = 0
    x = np.fft.ifft(F).real
    return x / x.std(ddof=1)


def pinknoise(rng, m, n):
    F = np.fft.fft(rng.standard_normal((m, n)), axis=1)
    f = np.arange(n) / n
    f = np.maximum(np.minimum(f, 1 - f), 1 / n)
    X = np.fft.ifft(F / np.sqrt(f), axis=1).real
    return X / X.std(axis=1, ddof=1, keepdims=True)


def delay(x, d):
    k = round(d * FS)
    return np.concatenate([np.full(k, x[0]), x[:-k]])


def beats_of(per, t):
    ph = np.cumsum(1 / per) / FS
    bt = interp1(ph, t, np.arange(np.ceil(ph[0]), np.floor(ph[-1]) + 1))
    return bt[1:], np.diff(bt), bt


def zscore(x):
    return (x - x.mean()) / x.std(ddof=1)


def simulate(rng, planted):
    n = 20 * 60 * FS
    t = np.arange(n) / FS
    fr = np.clip(0.25 + 0.04 * bandnoise(rng, n, (0.002, 0.03)), 0.16, 0.38)
    resp = np.sin(2 * np.pi * np.cumsum(fr) / FS) * (1 + 0.2 * bandnoise(rng, n, (0.002, 0.03)))
    hf = bandnoise(rng, n, (0.15, 0.4))
    lf, lf0 = bandnoise(rng, n, (0.04, 0.15)), bandnoise(rng, n, (0.04, 0.15))
    per = (0.85 + 0.03 * delay(resp, 1) + planted * (0.03 * delay(lf, 3) + 0.03 * lf0 + 0.02 * delay(hf, 3))
           + 0.015 * bandnoise(rng, n, (0.01, 0.4)))
    nn_t, nn, bt = beats_of(per, t)
    hz = zscore(delay(per - 0.03 * delay(resp, 1), 2))
    X = pinknoise(rng, 8, n)
    X[:4] += 2 * np.exp(0.5 * planted * lf) * bandnoise(rng, n, (9, 11)) \
        + 2 * np.exp(0.5 * planted * lf0) * bandnoise(rng, n, (2.5, 3.5))
    X[4:] += 2 * np.exp(0.5 * delay(resp, 1.5)) * bandnoise(rng, n, (5, 7))
    X[:4] += np.exp(0.5 * planted * hz) * bandnoise(rng, n, (19, 21))
    X[4:] += np.exp(0.5 * planted * hf) * bandnoise(rng, n, (19, 21))
    ecg = 0.05 * rng.standard_normal(n)
    bi = np.round(bt * FS).astype(int)
    bi = bi[(bi > 9) & (bi < n - 11)]
    for k in range(-5, 6):                                # QRS-like spikes
        ecg[bi + k] += np.exp(-k ** 2 / 4)
    return X, nn_t, nn, resp, ecg


def row(tb, region, band, measure, freq):
    hit = [r for r in tb if (r['region'], r['band'], r['measure'], r['freq']) == (region, band, measure, freq)]
    assert len(hit) == 1
    return hit[0]


@pytest.fixture(scope='module')
def planted():
    X, nn_t, nn, resp, ecg = simulate(np.random.default_rng(21), True)
    out = compute_comod(X, FS, nn_t, nn, {'signal': resp}, {**OPT, 'ecg': ecg})
    end = compute_comod(X, FS, nn_t, nn, {'signal': resp}, {**OPT, 'nn_stamp': 'end', 'nnull': 20})
    return out, end


def test_planted_links(planted):
    out, end = planted
    tb = out['table']

    def g(*k):
        return row(tb, *k)
    assert g('A', 'alpha', 'PCOH', 'LF')['p'] < .01
    assert abs(g('A', 'alpha', 'LAG', 'LF')['value'] - 3) < 1.5
    assert g('A', 'delta', 'PCOH', 'LF')['p'] < .01
    assert abs(g('A', 'delta', 'LAG', 'LF')['value']) < 0.4
    assert g('B', 'theta', 'COH', 'HF')['p'] < .01      # common respiratory drive
    assert g('B', 'theta', 'PCOH', 'HF')['value'] < 0.2 * g('B', 'theta', 'COH', 'HF')['value']
    assert g('A', 'beta', 'PCOH', 'LF')['p'] < .01
    assert abs(g('A', 'beta', 'LAG', 'LF')['value'] + 2) < 1.5
    assert g('B', 'beta', 'PCOH', 'HF')['p'] < .01 and g('B', 'beta', 'PCOH', 'HF')['value'] > .1
    assert abs(g('B', 'beta', 'LAG', 'HF')['value'] - 3) < 1
    assert g('A', 'alpha', 'LAG', 'LF')['lo'] > 0 and g('A', 'beta', 'LAG', 'LF')['hi'] < 0
    pc = out['band']['p_corr']
    assert np.all(pc[:4, ALPHA, 0] < .05) and not np.any(pc[4:, ALPHA, 0] < .05)
    assert np.all(out['band']['lag_hi'][:4, BETA, 0] < 0)
    assert g('ECG channel', 'alpha', 'PCOH', 'LF')['p'] < .05
    assert abs(g('ECG channel', 'alpha', 'LAG', 'LF')['value']) < 0.3
    lag_end = row(end['table'], 'A', 'delta', 'LAG', 'LF')['value']
    assert abs(lag_end - g('A', 'delta', 'LAG', 'LF')['value'] - 0.425) < 0.175


def test_outputs(planted):
    out = planted[0]
    nc, nf = out['carriers'].size, out['f'].size
    assert out['coh'].shape == (8, nc, nf) and out['coh'].dtype == np.float32
    assert out['band']['coh_p'].shape == (8, 4, 2) and out['chan']['lag'].shape == (8, nc, 2)
    assert out['ecg_ref']['pcoh'].shape == (nc, 2)
    assert out['cond_names'] == ['resp', 'breath_amp', 'breath_rate']
    assert 13 < out['breath_rate'] < 17
    tb = out['table']
    for meas in ('COH', 'PCOH'):                          # p_corr in both families
        assert all(np.isfinite(r['p_corr']) for r in tb if r['measure'] == meas and r['region'] != 'ECG channel')


def test_no_link():
    X, nn_t, nn, resp, _ = simulate(np.random.default_rng(22), False)
    out = compute_comod(X, FS, nn_t, nn, {'signal': resp}, OPT)
    pc = [r for r in out['table'] if r['measure'] == 'PCOH']
    assert not any(r['p_corr'] < .05 for r in pc)
    assert not np.any(out['band']['p_corr'] < .05)


@pytest.fixture(scope='module')
def one_link():
    rng = np.random.default_rng(5)
    n = 10 * 60 * FS
    t = np.arange(n) / FS
    lf = bandnoise(rng, n, (0.04, 0.15))
    per = 0.85 + 0.03 * lf + 0.02 * bandnoise(rng, n, (0.01, 0.4))
    nn_t, nn, _ = beats_of(per, t)
    X = pinknoise(rng, 4, n)
    X[1] += 2 * np.exp(0.6 * lf) * bandnoise(rng, n, (9, 12))
    resp = bandnoise(rng, n, (0.2, 0.3))
    o = {'regions': [{'name': f'r{k + 1}', 'chans': [k]} for k in range(4)]}
    return X, nn_t, nn, resp, t, o


def test_one_link_among_32(one_link):
    X, nn_t, nn, resp, _, o = one_link
    tb = compute_comod(X, FS, nn_t, nn, {'signal': resp}, o)['table']
    assert row(tb, 'r2', 'alpha', 'PCOH', 'LF')['p_corr'] < .05


@pytest.mark.parametrize('case', ['gaps and proxy with holes', 'flat respiration', 'one band above 28 Hz'])
def test_degraded_inputs(one_link, case):
    X, nn_t, nn, resp, t, o = one_link
    X = X.copy()
    X[2] = 0                                              # flat channel
    n = X.shape[1]
    for k in range(25 * FS, n - FS, 25 * FS):             # 0.5-s gaps every 25 s
        X[:, k - 1:k + FS // 2] = np.nan
    tp, zp = nn_t.copy(), np.interp(nn_t, t, resp)
    zp[24::25] = np.nan
    tp[49] = np.nan                                       # beat proxy with holes
    r = {'series': zp, 't': tp, 'names': ['ecg']}
    o = {**o, 'nnull': 50}
    if case == 'flat respiration':
        r = {'signal': np.zeros(n)}
    if case == 'one band above 28 Hz':
        o.update(bands=[[30, 45]], band_names=['gamma'])
    d = compute_comod(X, FS, nn_t, nn, r, o)
    assert np.all(np.isnan(d['chan']['pcoh'][2])) and np.all(np.isfinite(d['chan']['pcoh'][1]))
    assert d['K'] >= 15 and len(d['cond_names']) == (case != 'flat respiration')
    if case != 'one band above 28 Hz':
        assert row(d['table'], 'r2', 'alpha', 'PCOH', 'LF')['value'] > .1
