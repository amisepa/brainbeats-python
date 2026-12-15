"""Ground truth for the VAR engine of the coupling analysis (var_model) and for
compute_coupling, on a VAR with known couplings (BrainBeats
tests/test_coupling_engine.m).

Model (order 2, as 2-Hz series): E = EEG band power, H = heart period, R =
respiration, E2 = a second EEG band. R -> H and R -> E (common drive), E -> H
(lag 2), H -> E2 (lag 1); no H -> E: its pairwise Granger causality is the
respiratory common drive, the conditional one is zero.
"""
import numpy as np
import pytest

from brainbeats.compute_coupling import compute_coupling
from brainbeats.mlrand import RandStream
from brainbeats.var_model import var_fit, var_order, var_sim, var_spectral, var_ssgc

E, H, R, E2 = range(4)
PAIRS = [(H, E, [R, E2]), (H, E, []), (E, H, [R, E2]), (E, H, []), (R, H, [E, E2]), (H, E2, [E, R]),
         (E2, H, [E, R])]                        # source, target, conditioned on


def model():
    A1, A2 = np.zeros((4, 4)), np.zeros((4, 4))
    w, r = 2 * np.pi * 0.25 / 2, 0.9             # respiration: 0.25 Hz at 2 Hz
    A1[R, R], A2[R, R] = 2 * r * np.cos(w), -r ** 2
    A1[H, H], A1[H, R], A2[H, E] = 0.5, 0.4, 0.3
    A1[E, E], A1[E, R] = 0.7, 0.3
    A1[E2, E2], A1[E2, H] = 0.6, 0.25
    return np.hstack([A1, A2]), np.eye(4)


@pytest.fixture(scope='module')
def true_gc():
    A, V = model()
    out = []
    for s, t, z in PAIRS:
        F, f, chk = var_ssgc(A, V, t, s, z, 256)
        assert chk['dare'] < 1e-10
        assert np.isnan(chk['flat']) or chk['flat'] < 1e-8
        fm = (np.sum(f) - (f[0] + f[-1]) / 2) / 256          # trapezoid mean over [0, pi]
        assert abs(fm - F) <= 1e-6 * max(F, 1e-3)
        assert np.all(np.asarray(f) > -1e-10)
        out.append(F)
    return np.array(out)


def test_exact_gc(true_gc):
    assert true_gc[0] < 1e-12                    # conditional H -> E
    assert true_gc[1] > 0.01                     # pairwise: the common drive
    assert np.all(true_gc[[2, 4, 5]] > 0.02)
    assert true_gc[6] < 1e-12


def test_spectral_measures():
    sp = var_spectral(*model(), 256)
    assert np.abs(sp['dc'].sum(axis=1) - 1).max() < 1e-12
    assert np.abs(sp['gpdc'].sum(axis=0) - 1).max() < 1e-12
    for m, i, j in (('gpdc', E, H), ('dc', E, H), ('gpdc', H, E2), ('dc', H, E2)):
        assert sp[m][i, j].max() < 1e-20         # no link, no path
    assert sp['dc'][E2, E].max() > 1e-4          # indirect path E -> H -> E2
    assert sp['coh'].min() >= -1e-12 and sp['coh'].max() <= 1 + 1e-12 and sp['pcoh'].max() <= 1 + 1e-12
    assert sp['coh'][E, H].max() > 0.05 and sp['pcoh'][E, H].max() > 0.05


@pytest.fixture(scope='module')
def simulated():
    return var_sim(*model(), 200_000, 1, 2000, rng=RandStream(11))[:, :, 0]


def test_against_long_regressions(true_gc, simulated):
    """State-space reduction = regressions of order 40 (independent check)."""
    def rss(rows, target):
        Z = np.concatenate([simulated[rows, 40 - k:-k] for k in range(1, 41)])
        y = simulated[target, 40:]
        G = Z @ Z.T
        b = np.linalg.solve(G, Z @ y)
        return np.mean((y - b @ Z) ** 2)
    for k in (0, 1, 2, 5):
        s, t, z = PAIRS[k]
        F = np.log(rss([t, *z], t) / rss([t, s, *z], t))
        assert abs(F - true_gc[k]) < 0.008


def test_estimation(true_gc, simulated):
    assert int(np.max(var_order(simulated, 8)[0])) == 2
    A, V, _ = var_fit(simulated, 2)
    F = np.array([var_ssgc(A, V, t, s, z)[0] for s, t, z in PAIRS])
    assert np.abs(F - true_gc).max() < 0.006
    X = simulated.copy()
    X[:, 49_999:50_100] = np.nan
    X[1, 119_999:120_003] = np.nan
    Ag, _, info = var_fit(X, 2)
    assert info['nObs'] == X.shape[1] - 2 - 103 - 6
    assert np.abs(Ag - A).max() < 0.01


def test_compute_coupling():
    """E -> H is direct; H -> E, carried by respiration, is not."""
    A, V = model()
    X = var_sim(A, V, 2400, 1, 1000, rng=RandStream(3))[:, :, 0]
    S = {'fs_out': 2, 't': np.arange(X.shape[1]) / 2, 'grid': 'uniform', 'heart': 850 + 10 * X[H],
         'resp': X[[R]], 'resp_source': 'channel', 'bands': np.array([[8., 13]]), 'band_names': ['alpha'],
         'regions': [{'name': 'all', 'chans': np.array([0]), 'labels': ['Cz']}], 'eeg': X[E][None, None],
         'vasc': None, 'vasc_names': [], 'cfa': {'method': 'none'}, 'cfa_method': 'none'}
    out = compute_coupling(S, {'nboot': 40, 'window': np.inf})
    gc = {(r['source'], r['target']): r for r in out['table']
          if r['measure'] == 'GC' and r['model'] == 'conditional' and r['freq'] == 'all'}
    assert gc['alpha', 'heart']['p_F'] < 1e-6 and gc['alpha', 'heart']['p'] < 0.05
    assert gc['heart', 'alpha']['p_F'] > 0.01
    pair = [r for r in out['table'] if r['model'] == 'pairwise' and r['source'] == 'heart'
            and r['measure'] == 'GC' and r['freq'] == 'all']
    assert pair[0]['p_F'] < 1e-3                 # the common drive


def test_random_stream_is_matlabs():
    """rng(3); randi([300 5000], 1, 3) and randn with the inversion transform."""
    u = RandStream(3).rand(3)
    np.testing.assert_array_equal(RandStream(3).randi((300, 5000), 3), 300 + np.floor(u * 4701))
    z = RandStream(3).randn(20000)
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1) < 0.02
