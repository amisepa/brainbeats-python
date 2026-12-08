"""The real-time pipeline (brainbeats.stream): beats against the batch get_RR on
the bundled sample ECG (250 Hz and resampled to 130 Hz), the same beats
whatever the chunk size, polarity or timestamp offset; dropouts and NaN
samples; coherence identical to get_hrv_coherence on the same NN intervals
(fed in pieces, and from R-R input); the cleaning rules; no MATLAB emulation
in the module. The full comparison (ds003838, MIT-BIH and its annotations,
timing) is tests/validate_stream.py."""
import ast
import io
import contextlib
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as sg

import synthetic_signals as ss
from brainbeats import stream
from brainbeats.clean_rr import clean_rr
from brainbeats.get_hrv_coherence import get_hrv_coherence
from brainbeats.stream import CoherenceTracker, HeartStream, NNCleaner, QRSDetector
from heart_reference import case_files, load_case, vec

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

SAMPLE = [f for f in case_files('sample') if f.stem == 'sample_ecg']


def beats_of(x, fs, chunk=25, t=None, **kw):
    det = QRSDetector(fs, **kw)
    out = []
    for i in range(0, x.size, chunk):
        out.append(det.push(x[i:i + chunk], None if t is None else t[i:i + chunk])[0])
    out.append(det.flush()[0])
    return np.concatenate(out)


def match(ref, est, tol=0.05):
    j = np.clip(np.searchsorted(est, ref), 1, est.size - 1)
    j = np.where(np.abs(est[j - 1] - ref) <= np.abs(est[j] - ref), j - 1, j)
    ok = np.abs(est[j] - ref) <= tol
    ri, ei = np.flatnonzero(ok), j[ok]
    _, first = np.unique(ei, return_index=True)
    return ri[first], ei[first]


@pytest.fixture(scope='module')
def sample():
    if not SAMPLE:
        pytest.skip('no sample reference file')
    c = load_case(SAMPLE[0])
    rr, rr_t = vec(c['RR']), vec(c['RR_t'])
    return vec(c['x']), float(c['fs']), np.concatenate(([rr_t[0] - rr[0]], rr_t))


def synthetic_ecg(n_sec=150, seed=3, f_mod=0.1, fs=250.0):
    bt = ss.beat_times(n_sec, seed, f_mod)
    return ss.ecg(bt, int(n_sec * ss.FS), seed), bt


# ------------------------------------------------------------------- beats
@pytest.mark.parametrize('rate', [None, 130.0], ids=['250Hz', '130Hz'])
def test_beats_match_batch(sample, rate):
    x, fs, ref = sample
    if rate is not None:
        x = sg.resample_poly(x, 13, 25)              # 250 -> 130 Hz (Polar H10)
        fs = rate
    est = beats_of(x, fs)
    ri, ei = match(ref, est)
    d = np.abs(est[ei] - ref[ri])
    assert ri.size >= 0.99 * ref.size                # the first beat (0.5 s) is in the warm-up
    assert ei.size >= 0.995 * est.size
    lim = (0.2e-3, 1e-3) if rate is None else (1e-3, 5e-3)
    assert np.median(d) < lim[0] and np.percentile(d, 99) < lim[1]


def test_same_beats_whatever_the_chunks(sample):
    x, fs, _ = sample
    x = x[:int(60 * fs)]
    ref = beats_of(x, fs, chunk=x.size)
    for chunk in (1, 7, 73, 1000):
        assert np.array_equal(beats_of(x, fs, chunk=chunk), ref)


def test_inverted_and_offset_ecg(sample):
    x, fs, _ = sample
    ref = beats_of(x, fs)
    assert np.array_equal(beats_of(-x, fs), ref)
    assert np.array_equal(beats_of(x + 1e4, fs), ref) or \
        np.max(np.abs(beats_of(x + 1e4, fs) - ref)) < 1e-6
    t = 1000.0 + np.arange(x.size) / fs              # timestamps as given (LSL clock)
    np.testing.assert_allclose(beats_of(x, fs, t=t), ref + 1000.0, rtol=0, atol=1e-9)


def test_dropout_and_nan_samples():
    x, bt = synthetic_ecg(120)
    fs = ss.FS
    t = np.arange(x.size) / fs
    keep = ~((t >= 50) & (t < 53))                   # 3 s of samples lost, timestamps jump
    est = beats_of(x[keep], fs, t=t[keep])
    assert not np.any((est >= 50) & (est < 53))
    out = bt[(bt > 4) & ((bt < 49.4) | (bt > 53.6))]
    ri, _ = match(out, est, 0.02)
    assert ri.size >= out.size - 1
    y = x.copy()
    y[(t >= 80) & (t < 80.5)] = np.nan               # non-finite samples: a dropout too
    y[int(30 * fs)] = np.nan                         # a single one: skipped
    est = beats_of(y, fs)
    ri, _ = match(bt[(bt > 4) & ((bt < 79.4) | (bt > 81.1))], est, 0.02)
    assert ri.size >= np.sum((bt > 4) & ((bt < 79.4) | (bt > 81.1))) - 1


def test_dropout_gives_a_gap_and_nan_coherence():
    x, bt = synthetic_ecg(200)
    fs = ss.FS
    t = np.arange(x.size) / fs
    keep = ~((t >= 100) & (t < 115))                 # 15 s: windows over it < 85% covered
    hs = HeartStream(fs)
    nt, syn, wins = [], [], []
    for i in range(0, keep.sum(), 50):
        up = hs.push(x[keep][i:i + 50], t[keep][i:i + 50])
        nt.append(up.nn_times); syn.append(up.synthetic); wins += up.coherence
    nt, syn = np.concatenate(nt), np.concatenate(syn)
    assert syn[(nt > 100) & (nt < 116)].sum() >= 10  # the beats lost are synthetic
    over = [w for w in wins if w.start < 100 and w.start + 64 > 116]
    assert over and all(np.isnan(w.score) for w in over)   # windows over it are left out
    assert np.nanmean([w.score for w in wins]) > 3   # a 0.1-Hz rhythm: coherent


# --------------------------------------------------------------- coherence
def nn_of(beats, rule='adaptive'):
    with contextlib.redirect_stdout(io.StringIO()):
        return clean_rr(beats[1:], np.diff(beats), None, np.zeros(beats.size - 1),
                        ectopic_rule=rule, verbose=False)


def test_tracker_matches_get_hrv_coherence():
    rng = np.random.default_rng(0)
    bt = ss.beat_times(400, 5, 0.1)
    bt = np.delete(bt, [100, 101, 102, 250])         # missed beats: gaps clean_rr fills
    nn, nt, _, _, syn = nn_of(bt)
    ref = get_hrv_coherence(nn, nt, syn)
    tr = CoherenceTracker()
    wins, i = [], 0
    while i < nn.size:
        k = int(rng.integers(1, 7))
        wins += tr.add(nt[i:i + k], nn[i:i + k], syn[i:i + k])
        i += k
    assert len(wins) == ref['scores'].size
    for name, key in (('score', 'scores'), ('ratio', 'ratios'), ('freq', 'freqs')):
        np.testing.assert_allclose([getattr(w, name) for w in wins], ref[key], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose([w.center for w in wins], ref['times'], rtol=0, atol=1e-9)


def test_rr_input_matches_batch():
    bt = ss.beat_times(300, 7, 0.1)
    rr = np.diff(bt)
    sec = np.floor(bt[1:]).astype(int)
    nn, nt, _, _, syn = nn_of(bt)
    ref = get_hrv_coherence(nn, nt, syn)
    hs = HeartStream(kind='rr')
    wins = []
    for s_ in np.unique(sec):                        # one notification a second, 50 ms late
        wins += hs.push_rr(rr[sec == s_], s_ + 1.05).coherence
    wins += hs.flush().coherence
    assert len(wins) == ref['scores'].size
    np.testing.assert_allclose([w.score for w in wins], ref['scores'], rtol=1e-9)
    # five notifications lost: a gap of synthetic beats, windows over it left out
    hs = HeartStream(kind='rr')
    nt_, syn_, wins = [], [], []
    for s_ in np.unique(sec):
        if 100 <= s_ < 115:
            continue
        up = hs.push_rr(rr[sec == s_], s_ + 1.05)
        nt_.append(up.nn_times); syn_.append(up.synthetic); wins += up.coherence
    nt_, syn_ = np.concatenate(nt_), np.concatenate(syn_)
    assert syn_[(nt_ > 100) & (nt_ < 116)].sum() >= 10
    over = [w for w in wins if w.start < 100 and w.start + 64 > 116]
    assert over and all(np.isnan(w.score) for w in over)


# ---------------------------------------------------------------- cleaning
def cleaned(beats, amps=None):
    cl = NNCleaner()
    T, V, S = [], [], []
    for i, b in enumerate(beats):
        t, v, s_ = cl.add(b, np.nan if amps is None else amps[i])
        T.append(t); V.append(v); S.append(s_)
    t, v, s_ = cl.flush()
    T.append(t); V.append(v); S.append(s_)
    return np.concatenate(T), np.concatenate(V), np.concatenate(S).astype(bool)


def test_cleaning_rules():
    bt = np.arange(60) * 0.8 + 0.4                   # constant: MAD 0 (floored)
    t, v, s_ = cleaned(bt)
    np.testing.assert_allclose(v, 0.8)
    assert not s_.any() and t.size == bt.size - 1
    bt = ss.beat_times(60, 2)                        # 70 bpm, modulated, jittered
    # a missed beat: one synthetic beat in the middle
    t, v, s_ = cleaned(np.delete(bt, 30))
    assert s_.sum() == 1 and abs(t[s_][0] - 0.5 * (bt[29] + bt[31])) < 1e-9
    # an ectopic beat (short-long pair): replaced by one in the middle
    b = bt.copy()
    b[30] -= 0.3
    t, v, s_ = cleaned(b)
    assert s_.sum() == 1 and abs(t[s_][0] - 0.5 * (bt[29] + bt[31])) < 1e-9
    # a false beat (0.2 s after a real one): removed, the interval kept whole
    t, v, s_ = cleaned(np.sort(np.append(bt, bt[20] + 0.2)))
    np.testing.assert_allclose(t, bt[1:], atol=1e-12)
    np.testing.assert_allclose(v, np.diff(bt), atol=1e-12)
    # a beat of abnormal amplitude: removed, then filled
    amps = 1 + 0.05 * np.random.default_rng(0).standard_normal(bt.size)
    amps[40] = 5.0
    t, v, s_ = cleaned(bt, amps)
    assert s_.sum() == 1 and abs(t[s_][0] - 0.5 * (bt[39] + bt[41])) < 1e-9


# ------------------------------------------------------------ the interface
def test_errors():
    with pytest.raises(ValueError):
        QRSDetector(0)
    with pytest.raises(ValueError):
        QRSDetector(250).push(np.zeros(10), np.zeros(9))
    with pytest.raises(ValueError):
        HeartStream(kind='ecg')
    with pytest.raises(TypeError):
        HeartStream(250, unknown_option=1)
    with pytest.raises(RuntimeError):
        HeartStream(250).push_rr([0.8])
    with pytest.raises(RuntimeError):
        HeartStream(kind='rr').push(np.zeros(10))


def test_no_matlab_emulation():
    """The module to port: NumPy, SciPy and the standard library only."""
    tree = ast.parse(Path(stream.__file__).read_text(encoding='utf-8'))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add('.' if node.level else node.module.split('.')[0])
    assert mods <= {'numpy', 'scipy', 'collections', 'dataclasses', '__future__'}


README = Path(__file__).resolve().parents[1] / 'README.md'


@pytest.mark.skipif(not README.is_file(), reason='no README next to the tests')
def test_readme_example():
    """The real-time example runs after the quick example and prints what it shows."""
    import re
    text = README.read_text(encoding='utf-8')
    quick = re.search(r'## Heart and HRV from an array.*?```python\n(.*?)```', text, re.S)
    m = re.search(r'## Real time.*?```python\n(.*?)```\s+```\n(.*?)```', text, re.S)
    assert quick and m, 'examples not found in README.md'
    code, shown = m.groups()
    ns = {}
    out = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(quick.group(1), 'README quick example', 'exec'), ns)
    with contextlib.redirect_stdout(out):
        exec(compile(code, 'README real-time example', 'exec'), ns)
    num = r'-?\d+(?:\.\d+)?'
    got = [float(v) for v in re.findall(num, out.getvalue())]
    want = [float(v) for v in re.findall(num, shown)]
    assert len(got) == len(want), out.getvalue()
    np.testing.assert_allclose(got, want, rtol=0.01, atol=0.01)
