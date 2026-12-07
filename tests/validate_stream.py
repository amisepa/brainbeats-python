"""Validation of the real-time pipeline (brainbeats.stream) against the batch one.

Run on the full reference set (BrainBeats-validation/python_parity, see
heart_reference.py; MIT-BIH annotations from PhysioNet's mitdb next to
BrainBeats, as export_heart_reference.m expects), from the repository root:

    python tests/validate_stream.py            # all parts, 8 processes
    python tests/validate_stream.py timing     # timing only (one process)

Parts:
  beats      streaming R peaks vs the MATLAB reference beats (the batch get_RR),
             ECG at its own rate and resampled to 130 Hz (Polar H10): share of
             batch beats found (within 50 ms) and of streaming beats that are
             batch beats, time differences;
  mitdb      both vs the MIT-BIH reference annotations (150-ms window, EC57),
             first and last 5 s left out;
  coherence  streaming coherence (detector, cleaner, tracker) vs
             get_hrv_coherence on the batch NN (clean_rr, 'adaptive'), window by
             window; also the batch with clean_rr 'ratio' vs 'adaptive', the
             share due to the ectopic rule;
  rr         R-R input as a Polar H10 sends it (1/1024 s, one notification a
             second, 20-150 ms late), with 5 notifications lost at 60 s;
  dropout    three 2-5 s dropouts in each ECG (samples missing, timestamps
             jump): beats outside them vs batch, beats inside them;
  timing     time per push (0.1-s chunks at 1000 Hz, 73 samples at 130 Hz) and
             per coherence window.
"""
from __future__ import annotations

import io
import os
import zlib
import sys
import time
import warnings
import contextlib
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'src'), HERE]

import numpy as np                                   # noqa: E402
from scipy import signal as sg                       # noqa: E402

from heart_reference import case_files, load_case, vec, REF_ROOT   # noqa: E402
from brainbeats.clean_rr import clean_rr             # noqa: E402
from brainbeats.get_hrv_coherence import get_hrv_coherence   # noqa: E402
from brainbeats.stream import HeartStream, QRSDetector, CoherenceTracker   # noqa: E402

MITDB = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'mitdb',
                     'mit-bih-arrhythmia-database-1.0.0')
BEAT_SYMBOLS = set('NLRBAaJSVrFejnE/fQ?')


# ------------------------------------------------------------------ helpers
def stream_beats(x, fs, chunk=0.1, t=None, **kw):
    det = QRSDetector(fs, **kw)
    n = max(1, int(round(chunk * fs)))
    out = []
    for i in range(0, x.size, n):
        tt, _ = det.push(x[i:i + n], None if t is None else t[i:i + n])
        out.append(tt)
    out.append(det.flush()[0])
    return np.concatenate(out)


def match(ref, est, tol):
    """Nearest-neighbor matching within tol: indices into ref and est, one-to-one."""
    if ref.size == 0 or est.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    j = np.clip(np.searchsorted(est, ref), 1, est.size - 1)
    j = np.where(np.abs(est[j - 1] - ref) <= np.abs(est[j] - ref), j - 1, j)
    ok = np.abs(est[j] - ref) <= tol
    ri, ei = np.flatnonzero(ok), j[ok]
    _, first = np.unique(ei, return_index=True)
    return ri[first], ei[first]


def ref_beats(c):
    rr, rr_t = vec(c['RR']), vec(c['RR_t'])
    return np.concatenate(([rr_t[0] - rr[0]], rr_t)) if rr_t.size else np.zeros(0)


def batch_nn(beats, rule='adaptive'):
    rr = np.diff(beats)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nn, nt, _, _, syn = clean_rr(beats[1:], rr, None, np.zeros(rr.size),
                                     ectopic_rule=rule, verbose=False)
    return nn, nt, syn


def batch_coherence(nn, nt, syn):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return get_hrv_coherence(nn, nt, syn)


def compare_windows(stream_wins, coh, by_index=False):
    """|stream - batch| score of the windows both have: same start time, or the
    same rank (R-R input, whose clock is shifted by a constant)."""
    if not stream_wins or coh['scores'].size == 0:
        return np.zeros(0), 0, 0
    starts = coh['times'] - 32 + 0.25
    if by_index:
        st = dict(enumerate(w.score for w in stream_wins))
        keys = range(starts.size)
    else:
        st = {round(w.start, 6): w.score for w in stream_wins}
        keys = [round(s0, 6) for s0 in starts]
    d, nan_mis = [], 0
    for s0, b in zip(keys, coh['scores']):
        a = st.get(s0)
        if a is None:
            continue
        if np.isnan(a) != np.isnan(b):
            nan_mis += 1
        elif not np.isnan(a):
            d.append(abs(a - b))
    return np.asarray(d), nan_mis, len(starts)


def run_stream(x, fs, kind='ecg', t=None, chunk=0.1, anchor=None):
    hs = HeartStream(fs, kind, coherence_anchor=anchor)
    n = max(1, int(round(chunk * fs)))
    beats, nt, nv, ns, wins = [], [], [], [], []
    for i in range(0, x.size, n):
        up = hs.push(x[i:i + n], None if t is None else t[i:i + n])
        beats.append(up.beats); nt.append(up.nn_times); nv.append(up.nn)
        ns.append(up.synthetic); wins += up.coherence
    up = hs.flush()
    beats.append(up.beats); nt.append(up.nn_times); nv.append(up.nn)
    ns.append(up.synthetic); wins += up.coherence
    return (np.concatenate(beats), np.concatenate(nt), np.concatenate(nv),
            np.concatenate(ns).astype(bool), wins)


def ecg_cases(parts=('sample', 'ds003838', 'mitdb')):
    out = []
    for part in parts:
        for f in case_files(part):
            c = load_case(f)
            if c.get('kind') != 'ecg' or np.size(c.get('err', [])) or c.get('opts'):
                continue
            if f.stem in ('sample_ecg_nan', 'sample_ecg_nan_ends'):
                continue                     # NaN samples: the dropout part covers them
            out.append((part, str(f)))
    return out


# -------------------------------------------------------------- per recording
def one_recording(arg):
    part, path = arg
    warnings.simplefilter('ignore')
    c = load_case(path)
    name = os.path.splitext(os.path.basename(path))[0]
    x, fs = vec(c['x']), float(c['fs'])
    ref = ref_beats(c)
    res = {'part': part, 'name': name, 'fs': fs, 'minutes': x.size / fs / 60, 'n_ref': ref.size}
    # beats at the recording's rate and at 130 Hz
    for tag, rate in (('native', fs), ('130', 130.0)):
        if tag == '130':
            up, down = 130, int(round(fs))
            g = np.gcd(up, down)
            xr = sg.resample_poly(x, up // g, down // g)
        else:
            xr = x
        est = stream_beats(xr, rate)
        ri, ei = match(ref, est, 0.05)
        d = est[ei] - ref[ri]
        res[f'beats_{tag}'] = (ri.size / max(ref.size, 1), ei.size / max(est.size, 1),
                               np.median(np.abs(d)) if d.size else np.nan,
                               np.percentile(np.abs(d), 99) if d.size else np.nan, est.size)
    # MIT-BIH annotations
    if part == 'mitdb' and os.path.isdir(MITDB):
        import wfdb
        rec = name.split('_')[1]
        ann = wfdb.rdann(os.path.join(MITDB, rec), 'atr')
        truth = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS]) / 360.0
        lo, hi = 5.0, x.size / fs - 5.0
        tr = truth[(truth >= lo) & (truth <= hi)]
        est = stream_beats(x, fs)
        for key, b in (('mit_batch', ref), ('mit_stream', est)):
            b = b[(b >= lo - 0.15) & (b <= hi + 0.15)]
            ri, ei = match(tr, b, 0.15)
            res[key] = (ri.size, tr.size - ri.size, b.size - ei.size)
    # coherence: the whole streaming pipeline vs the batch NN
    if ref.size > 20 and ref[-1] - ref[0] > 70:
        nn, nt, syn = batch_nn(ref)
        coh = batch_coherence(nn, nt, syn)
        _, _, _, _, wins = run_stream(x, fs, anchor=nt[0])
        res['coh_stream'] = compare_windows(wins, coh)
        nn2, nt2, syn2 = batch_nn(ref, 'ratio')
        tr = CoherenceTracker(nt[0])
        res['coh_ratio'] = compare_windows(tr.add(nt2, nn2, syn2), coh)
        # R-R input, H10-like: 1/1024 s, one notification a second, late by 20-150 ms
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        rr = np.round(np.diff(ref) * 1024) / 1024
        bt = ref[0] + np.concatenate(([0.0], np.cumsum(rr)))
        sec = np.floor(bt[1:]).astype(int)
        for tag, lost in (('rr', ()), ('rr_lost', tuple(range(60, 65)))):
            hs = HeartStream(kind='rr')
            w = []
            for s_ in np.unique(sec):
                if s_ in lost:
                    continue
                k = sec == s_
                w += hs.push_rr(rr[k], s_ + 1 + rng.uniform(0.02, 0.15)).coherence
            w += hs.flush().coherence
            res[f'coh_{tag}'] = compare_windows(w, coh, by_index=True)
    # dropouts: three of 2-5 s, samples missing, timestamps jump
    rng = np.random.default_rng(zlib.crc32(name.encode()) + 1)
    T = x.size / fs
    if T > 60:
        t_all = np.arange(x.size) / fs
        keep = np.ones(x.size, bool)
        drops = []
        for k in range(3):
            a = rng.uniform(20 + k * (T - 40) / 3, 20 + (k + 1) * (T - 40) / 3 - 6)
            b = a + rng.uniform(2, 5)
            drops.append((a, b))
            keep[(t_all >= a) & (t_all < b)] = False
        est = stream_beats(x[keep], fs, t=t_all[keep])
        inside = np.zeros(est.size, bool)
        near = np.zeros(ref.size, bool)
        for a, b in drops:
            inside |= (est >= a) & (est < b)
            near |= (ref >= a - 0.6) & (ref < b + 0.6)
        r_out = ref[~near]
        e_out = est[~inside]
        ri, ei = match(r_out, e_out, 0.05)
        res['dropout'] = (ri.size / max(r_out.size, 1), int(inside.sum()))
    return res


# ------------------------------------------------------------------- timing
def timing():
    """Per-push and per-window times, one process, on two recordings."""
    out = []
    files = [f for f in case_files('ds003838') if f.stem.endswith('_ecg')][:4]
    for rate, chunk in ((1000.0, 100), (130.0, 73)):
        per_push = []
        for f in files:
            c = load_case(f)
            x, fs = vec(c['x']), float(c['fs'])
            if rate != fs:
                g = np.gcd(int(rate), int(fs))
                x = sg.resample_poly(x, int(rate) // g, int(fs) // g)
            hs = HeartStream(rate)
            for i in range(0, x.size, chunk):
                t0 = time.perf_counter()
                hs.push(x[i:i + chunk])
                per_push.append(time.perf_counter() - t0)
        p = np.asarray(per_push) * 1e3
        out.append(f'push, {rate:g} Hz in chunks of {chunk} samples ({chunk / rate * 1e3:.0f} ms): '
                   f'median {np.median(p):.3f} ms, 99th percentile {np.percentile(p, 99):.3f} ms, '
                   f'max {p.max():.2f} ms ({p.size} pushes; real time: {np.median(p) / (chunk / rate * 1e3) * 100:.2f}% of one core)')
    tr = CoherenceTracker()
    nt = np.cumsum(0.85 + 0.05 * np.sin(np.arange(2000) * 0.3))
    nv = np.diff(np.concatenate(([0.0], nt)))
    tr.add(nt[:200], nv[:200])
    ts = []
    for i in range(200, 2000, 6):
        t0 = time.perf_counter()
        w = tr.add(nt[i:i + 6], nv[i:i + 6])
        dt = time.perf_counter() - t0
        if w:
            ts.append(dt / len(w))
    ts = np.asarray(ts) * 1e3
    out.append(f'coherence window: median {np.median(ts):.3f} ms, max {ts.max():.3f} ms ({ts.size} windows)')
    return out


# --------------------------------------------------------------------- main
def summarize(results):
    lines = []
    for part in ('sample', 'ds003838', 'mitdb'):
        R = [r for r in results if r['part'] == part]
        if not R:
            continue
        lines.append(f'== {part}: {len(R)} recordings, {sum(r["minutes"] for r in R):.0f} min, '
                     f'{sum(r["n_ref"] for r in R)} batch beats')
        for tag in ('native', '130'):
            B = np.array([r[f'beats_{tag}'] for r in R], float)
            lines.append(f'  beats ({"own rate" if tag == "native" else "130 Hz"}): batch beats found '
                         f'median {np.median(B[:, 0]):.4f} (min {B[:, 0].min():.4f}), streaming beats '
                         f'that are batch beats median {np.median(B[:, 1]):.4f} (min {B[:, 1].min():.4f}); '
                         f'|dt| median of medians {1e3 * np.nanmedian(B[:, 2]):.3f} ms, '
                         f'99th percentiles: median {1e3 * np.nanmedian(B[:, 3]):.2f} ms, '
                         f'max {1e3 * np.nanmax(B[:, 3]):.2f} ms')
            worst = sorted(R, key=lambda r: min(r[f'beats_{tag}'][:2]))[:3]
            lines.append('    lowest: ' + ', '.join(
                f'{r["name"]} {r[f"beats_{tag}"][0]:.3f}/{r[f"beats_{tag}"][1]:.3f}' for r in worst))
        if any('mit_batch' in r for r in R):
            for key in ('mit_batch', 'mit_stream'):
                tp, fn, fp = np.sum([r[key] for r in R if key in r], axis=0)
                lines.append(f'  MIT-BIH annotations, {key[4:]}: Se {tp / (tp + fn):.4f}, '
                             f'PPV {tp / (tp + fp):.4f} (TP {tp}, FN {fn}, FP {fp})')
        for key, what in (('coh_stream', 'streaming pipeline'),
                          ('coh_ratio', "batch, clean_rr 'ratio'"),
                          ('coh_rr', 'R-R input (H10-like)'),
                          ('coh_rr_lost', 'R-R input, 5 notifications lost')):
            C = [r[key] for r in R if key in r]
            if not C:
                continue
            d = np.concatenate([c_[0] for c_ in C])
            mis, tot = sum(c_[1] for c_ in C), sum(c_[2] for c_ in C)
            lines.append(f'  coherence score, {what} vs batch: {d.size} windows of {tot} '
                         f'(left out by one only: {mis}); |diff| median {np.median(d):.1e}, '
                         f'95th percentile {np.percentile(d, 95):.3f}, max {d.max():.3f}; '
                         f'identical (< 1e-9): {np.mean(d < 1e-9):.3f}')
        D = np.array([r['dropout'] for r in R if 'dropout' in r], float)
        if D.size:
            lines.append(f'  dropouts: batch beats found outside them median {np.median(D[:, 0]):.4f} '
                         f'(min {D[:, 0].min():.4f}); streaming beats inside them: {int(D[:, 1].sum())}')
    return lines


def main():
    if not REF_ROOT.is_dir():
        sys.exit(f'Reference set not found: {REF_ROOT}')
    what = sys.argv[1:]
    if what != ['timing']:
        cases = ecg_cases()
        with ProcessPoolExecutor(8) as ex:
            results = list(ex.map(one_recording, cases))
        for line in summarize(results):
            print(line)
    if not what or 'timing' in what:
        for line in timing():
            print(line)


if __name__ == '__main__':
    main()
