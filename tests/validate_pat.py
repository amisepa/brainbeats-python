"""Pulse arrival time (PAT) of the PPG on OpenNeuro ds003838, to choose the
default shift of PPG beats when no ECG was recorded.

For each resting recording with an ECG and a finger PPG (the ds003838 parity
references: BB_PARITY_DIR/ds003838/ds_subXXX_ecg.mat and _ppg.mat, same
samples), the R-peaks come from get_rr on the ECG and the PPG beats from
get_rr on the PPG: pulse onsets ('valleys'), steepest points of the upstroke
('upslope') and systolic peaks ('peaks'); estimate_pat pairs each PPG beat with the
preceding R-peak (50-600 ms) and gives the median PAT of the recording.

Prints aggregates only: the distribution of the recordings' medians, and how
far a fixed default (the median of the medians) is from each recording.

    python tests/validate_pat.py
"""
from __future__ import annotations

import os
import sys
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'src'), HERE]

import numpy as np                                          # noqa: E402
from scipy.io import loadmat                                # noqa: E402

from brainbeats.estimate_pat import estimate_pat            # noqa: E402
from brainbeats.get_rr import get_rr                        # noqa: E402
from heart_reference import case_files                      # noqa: E402


def beats(x, fs, **params):
    t = np.arange(x.size) / fs * 1000.0
    return np.asarray(get_rr(np.asarray(x, float), t, dict(fs=fs, **params))[2], float)


def pairs():
    files = {f.stem: f for f in case_files('ds003838')}
    for stem in sorted(files):
        if stem.endswith('_ecg') and stem[:-4] + '_ppg' in files:
            yield files[stem], files[stem[:-4] + '_ppg']


def main():
    rows = []
    for fe, fp in pairs():
        e = loadmat(fe, squeeze_me=True)
        p = loadmat(fp, squeeze_me=True)
        fs = int(e['fs'])
        if int(p['fs']) != fs or np.size(e['x']) != np.size(p['x']):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = beats(e['x'], fs, heart_signal='ecg')
            out = []
            for mode in ('valleys', 'upslope', 'peaks'):
                b = beats(p['x'], fs, heart_signal='ppg', ppg_detect_mode=mode)
                med, _, info = estimate_pat(r, b, fs)
                out += [med, info['iqr'], info['nPaired'] / max(info['nPPG'], 1)]
        rows.append(out)
    a = np.array(rows, float)
    print(f'{len(a)} recordings (ds003838, rest, ECG and finger PPG)')
    for j, mode in ((0, 'onsets (valleys)'), (3, 'upslopes'), (6, 'systolic peaks')):
        med, iqr, paired = a[:, j], a[:, j + 1], a[:, j + 2]
        ok = np.isfinite(med) & (paired >= 0.5)
        m = med[ok]
        q = np.percentile(m, [0, 5, 25, 50, 75, 95, 100])
        d = np.abs(m - np.median(m))
        print(f'\nPPG {mode}: {ok.sum()} recordings with >= 50% of the beats paired')
        print('  recording medians (ms): min {:.0f}, 5% {:.0f}, 25% {:.0f}, median {:.0f}, '
              '75% {:.0f}, 95% {:.0f}, max {:.0f}'.format(*q))
        print(f'  beat-to-beat IQR within a recording (ms): median {np.median(iqr[ok]):.0f}')
        print(f'  a fixed {np.median(m):.0f} ms is off by: median {np.median(d):.0f} ms, '
              f'95% {np.percentile(d, 95):.0f} ms, max {d.max():.0f} ms; '
              f'within 20 ms on {np.mean(d <= 20):.0%}, within 40 ms on {np.mean(d <= 40):.0%}')
    return a


if __name__ == '__main__':
    main()
