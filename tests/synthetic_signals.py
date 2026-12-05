"""Synthetic heart signals with known beats, for the tests."""
import numpy as np

FS = 250.0


def beat_times(n_sec, seed, f_mod=0.25):
    """Beat times (s): 70 bpm with a modulation at f_mod Hz (0.25: respiratory) and jitter."""
    rng = np.random.default_rng(seed)
    t, out = 0.5, []
    while t < n_sec - 1:
        out.append(t)
        t += 0.857 + 0.05 * np.sin(2 * np.pi * f_mod * t) + 0.01 * rng.standard_normal()
    return np.array(out)


def ecg(beats, n, seed):
    """P, Q, R, S, T Gaussian waves at each beat, baseline wander and noise."""
    rng = np.random.default_rng(seed)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    for b in beats:
        for mu, sd, a in ((-0.2, 0.025, 0.15), (-0.03, 0.01, -0.1), (0, 0.01, 1.2),
                          (0.03, 0.01, -0.25), (0.25, 0.04, 0.3)):
            x += a * np.exp(-(tt - b - mu) ** 2 / (2 * sd ** 2))
    return x + 0.1 * np.sin(2 * np.pi * 0.25 * tt) + 0.02 * rng.standard_normal(n)


def ppg(beats, n, seed):
    """Blood-volume pulse: fast rise from each onset, slow decay."""
    rng = np.random.default_rng(seed)
    tt = np.arange(n) / FS
    x = np.zeros(n)
    for b in beats:
        u = tt - b
        m = u > 0
        x[m] += (u[m] / 0.12) ** 2 * np.exp(-2 * (u[m] / 0.12 - 1)) * np.exp(-u[m] / 0.6)
    return x + 0.01 * rng.standard_normal(n)
