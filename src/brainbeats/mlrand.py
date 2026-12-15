"""mlrand - MATLAB RandStream('twister', 'Seed', s) in numpy: the same
numbers for rand, randi and randperm as MATLAB, so that the surrogates of
compute_hep_tf and the permutations of cfa_map are those of MATLAB main.

- rand: MT19937 initialised with init_genrand(seed) (numpy's RandomState
  with an integer seed; MATLAB's seed 0 is 5489), doubles from two 32-bit
  words (53 bits), as numpy's random_sample.
- randi(imax): ceil(u * imax), one double each; randi([a b]): a +
  floor(u * (b - a + 1)).
- randn: by inversion, -sqrt(2) * erfcinv(2 * u), one double each: MATLAB's
  numbers for a stream with 'NormalTransform','Inversion'. MATLAB's default
  (ziggurat) is not reproduced: same distribution, other draws.
- randperm(n): the order that sorts n doubles (stable).
- randperm(n, k), k < n: two algorithms, measured against MATLAB R2026a
  (seeds 1-3000, n up to 5000, every output equal):
    n > 4k  - Fisher-Yates from the end of a virtual 1..n: for t = 0..k-1,
              j = floor(u_t (n - t)), output the value at j and move the
              value at n - t - 1 there; k doubles.
    n <= 4k - a sorted sample drawn sequentially (the smallest index first:
              each from one double by the inverse of the distribution of
              the gap to the next selected index, the last one uniform over
              what is left), each selected value then inserted at a random
              position of the output (inside-out shuffle: j = floor(v_t
              (t + 1))); the two use alternate doubles, 2k in all.
- randperm(n, n): inside-out shuffle of 1..n, n - 1 doubles.

Copyright (C) Cedric Cannard, 2026.
"""
from __future__ import annotations

import numpy as np

__all__ = ['RandStream']


class RandStream:
    """MATLAB RandStream('twister', 'Seed', seed). Indices are 1-based as in
    MATLAB (randi, randperm); subtract 1 for numpy indexing."""

    def __init__(self, seed=0):
        seed = int(seed)
        self.seed = seed
        self._rs = np.random.RandomState(5489 if seed == 0 else seed)

    def rand(self, n=None):
        """n doubles in [0, 1) (a scalar when n is None)."""
        if n is None:
            return float(self._rs.random_sample())
        return self._rs.random_sample(int(n))

    def randn(self, n=None):
        from scipy.special import erfcinv
        return -np.sqrt(2) * erfcinv(2 * self.rand(n))

    def randi(self, imax, n=None):
        """Integers from 1 to imax, or from a to b with imax = (a, b)."""
        u = self.rand(n)
        if np.ndim(imax):
            a, b = imax
            if b < a:
                raise ValueError('randi: the range is empty.')
            k = a + np.floor(u * (b - a + 1))
            return k.astype(np.int64) if n is not None else int(k)
        return (np.ceil(u * imax).astype(np.int64) if n is not None
                else int(np.ceil(u * imax)))

    def randperm(self, n, k=None):
        n = int(n)
        if k is None:
            return np.argsort(self.rand(n), kind='stable').astype(np.int64) + 1
        k = int(k)
        if k < 0 or k > n:
            raise ValueError('randperm: k must be between 0 and n.')
        if k == 0:
            return np.zeros(0, np.int64)
        if k == n:
            u = self.rand(n - 1) if n > 1 else np.zeros(0)
            a = np.arange(1, n + 1, dtype=np.int64)
            for i in range(1, n):            # inside-out
                j = int(u[i - 1] * (i + 1))
                a[i], a[j] = a[j], a[i]
            return a
        if n > 4 * k:
            u = self.rand(k)
            moved = {}
            out = np.empty(k, np.int64)
            for t in range(k):
                i = n - t                     # 1-based position of the last free value
                j = int(u[t] * i)             # 0-based
                out[t] = moved.get(j, j) + 1
                moved[j] = moved.get(i - 1, i - 1)
            return out
        return self._randperm_dense(n, k, self.rand(2 * k))

    @staticmethod
    def _randperm_dense(n, k, u):
        out = np.empty(k, np.int64)
        left, need, last = n, k, 0          # values left after `last`, to draw
        for t in range(k):
            v = u[2 * t]
            if need == 1:
                s = int(v * left)
            else:                           # gap s: P(S >= s+1) = prod (1 - need/(left-i))
                V = 1 - v
                top = left - need
                quot = top / left
                s = 0
                while quot > V:
                    s += 1
                    top -= 1
                    quot = quot * top / (left - s)
            x = last + s + 1
            last = x
            left -= s + 1
            need -= 1
            j = int(u[2 * t + 1] * (t + 1))  # inside-out insertion
            out[t] = out[j]
            out[j] = x
        return out
