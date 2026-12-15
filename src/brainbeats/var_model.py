"""var_model - Vector autoregressive models with exogenous inputs (VARX) for
the brain-heart coupling analysis, and their Granger causality.

Python port of BrainBeats var_design.m, var_fit.m, var_order.m, var_sim.m,
var_spectral.m and var_ssgc.m:

    var_design    lagged regressors, and the regressors of each equation
    var_fit       least-squares fit on series with gaps (NaN), lags per equation
    var_order     orders by BIC and AIC; own, cross and input lags per equation
    var_sim       simulation (MATLAB's uniform stream; Gaussian by inversion)
    var_spectral  coherence, partial coherence, directed coherence, GPDC
    var_ssgc      Granger causality, time domain and spectral, by state space
                  (Barnett & Seth, 2015)

Conventions as in MATLAB: X is (nVar, nSamples), NaN = missing; A is
(nVar, nVar * p), [A1 ... Ap]; V is the innovation covariance. Variables and
time points ('rows') are 0-based.

Same algorithms, computed differently where it costs less (results equal to
rounding, tests/test_coupling_parity.py):
  - var_order compares its models on the triangular factor of all regressors
    instead of the full series;
  - var_ssgc's transfer functions use the companion structure of the model (an
    nVar-square solve per frequency instead of an (nVar * p)-square one), and
    var_ssgc_batch treats many models at once (parametric bootstrap).

References: Barnett & Seth (2015), Phys Rev E 91, 040101; Geweke (1984), J Am
Stat Assoc 79, 907-915; Chu et al. (2005), Int J Control 77; Faes, Erla &
Nollo (2012), Comput Math Methods Med, 140513; Hsiao (1981), J Monet Econ 7.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from .mlrand import RandStream

__all__ = ['var_design', 'var_fit', 'var_order', 'var_sim', 'var_spectral', 'var_ssgc',
           'var_ssgc_batch']

_EPS = np.finfo(float).eps


def one_blas_thread():
    """Context with one BLAS thread when threadpoolctl is installed: these models
    are many small solves, which multithreaded OpenBLAS slows down a lot."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=1, user_api='blas')


# --------------------------------------------------------------- regressors
def _series(X):
    return None if X is None or np.size(X) == 0 else np.atleast_2d(np.asarray(X, float))


def _orders(n, nu, p, q):
    """(P, qx): the (n, n) lag-order matrix and the input lags per equation."""
    p = np.asarray(p, int)
    if p.ndim == 0:
        P = np.full((n, n), int(p))
    elif p.ndim == 1:
        P = np.repeat(p[:, None], n, axis=1)
    else:
        P = p.copy()
    if q is None or np.size(q) == 0:
        Pc = P.copy()
        np.fill_diagonal(Pc, 0)
        qx = Pc.max(axis=1)
        if n == 1 or np.all(qx == 0):
            qx = P.max(axis=1)
    else:
        qx = np.broadcast_to(np.asarray(q, int).ravel(), (n,)).copy()
    if nu == 0:
        qx = np.zeros(n, int)
    return P, qx


def _columns(n, nu, P, qx):
    """Regressors of each equation: (n, n * pm + nu * (qm + 1)) booleans."""
    pm = int(P.max())
    qm = int(qx.max()) if nu else 0
    lag = np.arange(1, pm + 1)
    cols = (P[:, None, :] >= lag[None, :, None]).reshape(n, n * pm)     # lag blocks of n
    if nu:
        u = np.repeat(np.arange(qm + 1)[None, :] <= qx[:, None], nu, axis=1)
        cols = np.hstack([cols, u])
    return cols


def var_design(X, U=None, rows=(), p=1, q=None):
    """Lagged regressors of a VAR(X) model.

    p: a scalar, one order per equation, or an (n, n) matrix P, P[i, j] = lags
    of variable j in equation i; q: lags 0..q of U, scalar or per equation
    (default: each equation's largest cross-lag order, or p).
    Returns Z ((n * pm + nu * (qm + 1)) x len(rows): X at lags 1..pm, then U at
    lags 0..qm), cols (n x regressors: those of each equation), P and qx."""
    X = _series(X)
    U = _series(U)
    n = X.shape[0]
    nu = 0 if U is None else U.shape[0]
    P, qx = _orders(n, nu, p, q)
    pm = int(P.max())
    rows = np.asarray(rows, int).ravel()
    Z = np.empty((n * pm + nu * (int(qx.max()) + 1) if nu else n * pm, rows.size))
    for k in range(1, pm + 1):
        Z[(k - 1) * n:k * n] = X[:, rows - k]
    if nu:
        for k in range(int(qx.max()) + 1):
            Z[n * pm + k * nu:n * pm + (k + 1) * nu] = U[:, rows - k]
    return Z, _columns(n, nu, P, qx), P, qx


def lag_rows(X, U, p):
    """Time points whose value and p lags are all finite (X and U)."""
    ok = np.isfinite(X).all(axis=0)
    if U is not None:
        ok &= np.isfinite(U).all(axis=0)
    bad = np.concatenate(([0], np.cumsum(~ok)))          # missing samples before each point
    t = np.arange(p, ok.size)
    return t[bad[t + 1] - bad[t - p] == 0]


# ---------------------------------------------------------------------- fit
def lstsq_qr(Z, Y):
    """Least squares Z @ B = Y (Z: observations x regressors) by QR, as MATLAB's
    backslash; the minimum-norm solution when Z is rank deficient."""
    from scipy.linalg import solve_triangular
    if Z.shape[1] == 0:
        return np.zeros((0,) + Y.shape[1:])
    Q, R = np.linalg.qr(Z)
    d = np.abs(np.diag(R))
    if R.shape[0] < R.shape[1] or d.min() <= max(Z.shape) * _EPS * d.max():
        return np.linalg.lstsq(Z, Y, rcond=None)[0]
    return solve_triangular(R, Q.T @ Y)


def companion(A):
    """Companion matrix of [A1 ... Ap]."""
    n, m = A.shape
    Ac = np.zeros((m, m))
    Ac[:n] = A
    Ac[n:, :m - n] = np.eye(m - n)
    return Ac


def var_fit(X, p, rows=None, U=None, q=None):
    """Least-squares fit of X_t = sum_k A_k X_{t-k} + sum_k B_k U_{t-k} + e_t.

    X: (n, T), demeaned (no intercept); only the time points whose value and
    lags are all finite are used ('rows': others). p, q: see var_design.
    Returns A (n x n * pm, zero beyond each equation's lags), V (E @ E.T / nObs)
    and info: B, q, P, qx, order, ncoef (per equation), nObs, rows, E, rho
    (spectral radius; < 1: stable), loglik."""
    X = _series(X)
    U = _series(U)
    n = X.shape[0]
    nu = 0 if U is None else U.shape[0]
    P, qx = _orders(n, nu, p, q)
    pm, qm = int(P.max()), int(qx.max())
    if rows is None or np.size(rows) == 0:
        rows = lag_rows(X, U, max(pm, qm))
    rows = np.asarray(rows, int).ravel()
    n_obs = rows.size
    Z, cols, P, qx = var_design(X, U, rows, P, qx)
    k = int(cols.sum(axis=1).max())
    if n_obs <= k:
        raise ValueError(f'var_fit: {n_obs} usable time points for {k} coefficients per equation '
                         f'(order {pm}).')
    Y = X[:, rows]
    if cols.all():
        C = lstsq_qr(Z.T, Y.T).T
    else:                                   # each equation on its own regressors
        C = np.zeros((n, Z.shape[0]))
        for i in range(n):
            C[i, cols[i]] = lstsq_qr(Z[cols[i]].T, Y[i])
    E = Y - C @ Z
    V = E @ E.T / n_obs
    V = (V + V.T) / 2
    A = C[:, :n * pm]
    R = np.linalg.cholesky(V)
    info = {'B': C[:, n * pm:], 'q': qm, 'P': P, 'qx': qx, 'order': P.max(axis=1),
            'ncoef': cols.sum(axis=1), 'nObs': n_obs, 'rows': rows, 'E': E,
            'rho': float(np.abs(np.linalg.eigvals(companion(A))).max()),
            'loglik': float(-n_obs * np.log(np.diag(R)).sum() - n_obs * n / 2)}
    return A, V, info


def var_order(X, pmax, U=None, pown=None, maxcoef=None, whole=True):
    """Model order by BIC and AIC.

    pmax: largest order tried (whole model; cross lags per equation); U:
    exogenous inputs; pown: largest own lag per equation (default pmax);
    maxcoef: largest number of coefficients per equation. With gappy data the
    largest order is lowered until 20 time points per variable remain.
    Returns pBIC, pAIC (whole model) and crit: p, bic, aic, P (own and cross
    lags per equation, by BIC), qx (input lags per equation), maxlag_used,
    nObs. whole=False skips the whole-model criteria (pBIC = pAIC = None)."""
    X = _series(X)
    U = _series(U)
    n = X.shape[0]
    nu = 0 if U is None else U.shape[0]
    pmax = int(pmax)
    pown = pmax if pown is None else int(pown)
    pl = max(pmax, pown)
    rows = lag_rows(X, U, pl)
    while rows.size < 20 * (n + nu) and pl > 1:
        pl -= 1
        pmax, pown = min(pmax, pl), min(pown, pl)
        rows = lag_rows(X, U, pl)
    n_obs = rows.size
    maxcoef = min(np.inf if maxcoef is None else maxcoef, n_obs // 10)

    bic = np.full(pmax, np.nan)
    aic = np.full(pmax, np.nan)
    p_bic = p_aic = None
    if whole:
        for p in range(1, pmax + 1):
            if n * p + nu * (p + 1) >= n_obs:
                break
            V = var_fit(X, p, rows, U, p)[1]
            ld = 2 * np.log(np.diag(np.linalg.cholesky(V))).sum()
            k = n * (n * p + nu * (p + 1))
            bic[p - 1] = n_obs * ld + k * np.log(n_obs)
            aic[p - 1] = n_obs * ld + 2 * k
        p_bic = 1 if np.isnan(bic).all() else int(np.nanargmin(bic)) + 1
        p_aic = 1 if np.isnan(aic).all() else int(np.nanargmin(aic)) + 1

    # per equation: own lags x cross lags x input lags. Every model is a subset
    # of the same regressors: compared on the triangular factor of [Z' X']
    P = np.zeros((n, n), int)
    qx = np.zeros(n, int)
    if n_obs:
        Z = var_design(X, U, rows, pl, pl)[0]
        nz = Z.shape[0]
        R = np.linalg.qr(np.vstack([Z, X[:, rows]]).T, mode='r')
        lag = np.arange(1, pl + 1)
        for i in range(n):
            cand = [(po, pc, pq) for po in range(1, pown + 1) for pc in range(1, pmax + 1)
                    for pq in (range(pmax + 1) if nu else (0,))]
            po, pc, pq = np.array(cand).T
            Pi = np.repeat(pc[:, None], n, axis=1)
            Pi[:, i] = po
            m = (Pi[:, None, :] >= lag[None, :, None]).reshape(len(cand), n * pl)
            if nu:
                m = np.hstack([m, np.repeat(np.arange(pl + 1)[None, :] <= pq[:, None], nu, axis=1)])
            kc = m.sum(axis=1)
            b = np.full(len(cand), np.inf)
            for k in np.unique(kc[kc <= maxcoef]):           # models of the same size at once
                j = np.flatnonzero(kc == k)
                idx = np.nonzero(m[j])[1].reshape(j.size, k)
                idx = np.hstack([idx, np.full((j.size, 1), nz + i)])
                r = np.linalg.qr(R[:, idx].transpose(1, 0, 2), mode='r')[:, k, k]
                with np.errstate(divide='ignore'):
                    b[j] = n_obs * np.log(r * r / n_obs) + k * np.log(n_obs)
            best = int(np.argmin(b))                          # the first of equal values
            if b[best] < np.inf:
                P[i], qx[i] = Pi[best], pq[best]
    P[P == 0] = 1                                             # no admissible order: the smallest
    crit = {'p': np.arange(1, pmax + 1), 'bic': bic, 'aic': aic, 'P': P, 'qx': qx,
            'maxlag_used': pl, 'nObs': n_obs}
    return p_bic, p_aic, crit


# --------------------------------------------------------------- simulation
def var_sim(A, V, N, n_trials=1, burn=1000, B=None, U=None, rng=None):
    """Simulate a VAR(X) model with Gaussian innovations: (n, N, n_trials).

    burn: samples discarded at the start; B, U: exogenous part ([B0 ... Bq], the
    same input for every trial, NaN read as 0, zero during the burn-in).
    rng: a RandStream (default seed 0). Its Gaussian numbers are MATLAB's with
    'NormalTransform','Inversion'; MATLAB's randn draws others by default
    (ziggurat) from the same uniform numbers."""
    A = np.atleast_2d(np.asarray(A, float))
    V = np.atleast_2d(np.asarray(V, float))
    rng = RandStream(0) if rng is None else rng
    n, m = A.shape
    p = m // n
    N, n_trials, burn = int(N), int(n_trials), int(burn)
    T = N + burn
    L = np.linalg.cholesky(V)
    # trials x time x variables, time reversed after p zeros at the end, so that
    # the lags 1..p of every trial are one contiguous block
    W = np.zeros((n_trials, T + p, n))
    W[:, p:] = rng.randn(n * T * n_trials).reshape(n_trials, T, n) @ L.T
    U = _series(U)
    if B is not None and np.size(B) and U is not None:
        B = np.atleast_2d(np.asarray(B, float))
        U = np.where(np.isfinite(U), U, 0.0)
        nu = U.shape[0]
        q = B.shape[1] // nu - 1
        Ub = np.hstack([np.zeros((nu, burn + q)), U])
        D = np.zeros((n, T))
        for k in range(q + 1):
            D += B[:, k * nu:(k + 1) * nu] @ Ub[:, q - k:q - k + T]
        W[:, p:] += D.T
    W = W[:, ::-1].copy()                     # sample t at T - 1 - t
    for t in range(p, T):                     # the first p samples are innovations
        s = T - 1 - t
        W[:, s] += W[:, s + 1:s + 1 + p].reshape(n_trials, m) @ A.T
    return W[:, ::-1][:, p + burn:].transpose(2, 1, 0).copy()


# ------------------------------------------------------- frequency domain
def var_spectral(A, V, nfreq):
    """Frequency-domain measures of a VAR model at pi * (0:nfreq) / nfreq
    rad/sample. Returns a dict of (n, n, nfreq + 1) arrays, element (i, j) from
    j to i, squared magnitudes: S (spectral matrix, complex), coh (coherence),
    pcoh (partial coherence given the other variables), dc (directed coherence:
    share of the power of i), gpdc (generalized partial directed coherence:
    share of what j sends), and w."""
    A = np.asarray(A, float)
    V = np.asarray(V, float)
    n = A.shape[0]
    w = np.pi * np.arange(nfreq + 1) / nfreq
    Ab = _abar(A[None], np.exp(1j * w))[0]                    # nf x n x n
    H = np.linalg.solve(Ab, np.broadcast_to(np.eye(n), Ab.shape).astype(complex))
    S = H @ V @ H.conj().transpose(0, 2, 1)
    Pinv = Ab.conj().transpose(0, 2, 1) @ np.linalg.solve(V, np.eye(n)) @ Ab
    d_s = np.einsum('fii->fi', S).real
    d_p = np.einsum('fii->fi', Pinv).real
    sig2 = np.diag(V)
    num = np.abs(H) ** 2 * sig2
    dc = num / num.sum(axis=2, keepdims=True)
    num = np.abs(Ab) ** 2 / sig2[:, None]
    gpdc = num / num.sum(axis=1, keepdims=True)
    out = {'S': S, 'coh': np.abs(S) ** 2 / (d_s[:, :, None] * d_s[:, None, :]),
           'pcoh': np.abs(Pinv) ** 2 / (d_p[:, :, None] * d_p[:, None, :]), 'dc': dc, 'gpdc': gpdc}
    return {'w': w, **{k: v.transpose(1, 2, 0) for k, v in out.items()}}


def _abar(A, z):
    """I - sum_k A_k z^-k: (models, frequencies, n, n)."""
    b, n, m = A.shape
    p = m // n
    E = z[:, None] ** -np.arange(1, p + 1)                    # nf x p
    S = E @ A.reshape(b, n, p, n).transpose(0, 2, 1, 3).reshape(b, p, n * n)
    return np.eye(n) - S.reshape(b, z.size, n, n)


# -------------------------------------------------------- Granger causality
def var_ssgc(A, V, tgt, src, cond=(), nfreq=0):
    """Granger causality from src to tgt given cond, through the state-space
    form of the VAR model (the model without the source follows exactly from a
    Riccati equation, not from a second regression).

    tgt, src, cond: variable indices; variables in none of them are left out of
    the model (cond = (): pairwise). nfreq: frequency intervals from 0 to
    Nyquist (0: time domain only).
    Returns F (natural log of a ratio of prediction error variances), f
    (spectral, nfreq + 1 values at pi * (0:nfreq) / nfreq; None without nfreq)
    and chk: dare (largest relative Riccati residual), flat (largest relative
    deviation from flat of the reduced innovations' spectrum; NaN when cond is
    empty)."""
    F, f, chk = var_ssgc_batch(np.asarray(A, float)[None], np.asarray(V, float)[None],
                               tgt, src, cond, nfreq)
    return float(F[0]), None if f is None else f[0], {k: float(v[0]) for k, v in chk.items()}


def var_ssgc_batch(A, V, tgt, src, cond=(), nfreq=0):
    """var_ssgc of many models at once: A (models, n, n * p), V (models, n, n)."""
    b, n, m = A.shape
    tgt, src, cond = (np.atleast_1d(np.asarray(v, int)).ravel() for v in (tgt, src, cond))
    s = np.concatenate([tgt, src, cond])
    nt, ny, nz = tgt.size, src.size, cond.size
    it, iy, iz = np.arange(nt), nt + np.arange(ny), nt + ny + np.arange(nz)
    Ac = np.zeros((b, m, m))
    Ac[:, :n] = A
    Ac[:, np.arange(n, m), np.arange(m - n)] = 1
    K = np.zeros((b, m, n))
    K[:, np.arange(n), np.arange(n)] = 1
    dare = np.zeros(b)

    # innovations model of the [tgt src cond] process
    Cs = A[:, s]
    if s.size == n:
        Ks, Vs = K[:, :, s], V[:, s[:, None], s]
    else:
        Ks, Vs, r = _ss_reduce(Ac, A, K, V, s)
        dare = np.maximum(dare, r)
    # reduced model, without the source
    ir = np.concatenate([it, iz])
    Kr, Vr, r = _ss_reduce(Ac, Cs, Ks, Vs, ir)
    dare = np.maximum(dare, r)
    Vtt, Vrt = Vs[:, :nt, :nt], Vr[:, :nt, :nt]
    F = _logdet(Vrt) - _logdet(Vtt)
    flat = np.full(b, np.nan)
    if not nfreq:
        return F, None, {'dare': dare, 'flat': flat}

    z = np.exp(1j * np.pi * np.arange(nfreq + 1) / nfreq)
    Hs = _transfer(A, s, Ks, z)                               # models x frequencies x s x s
    izy = np.concatenate([iz, iy]) if nz else iy
    Vxt = Vs[:, izy[:, None], it]
    PS = Vs[:, izy[:, None], izy] - Vxt @ np.linalg.solve(Vtt, Vxt.transpose(0, 2, 1))
    if nz == 0:
        Ht = Hs[:, :, :nt]
        Stt = Ht @ Vs[:, None] @ _ct(Ht)
        Hy = Ht[..., iy]
        f = _logdet(Stt) - _logdet(Stt - Hy @ PS[:, None] @ _ct(Hy))
    else:
        # [tgt cond] filtered by the inverse of its own model: the filtered
        # target is white, with covariance Vr(tgt, tgt)
        Hr = _transfer(A, s[ir], Kr, z)
        G = np.linalg.solve(Hr, Hs[:, :, ir])[:, :, :nt]
        Gw = G @ Vs[:, None] @ _ct(G) - Vrt[:, None]
        flat = (np.abs(Gw).sum(axis=-2).max(axis=-1) /
                np.abs(Vrt).sum(axis=-2).max(axis=-1)[:, None]).max(axis=1)
        Gx = G[..., izy]
        f = _logdet(Vrt)[:, None] - _logdet(Vrt[:, None] - Gx @ PS[:, None] @ _ct(Gx))
    return F, f, {'dare': dare, 'flat': flat}


def _ct(M):
    return M.conj().swapaxes(-1, -2)


def _transfer(A, r, K, z):
    """I + C_r (z I - Ac)^-1 K for the companion matrix Ac of A and C_r its rows
    r (K: models x n * p x len(r)). With the state in blocks x_1 ... x_p, the
    lower rows give x_k = z^-(k-1) x_1 + y_k, so only x_1 needs a solve:
    (z I - sum_k A_k z^-(k-1)) x_1 = K_1 + sum_k A_k y_k; C x = z x_1 - K_1."""
    b, n, m = A.shape
    nf, nr = z.size, K.shape[2]
    K1 = K[:, None, :n]
    rhs = np.broadcast_to(K1, (b, nf, n, nr)).astype(complex)
    if np.any(K[:, n:]):
        y = np.zeros((b, nf, n, nr), complex)
        zi = (1 / z)[None, :, None, None]
        for k in range(n, m, n):
            y = zi * (y + K[:, None, k:k + n])
            rhs += A[:, None, :, k:k + n] @ y
    D = _abar(A, z) * z[None, :, None, None]
    X1 = np.linalg.solve(D, rhs)
    H = z[None, :, None, None] * X1[:, :, r] - K[:, None, r]
    H[..., np.arange(nr), np.arange(nr)] += 1
    return H


def _ss_reduce(A, C, K, V, r):
    """Innovations model of the sub-process r of x_t = C z_t + e_t, z_{t+1} =
    A z_t + K e_t: the steady-state Kalman filter of x_r alone."""
    KV = K @ V
    Q = KV @ K.transpose(0, 2, 1)
    S, R, Cr = KV[:, :, r], V[:, r[:, None], r], C[:, r]
    P = _dare_sda(A, Cr, Q, R, S)
    At, Ct = A.transpose(0, 2, 1), Cr.transpose(0, 2, 1)
    Vr = Cr @ P @ Ct + R
    Vr = (Vr + Vr.transpose(0, 2, 1)) / 2
    APC = A @ P @ Ct + S
    Kr = np.linalg.solve(Vr, APC.transpose(0, 2, 1)).transpose(0, 2, 1)      # Vr symmetric
    Pn = A @ P @ At + Q - Kr @ APC.transpose(0, 2, 1)
    return Kr, Vr, _norm1(Pn - P) / np.maximum(_norm1(P), _EPS)


def _dare_sda(A, C, Q, R, S):
    """P = A P A' + Q - (A P C' + S)(C P C' + R)^-1 (A P C' + S)', by the
    structure-preserving doubling algorithm, after removing the cross term S."""
    m = A.shape[1]

    def sym(M):
        return (M + M.transpose(0, 2, 1)) / 2
    RC = np.linalg.solve(R, C)
    Ak = (A - S @ RC).transpose(0, 2, 1)
    H = sym(Q - S @ np.linalg.solve(R, S.transpose(0, 2, 1)))
    G = sym(C.transpose(0, 2, 1) @ RC)
    for _ in range(60):                       # error ~ rho^(2^iter): 60 is never reached
        Akt = Ak.transpose(0, 2, 1)
        X = np.linalg.solve(np.eye(m) + G @ H, np.concatenate([Ak, G], axis=2))
        WA = X[:, :, :m]
        Gn = sym(G + Ak @ X[:, :, m:] @ Akt)
        Hn = sym(H + Akt @ H @ WA)
        Ak = Ak @ WA
        dh = _norm1(Hn - H)
        G, H = Gn, Hn
        if np.all((dh <= 1e-12 * np.maximum(_norm1(H), _EPS)) | (_norm1(Ak) < 1e-14)):
            break
    return H


def _norm1(M):
    return np.abs(M).sum(axis=-2).max(axis=-1)


def _logdet(M):
    """Log-determinant of Hermitian matrices (its real part when not positive
    definite)."""
    if M.shape[-1] == 1:
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.log(np.abs(M[..., 0, 0].real))
    return np.linalg.slogdet((M + _ct(M)) / 2)[1]
