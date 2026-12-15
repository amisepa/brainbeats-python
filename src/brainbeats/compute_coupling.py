"""compute_coupling - Direction of the brain-heart coupling between EEG band
power and the heart period (NN), with respiration as an exogenous input.
Python port of compute_coupling.m. (Its strength, per channel and carrier
frequency: compute_comod.)

For each region, one model holds the power envelopes of the EEG bands and the
NN series (from get_coupling_series), with respiration as an exogenous input
(VARX). From that model:
  - conditional Granger causality (GC) from each EEG band to the heart and back,
    given the other bands and respiration, in the time domain and in the LF
    (0.04-0.15 Hz) and HF (0.15-0.4 Hz) bands (state space, var_ssgc);
  - the same GC from a model of the band and the heart alone (pairwise): a link
    that is pairwise but not conditional runs through respiration or the other
    bands;
  - a Gaussian-copula conditional transfer entropy (Ince et al., 2017);
  - time-reversed GC, which flags a direction that may come from noise or mixing
    (Haufe et al., 2013; Winkler et al., 2016);
  - respiration -> heart and respiration -> band (exogenous GC), and the zero-lag
    residual partial correlations.
See compute_coupling.m for the reasons and the measurements behind the settings.

Random numbers: the circular shifts of the transfer entropy are MATLAB's when
nboot = 0. The parametric bootstrap draws its Gaussian numbers by inversion
(mlrand), MATLAB by the ziggurat: other draws of the same null, so the bootstrap
p-values, null medians and null95, and the shifts drawn after them, agree with
MATLAB's statistically, not number for number.

References: Barnett & Seth (2015), Phys Rev E 91, 040101; Baselli et al. (1997),
Med Biol Eng Comput 35, 488-496; Faes, Porta & Nollo (2010), IEEE TBME 57,
1897-1906; Ince et al. (2017), Hum Brain Mapp 38, 1541-1573; MacKinnon & White
(1985), J Econometrics 29, 305-325; Winkler et al. (2016), IEEE Trans Signal
Process 64, 3110-3121.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.special import betainc, erfcinv, gammaincc

from .matlab_utils import fdr_bh, matlab_round
from .mlrand import RandStream
from .var_model import (lstsq_qr, one_blas_thread, var_design, var_fit, var_order, var_sim,
                        var_spectral, var_ssgc, var_ssgc_batch)

__all__ = ['compute_coupling']

LF = (0.04, 0.15)
HF = (0.15, 0.4)
_COLS = ('region', 'band', 'source', 'target', 'measure', 'model', 'freq', 'value', 'p',
         'null_median', 'p_F')
_NAN = float('nan')


def compute_coupling(S, opt=None):
    """Granger causality between EEG band power and the heart period.

    S: series of get_coupling_series. opt: dict, all optional:
      window (analysis window, s; 300): longer recordings are cut into windows,
        each tested on its own (F-tests); the summary model uses all of them
      maxlag (longest cross lag, s; 5), maxlag_own (longest own lag, s; 10):
        orders by BIC, per equation, with >= 10 samples per coefficient
      maxlag_white (s; 30; 0: BIC orders only): own lags added to the equations
        whose residuals are autocorrelated (Ljung-Box p < .05), up to this lag
      nfreq (frequency intervals from 0 to Nyquist; 128)
      nboot (parametric bootstrap samples of the conditional GC tests; 200; 0:
        F-tests only), seed (0)

    Returns a dict, with MATLAB's field names:
      table    list of dicts (pandas.DataFrame(out['table']) gives the table), one
               per region, band, direction and measure: region, band, source,
               target, measure ('GC', 'TE', 'TRGC'), model ('conditional',
               'pairwise', 'exogenous'), freq ('all', 'LF', 'HF'), value, p
               (bootstrap for the conditional GC, F-test for the pairwise and
               exogenous GC, circular shifts for TE; NaN without a test),
               null_median, p_F (F-test, HC3 covariance), q (Benjamini-Hochberg:
               the conditional GC, the pairwise GC and the TE, each on its own)
      freqs    frequency axis of the spectra (Hz)
      spectra  (regions, bands, frequencies): gc_eh / gc_he (conditional, EEG ->
               heart / heart -> EEG), gc_eh_pair / gc_he_pair, gc_eh_null95 /
               gc_he_null95 (95th percentile of the bootstrap null)
      models   per region: name, variables, exogenous, order_own, order_own_bic,
               order_cross, order_resp, P, nObs, samples_per_coef, rho,
               ljungbox_minp, ljungbox_p, zerolag_pcorr (None: not modelled)
      windows  start (s), gc_cond, p_cond, gc_pair, p_pair (regions, bands, 2
               directions, windows)
      resp_heart_coh, n_tests, grid, fs, lf, hf, opt, warnings
    """
    with one_blas_thread():
        return _compute(S, dict(opt or {}))


def _compute(S, opt):
    for k, v in dict(window=300, maxlag=5, maxlag_own=10, maxlag_white=30, nfreq=128, nboot=200,
                     seed=0).items():
        if opt.get(k) is None:
            opt[k] = v
    fso = float(S['fs_out'])
    eeg = np.asarray(S['eeg'], float)
    heart = np.atleast_2d(np.asarray(S['heart'], float))
    regs = [r['name'] for r in S['regions']]
    bands = list(S['band_names'])
    nr, nb, T = eeg.shape
    nfreq, nboot = int(opt['nfreq']), int(opt['nboot'])
    U0 = None if S.get('resp') is None or np.size(S['resp']) == 0 else np.atleast_2d(np.asarray(S['resp'], float))
    nu = 0 if U0 is None else U0.shape[0]
    freqs = np.arange(nfreq + 1) / nfreq * fso / 2
    i_lf = (freqs >= LF[0]) & (freqs < LF[1])
    i_hf = (freqs >= HF[0]) & (freqs <= HF[1])
    nte = 1000 if nboot > 0 else 100                # shifts of the transfer entropy
    warn = []
    resp_coh = _NAN
    if not nu:
        warn.append('No respiration: HF coupling may be the respiratory drive of both heart rate and '
                    'EEG; conditional GC conditions on the other EEG bands only.')

    # Windows (grid indices: first, end)
    wlen = matlab_round(opt['window'] * fso)
    if not T >= 1.5 * wlen or wlen < 1:                  # Inf: one window
        win = np.array([[0, T]])
    else:
        wlen = int(wlen)
        st = np.arange(0, T - wlen + 1, wlen)
        win = np.column_stack([st, st + wlen])
        win[-1, 1] = T
    nw = win.shape[0]

    vasc = S.get('vasc')
    vasc = np.zeros((0, T)) if vasc is None or np.size(vasc) == 0 else np.atleast_2d(np.asarray(vasc, float))
    vasc_names = list(S.get('vasc_names') or []) if vasc.shape[0] else []
    names = bands + ['heart'] + vasc_names
    nv, ih = len(names), nb

    rows = []

    def add(*v):
        rows.append(dict(zip(_COLS, v)))

    def mean_in(f, i):
        return float(np.mean(f[i])) if i.any() else _NAN

    sp = {k: np.full((nr, nb, nfreq + 1), np.nan) for k in
          ('gc_eh', 'gc_he', 'gc_eh_pair', 'gc_he_pair', 'gc_eh_null95', 'gc_he_null95')}
    wres = {'start': np.asarray(S['t'], float)[win[:, 0]],
            **{k: np.full((nr, nb, 2, nw), np.nan) for k in ('gc_cond', 'p_cond', 'gc_pair', 'p_pair')}}
    rng = RandStream(opt['seed'])
    models = []
    pmax = int(matlab_round(opt['maxlag'] * fso))
    pown = int(matlab_round(opt['maxlag_own'] * fso))
    pwhite = int(matlab_round(opt['maxlag_white'] * fso))

    for r, rname in enumerate(regs):
        X = np.vstack([eeg[r], heart, vasc] + ([U0] if nu else []))
        # Detrend and standardize each window; windows separated by NaN
        Xw = np.full((X.shape[0], T + nw - 1), np.nan)
        wmask = np.full(T + nw - 1, -1)
        for w, (a, e) in enumerate(win):
            Xw[:, a + w:e + w] = _detrend_std(X[:, a:e])
            wmask[a + w:e + w] = w
        Uw = Xw[nv:] if nu else None
        Xw = Xw[:nv]

        # Orders (BIC) per equation, own and cross lags separately, with >= 10
        # samples per coefficient; own lags then added until the residuals are white
        n_valid = int(_complete(Xw, Uw).sum())
        maxcoef = n_valid // 10
        if maxcoef < nv + 2 * nu:
            warn.append(f'{rname}: too few valid samples ({n_valid}) for a {nv}-variable model.')
            continue
        crit = var_order(Xw, pmax, Uw, pown, maxcoef, whole=False)[2]
        qx = crit['qx']
        P, A, V, info, lbp = _fit_white(Xw, Uw, crit['P'], qx, pwhite, maxcoef)
        lbmin = float(lbp.min())
        while len(models) < r:                       # regions left out before this one
            models.append(_no_model())
        models.append({
            'name': rname, 'variables': list(names),
            'exogenous': S['resp_source'].split('+') if nu else [],
            'order_own': np.diag(P).copy(), 'order_own_bic': np.diag(crit['P']).copy(),
            'order_cross': (P - np.diag(np.diag(P))).max(axis=1), 'order_resp': qx.copy(), 'P': P,
            'nObs': info['nObs'], 'samples_per_coef': info['nObs'] / int(info['ncoef'].max()),
            'rho': info['rho'], 'ljungbox_minp': lbmin, 'ljungbox_p': lbp,
            'zerolag_pcorr': _partial_corr(V)})
        if np.any(info['ncoef'] >= maxcoef - nv):
            warn.append(f'{rname}: model order limited by the number of samples (10 per coefficient).')
        if info['rho'] >= 1:
            warn.append(f"{rname}: the fitted model is unstable (spectral radius {info['rho']:.3f}).")
        if lbmin * nv < 0.01:                        # Bonferroni over the variables
            warn.append('%s: residuals are not white (Ljung-Box p = %.2g, %s) even with %g s of own '
                        'lags: the model may miss slow structure.'
                        % (rname, lbmin, names[int(np.argmin(lbp))], opt['maxlag_white']))

        Arev, Vrev, _ = var_fit(Xw[:, ::-1], P, None, Uw[:, ::-1] if nu else None, qx)
        Xc = _copnorm_rows(Xw)
        Uc = _copnorm_rows(Uw) if nu else None

        for b, bname in enumerate(bands):
            others = [j for j in range(nv) if j not in (b, ih)]
            # pairwise model: the band and the heart alone (no respiration)
            X2 = Xw[[b, ih]]
            mc2 = int(_complete(X2, None).sum()) // 10
            c2 = var_order(X2, pmax, None, pown, mc2, whole=False)[2]
            P2, A2, V2, info2, _ = _fit_white(X2, None, c2['P'], None, pwhite, mc2)

            gc, sig = [0.0, 0.0], [False, False]
            for d in range(2):                       # 0: EEG -> heart, 1: heart -> EEG
                src, tgt, s2, t2 = (b, ih, 0, 1) if d == 0 else (ih, b, 1, 0)
                who = (rname, bname, names[src], names[tgt])
                Fc, fc, _ = var_ssgc(A, V, tgt, src, others, nfreq)
                Fp, fp, _ = var_ssgc(A2, V2, t2, s2, (), nfreq)
                p_fc = _ftest(Xw, Uw, info['rows'], P, qx, tgt, src)
                p_fp = _ftest(X2, None, info2['rows'], P2, None, t2, s2)
                pb, med, null95 = [_NAN] * 3, [_NAN] * 3, np.full(nfreq + 1, np.nan)
                c_lf, c_hf = mean_in(fc, i_lf), mean_in(fc, i_hf)
                if nboot > 0:
                    pb, med, null95 = _boot_gc(Xw, Uw, info, A, tgt, src, others, [Fc, c_lf, c_hf],
                                               nboot, nfreq, i_lf, i_hf, rng)
                te, p_te, te_med = _gcmi_te(Xc, Uc, info['rows'], P, qx, tgt, src, nte,
                                            int(matlab_round(20 * fso)), rng)
                add(*who, 'GC', 'conditional', 'all', Fc, pb[0], med[0], p_fc)
                add(*who, 'GC', 'conditional', 'LF', c_lf, pb[1], med[1], _NAN)
                add(*who, 'GC', 'conditional', 'HF', c_hf, pb[2], med[2], _NAN)
                add(*who, 'GC', 'pairwise', 'all', Fp, p_fp, _NAN, p_fp)
                add(*who, 'GC', 'pairwise', 'LF', mean_in(fp, i_lf), _NAN, _NAN, _NAN)
                add(*who, 'GC', 'pairwise', 'HF', mean_in(fp, i_hf), _NAN, _NAN, _NAN)
                add(*who, 'TE', 'conditional', 'all', te, p_te, te_med, _NAN)
                k = ('gc_eh', 'gc_he')[d]
                sp[k][r, b], sp[k + '_pair'][r, b], sp[k + '_null95'][r, b] = fc, fp, null95
                gc[d] = Fc
                sig[d] = np.fmin(pb[0], p_fc) < 0.05

            # time-reversed GC: net flow EEG -> heart minus the same on reversed
            # time; flagged when a significant link's direction does not reverse
            net = gc[0] - gc[1]
            net_rev = var_ssgc(Arev, Vrev, ih, b, others)[0] - var_ssgc(Arev, Vrev, b, ih, others)[0]
            add(rname, bname, bname, 'heart', 'TRGC', 'conditional', 'all', net - net_rev, _NAN, _NAN, _NAN)
            if ((net > 0 and sig[0]) or (net < 0 and sig[1])) and np.sign(net) == np.sign(net_rev):
                warn.append(f'{rname} {bname}: the dominant direction does not reverse with time '
                            '(time-reversed GC): it may come from noise or mixing rather than causality.')

            if nu:                                   # respiration -> band
                g, p = _exog_gc(Xw, Uw, info['rows'], P, qx, b)
                add(rname, bname, 'resp', bname, 'GC', 'exogenous', 'all', g, p, _NAN, p)

            if nw > 1:                               # per window: F-tests only
                for w in range(nw):
                    Xk = np.where(wmask == w, Xw, np.nan)
                    Ak, Vk, ik = var_fit(Xk, P, None, Uw, qx)
                    X2k = Xk[[b, ih]]
                    A2k, V2k, i2k = var_fit(X2k, P2)
                    for d in range(2):
                        src, tgt, s2, t2 = (b, ih, 0, 1) if d == 0 else (ih, b, 1, 0)
                        wres['gc_cond'][r, b, d, w] = var_ssgc(Ak, Vk, tgt, src, others)[0]
                        wres['gc_pair'][r, b, d, w] = var_ssgc(A2k, V2k, t2, s2)[0]
                        wres['p_cond'][r, b, d, w] = _ftest(Xk, Uw, ik['rows'], P, qx, tgt, src)
                        wres['p_pair'][r, b, d, w] = _ftest(X2k, None, i2k['rows'], P2, None, t2, s2)

        # respiration -> heart (respiratory sinus arrhythmia), and whether the
        # respiration signal tracks breathing: its peak HF coherence with the
        # heart period, each proxy on its own (first region)
        if nu:
            g, p = _exog_gc(Xw, Uw, info['rows'], P, qx, ih)
            add(rname, '', 'resp', 'heart', 'GC', 'exogenous', 'all', g, p, _NAN, p)
            if r == 0:
                resp_coh = np.empty(nu)
                for u in range(nu):
                    Xr = np.vstack([Xw[ih], Uw[u]])
                    c3 = var_order(Xr, pmax, None, pown, int(_complete(Xr, None).sum()) // 10, whole=False)[2]
                    A3, V3, _ = var_fit(Xr, c3['P'])
                    resp_coh[u] = var_spectral(A3, V3, nfreq)['coh'][0, 1, i_hf].max()
                if resp_coh.max() < 0.2:
                    warn.append('Respiration (%s) shares little with the heart period in HF (peak coherence '
                                '%.2f): it may not track breathing, and conditioning on it may not remove the '
                                'respiratory drive.' % (S['resp_source'], resp_coh.max()))

        # Vascular series (PPG): conditional GC with each band and with the
        # heart period (F-tests)
        for k in range(nb + 1, nv):
            for j in list(range(nb)) + [ih]:
                for src, tgt in ((j, k), (k, j)):
                    oth = [i for i in range(nv) if i not in (src, tgt)]
                    Fv, fv, _ = var_ssgc(A, V, tgt, src, oth, nfreq)
                    p = _ftest(Xw, Uw, info['rows'], P, qx, tgt, src)
                    who = (rname, names[j] if j < nb else '', names[src], names[tgt], 'GC', 'conditional')
                    add(*who, 'all', Fv, p, _NAN, p)
                    add(*who, 'LF', mean_in(fv, i_lf), _NAN, _NAN, _NAN)
                    add(*who, 'HF', mean_in(fv, i_hf), _NAN, _NAN, _NAN)
            if nu:
                g, p = _exog_gc(Xw, Uw, info['rows'], P, qx, k)
                add(rname, '', 'resp', names[k], 'GC', 'exogenous', 'all', g, p, _NAN, p)

    if not rows:
        raise ValueError('compute_coupling: no region could be modelled: ' + ' '.join(warn))

    # FDR across the EEG <-> heart tests of the recording (all regions, bands,
    # directions), each measure on its own: conditional GC on the F-test p-values
    # (the bootstrap's resolution, 1 / (nboot + 1), is too coarse), pairwise GC, TE
    for t in rows:
        t['q'] = _NAN
    hb = [t for t in rows if t['freq'] == 'all' and 'heart' in (t['source'], t['target'])
          and t['source'] not in vasc_names and t['target'] not in vasc_names]
    n_tests = 0
    for measure, model, col in (('GC', 'conditional', 'p_F'), ('GC', 'pairwise', 'p_F'),
                                ('TE', 'conditional', 'p')):
        fam = [t for t in hb if t['measure'] == measure and t['model'] == model]
        for t, q in zip(fam, fdr_bh([t[col] for t in fam])):
            t['q'] = float(q)
        if (measure, model) == ('GC', 'conditional'):
            n_tests = len(fam)

    for m in warn:
        warnings.warn(m)
    return {'warnings': warn, 'resp_heart_coh': resp_coh, 'models': models, 'table': rows,
            'n_tests': n_tests, 'grid': S.get('grid', 'uniform'), 'fs': fso, 'freqs': freqs,
            'spectra': sp, 'windows': wres, 'lf': np.array(LF), 'hf': np.array(HF), 'opt': opt}


# ------------------------------------------------------------------ helpers
def _no_model():
    return dict.fromkeys(('name', 'variables', 'exogenous', 'order_own', 'order_own_bic', 'order_cross',
                          'order_resp', 'P', 'nObs', 'samples_per_coef', 'rho', 'ljungbox_minp',
                          'ljungbox_p', 'zerolag_pcorr'))


def _complete(X, U):
    ok = np.isfinite(X).all(axis=0)
    return ok if U is None else ok & np.isfinite(U).all(axis=0)


def _boot_gc(X, U, info, A, tgt, src, others, obs, nboot, nfreq, i_lf, i_hf, rng):
    """Parametric bootstrap under "no direct src -> tgt" (Faes et al., 2010): the
    target equation refitted without the source lags; data simulated from that
    model, driven by the recorded respiration, with the observed gaps, refitted."""
    n = X.shape[0]
    P, qx, rows = info['P'], info['qx'], info['rows']
    pm = int(P.max())
    Z, cols, _, _ = var_design(X, U, rows, P, qx)
    m = cols[tgt] & ~_src_cols(n, pm, Z.shape[0], src)
    C = np.hstack([A, info['B']])
    C[tgt] = 0
    C[tgt, m] = lstsq_qr(Z[m].T, X[tgt, rows])
    E = X[:, rows] - C @ Z
    V0 = E @ E.T / rows.size
    Xs = var_sim(C[:, :n * pm], V0, X.shape[1], nboot, B=C[:, n * pm:] if U is not None else None,
                 U=U, rng=rng)
    null = np.empty((nboot, 3))
    nullf = np.empty((nboot, nfreq + 1))
    step = int(np.clip(64e6 / (8 * rows.size * (Z.shape[0] + n)), 1, 25))
    for k in range(0, nboot, step):
        Ab, Vb = _refit(Xs[:, :, k:k + step].transpose(2, 0, 1), Z[n * pm:], rows, cols, pm)
        F, f, _ = var_ssgc_batch(Ab, Vb, tgt, src, others, nfreq)
        null[k:k + step, 0] = F
        nullf[k:k + step] = f
    for j, i in ((1, i_lf), (2, i_hf)):
        null[:, j] = nullf[:, i].mean(axis=1) if i.any() else np.nan
    pb = (1 + (null >= np.asarray(obs)).sum(axis=0)) / (nboot + 1)
    k95 = int(np.clip(matlab_round(0.95 * nboot), 1, nboot)) - 1
    return pb.tolist(), np.median(null, axis=0).tolist(), np.sort(nullf, axis=0)[k95]


def _refit(x, ZU, rows, cols, pm):
    """var_fit (A, V) of simulated series x (b, n, T) with the lags 'cols' and the
    input regressors ZU: the same least squares, solved on the triangular factor
    of [Z' X'], for all series at once."""
    b, n = x.shape[:2]
    used = np.flatnonzero(cols.any(axis=0))
    Z = np.empty((b, rows.size, used.size + n))
    for j, c in enumerate(used):
        Z[:, :, j] = x[:, c % n, :][:, rows - c // n - 1] if c < n * pm else ZU[c - n * pm]
    Z[:, :, used.size:] = x[:, :, rows].transpose(0, 2, 1)
    R = np.linalg.qr(Z, mode='r')
    A = np.zeros((b, n, cols.shape[1]))
    E = np.empty((b, n, R.shape[1]))
    for i in range(n):
        m = np.flatnonzero(cols[i, used])
        k = m.size
        Q, r = np.linalg.qr(R[:, :, m])
        y = R[:, :, used.size + i, None]
        c = np.linalg.solve(r, Q.transpose(0, 2, 1) @ y)
        E[:, i] = (y - R[:, :, m] @ c)[..., 0]
        A[:, i, used[m]] = c[..., 0] if k else 0
    V = E @ E.transpose(0, 2, 1) / rows.size
    return A[:, :, :n * pm], (V + V.transpose(0, 2, 1)) / 2


def _fit_white(X, U, P, qx, pcap, maxcoef):
    """Fit the model, then add one own lag at a time to each equation whose
    residuals fail Ljung-Box (p < .05), until they pass, reach pcap lags or the
    coefficient cap, or too few time points remain."""
    def white(info, P):
        return _ljungbox(info['E'], info['rows'], max(10, 2 * int(P.max())), P.max(axis=1))
    P = np.array(P)
    A, V, info = var_fit(X, P, None, U, qx)
    lbp = white(info, P)
    while True:
        grow = np.flatnonzero((lbp < .05) & (np.diag(P) < pcap) & (info['ncoef'] < maxcoef))
        if not grow.size:
            break
        P1 = P.copy()
        P1[grow, grow] += 1
        try:
            fit = var_fit(X, P1, None, U, qx)
        except (ValueError, np.linalg.LinAlgError):
            break
        P, (A, V, info) = P1, fit
        lbp = white(info, P)
    return P, A, V, info, lbp


def _ftest(X, U, rows, P, qx, tgt, src):
    """Granger F-test: the target equation (its own lags) vs the same without the
    source lags."""
    Z, cols, P, _ = var_design(X, U, rows, P, qx)
    m = cols[tgt]
    drop = _src_cols(X.shape[0], int(P.max()), Z.shape[0], src)
    return _nested_f(X[tgt, rows], Z[m].T, drop[m], _nruns(X, U, rows))[0]


def _exog_gc(X, U, rows, P, qx, tgt):
    """Respiration -> target: log ratio of the target's residual variances
    without and with respiration, and its F-test."""
    Z, cols, P, _ = var_design(X, U, rows, P, qx)
    m = cols[tgt]
    drop = np.arange(Z.shape[0]) >= X.shape[0] * int(P.max())
    p, rss_u, rss_r = _nested_f(X[tgt, rows], Z[m].T, drop[m], _nruns(X, U, rows))
    return float(np.log(rss_r / rss_u)), p


def _nruns(X, U, rows):
    """Runs of complete samples holding fitted time points: _detrend_std removed
    the mean and slope of each."""
    ok = _complete(X, U)
    run = np.cumsum(np.diff(np.concatenate(([0], ok.astype(int)))) == 1)
    return np.unique(run[rows]).size


def _src_cols(n, pm, nz, src):
    """Regressors holding the lags of the source variable."""
    c = np.arange(nz)
    return (c < n * pm) & (c % n == src)


def _nested_f(y, Z, drop, nr):
    """Wald F-test of the dropped regressors with a heteroskedasticity-robust
    covariance (HC3: MacKinnon & White, 1985) and the residual degrees of freedom
    reduced by the mean and slope removed from each of the nr runs."""
    Q, R = np.linalg.qr(Z)
    b = np.linalg.solve(R, Q.T @ y)
    ru = y - Z @ b
    Zr = Z[:, ~drop]
    rr = y - Zr @ lstsq_qr(Zr, y)
    rss_u, rss_r = float(ru @ ru), float(rr @ rr)
    h = (Q ** 2).sum(axis=1)                          # leverage
    G = np.linalg.solve(R, Q.T * (ru / np.maximum(1 - h, np.finfo(float).eps)))
    C = G[drop] @ G[drop].T                           # HC3 covariance of b, dropped part
    d1 = int(drop.sum())
    d0 = y.size - Z.shape[1]
    d2 = max(d0 - 2 * nr, 1)
    F = float(b[drop] @ np.linalg.solve(C, b[drop])) / d1 * d2 / d0
    return float(betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * max(F, 0.0)))), rss_u, rss_r


def _gcmi_te(Xc, Uc, rows, P, qx, tgt, src, nshift, minshift, rng):
    """Gaussian-copula conditional transfer entropy (bits) src -> tgt given the
    other variables and respiration: half the log ratio of the target's residual
    variances without and with the source's past. Null: the source's lag vectors
    circularly shifted (> minshift samples) against the rest. Returns the value,
    its p and the null's median."""
    n = Xc.shape[0]
    Z, cols, P, _ = var_design(Xc, Uc, rows, P, qx)
    m = cols[tgt]
    is_src = _src_cols(n, int(P.max()), Z.shape[0], src) & m
    y = Xc[tgt, rows]
    Q = np.linalg.qr(Z[m & ~is_src].T)[0]             # the restricted regression, factored once
    ry = y - Q @ (Q.T @ y)
    rss_r = float(ry @ ry)
    W = Z[is_src].T
    n_obs = rows.size
    if n_obs - 2 * minshift < 1:
        raise ValueError(f'compute_coupling: {n_obs} usable time points, too few for the circular shifts '
                         f'of the transfer entropy (more than {2 * minshift}).')
    shift = np.array([0] + [minshift + rng.randi(n_obs - 2 * minshift) for _ in range(nshift)])
    te = np.empty(shift.size)
    step = int(np.clip(32e6 / (8 * W.size), 1, 100))
    for k in range(0, shift.size, step):              # Frisch-Waugh, shifts in blocks
        Ws = W[(np.arange(n_obs) - shift[k:k + step, None]) % n_obs]
        Wr = Ws - Q @ (Q.T @ Ws)
        Qw = np.linalg.qr(Wr)[0]
        e = ry - (Qw @ (Qw.transpose(0, 2, 1) @ ry)[..., None])[..., 0]
        te[k:k + step] = 0.5 * np.log2(rss_r / (e * e).sum(axis=1))
    return float(te[0]), (1 + int((te[1:] >= te[0]).sum())) / (nshift + 1), float(np.median(te[1:]))


def _detrend_std(X):
    """Mean and linear trend of each run of complete samples removed (runs under
    10 samples dropped), then each row scaled to unit variance. Per run: a level
    shift between blocks would otherwise look like lagged prediction."""
    Y = np.full(X.shape, np.nan)
    ok = np.isfinite(X).all(axis=0)
    d = np.diff(np.concatenate(([0], ok.astype(int), [0])))
    for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if e - a < 10:
            continue
        t = np.arange(e - a) - (e - a - 1) / 2
        z = X[:, a:e] - X[:, a:e].mean(axis=1, keepdims=True)
        Y[:, a:e] = z - (z @ t)[:, None] / (t @ t) * t
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')               # no complete run: all NaN
        return Y / np.nanstd(Y, axis=1, ddof=1, keepdims=True)


def _copnorm_rows(X):
    """Copula normalization: ranks -> standard normal (NaN kept)."""
    Y = np.full(X.shape, np.nan)
    for i, x in enumerate(X):
        ok = np.flatnonzero(np.isfinite(x))
        rk = np.empty(ok.size)
        rk[np.argsort(x[ok], kind='stable')] = np.arange(1, ok.size + 1)
        Y[i, ok] = -np.sqrt(2) * erfcinv(2 * rk / (ok.size + 1))
    return Y


def _ljungbox(E, rows, h, p):
    """Ljung-Box p-value of each residual series (lags 1..h, only between time
    points that were both fitted)."""
    n, N = E.shape
    pos = np.full(rows.max() + 1, -1)
    pos[rows] = np.arange(N)
    e = E - E.mean(axis=1, keepdims=True)
    s2 = (e ** 2).sum(axis=1)
    Q = np.zeros(n)
    for k in range(1, h + 1):
        i = np.flatnonzero(rows >= k)
        j = pos[rows[i] - k]
        i, j = i[j >= 0], j[j >= 0]
        with np.errstate(divide='ignore'):
            Q += ((e[:, i] * e[:, j]).sum(axis=1) / s2) ** 2 / np.float64(N - k)
    df = np.maximum(h - np.asarray(p), 1)
    return gammaincc(df / 2, N * (N + 2) * Q / 2)


def _partial_corr(V):
    P = np.linalg.solve(V, np.eye(V.shape[0]))
    d = np.sqrt(np.diag(P))
    pc = -P / np.outer(d, d)
    np.fill_diagonal(pc, 1)
    return pc
