"""coupling_links - The directed EEG <-> heart links of compute_coupling sorted
into classes, and the quality checks of the recording. Used by report_coupling.
Python port of coupling_links.m.

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import numpy as np

__all__ = ['coupling_links']

_NAN = float('nan')


def coupling_links(out, S):
    """Links and checks of a coupling analysis.

    out: output of compute_coupling (out['comod'], of compute_comod, optional);
    S: output of get_coupling_series. Returns (L, chk, t, R):
      L    list of dicts: region, band, dir (1 EEG -> heart, 2 heart -> EEG), gc
           (conditional), q (FDR), p, p_pair (pairwise), lf and hf (GC in each
           band), class ('direct' q < .05, 'mediated' pairwise only, 'uncorrected'
           p < .05 only, 'none'), trgc_ok (it is the net direction, and the net
           direction reverses on reversed time); p_lf, p_hf (bootstrap,
           uncorrected); pairwise GC: pair, pair_lf, pair_hf, q_pair; conditional
           transfer entropy (bits): te, p_te, q_te
      chk  list of (check, result, status: 'g' good, 'y' caution, 'r' poor, 'n' note)
      t    out['table']
      R    list of dicts: respiration -> region and band (band '': -> heart): region,
           band, gc, p
    """
    t = out['table']
    regs = [r['name'] for r in S['regions']]
    bands = list(S['band_names'])
    cells = {}
    for row in t:
        cells.setdefault((row['region'], row['source'], row['target'], row['measure'], row['model'],
                          row['freq']), row)

    L = []
    for reg in regs:
        for band in bands:
            tr = cells.get((reg, band, 'heart', 'TRGC', 'conditional', 'all'))
            for d, src, tgt in ((1, band, 'heart'), (2, 'heart', band)):
                def get(meas, model, freq, col):
                    row = cells.get((reg, src, tgt, meas, model, freq))
                    return _NAN if row is None else row.get(col, _NAN)
                c = cells.get((reg, src, tgt, 'GC', 'conditional', 'all'))
                if c is None:
                    continue
                p, q, p_pair = c['p_F'], c.get('q', c['p_F']), get('GC', 'pairwise', 'all', 'p_F')
                if q < 0.05:
                    cls = 'direct'
                elif p_pair < 0.05 and p >= 0.05:
                    cls = 'mediated'
                elif p < 0.05:
                    cls = 'uncorrected'
                else:
                    cls = 'none'
                ok = True
                if tr is not None and cls == 'direct':
                    back = cells[(reg, tgt, src, 'GC', 'conditional', 'all')]
                    net = c['value'] - back['value']       # along this link; on reversed time:
                    net_rev = net - (3 - 2 * d) * tr['value']      # TRGC = net - reversed net, EEG -> heart
                    ok = bool(net > 0 and net_rev < 0)
                L.append({'region': reg, 'band': band, 'dir': d, 'gc': c['value'], 'q': q, 'p': p,
                          'p_pair': p_pair, 'lf': get('GC', 'conditional', 'LF', 'value'),
                          'hf': get('GC', 'conditional', 'HF', 'value'), 'class': cls, 'trgc_ok': ok,
                          'p_lf': get('GC', 'conditional', 'LF', 'p'), 'p_hf': get('GC', 'conditional', 'HF', 'p'),
                          'pair': get('GC', 'pairwise', 'all', 'value'),
                          'pair_lf': get('GC', 'pairwise', 'LF', 'value'),
                          'pair_hf': get('GC', 'pairwise', 'HF', 'value'),
                          'q_pair': get('GC', 'pairwise', 'all', 'q'),
                          'te': get('TE', 'conditional', 'all', 'value'),
                          'p_te': get('TE', 'conditional', 'all', 'p'),
                          'q_te': get('TE', 'conditional', 'all', 'q')})

    R = [{'region': e['region'], 'band': e['band'], 'gc': e['value'], 'p': e['p']} for e in t
         if e['model'] == 'exogenous' and (e['target'] == 'heart' or e['target'] in bands)]

    # Checks
    bad, spc = model_checks(out)
    chk = []
    if S.get('resp') is None or np.size(S['resp']) == 0:
        chk.append(('Respiration', 'none', 'r'))
    else:
        v = float(np.max(out['resp_heart_coh']))
        chk.append(('Respiration tracks breathing', text('HF coherence %.2f', v),
                    'r' if v < 0.2 else 'y' if v < 0.5 else 'g'))
    chk.append(('Residuals white', '%d of %d regions' % (np.sum(~bad), len(regs)), 'y' if bad.any() else 'g'))
    chk.append(('Samples per coefficient', '%.0f (>= 10)' % np.nanmin(spc), 'r' if np.nanmin(spc) < 10 else 'g'))
    share = S['cfa'].get('share_var') if S.get('cfa') else None
    if share is not None and np.size(share):
        chk.append(('Cardiac field removed',
                    text('%s, median %.1f%%', S['cfa']['method'], 100 * np.median(share)), 'g'))
    else:
        chk.append(('Cardiac field removed', 'no', 'y'))
    if out.get('comod'):
        C = out['comod']
        chk.append(('Comodulation segments', '%d of %g s' % (C['K'], C['seglen']), 'y' if C['K'] < 20 else 'g'))
    chk.append(('Chance level (Granger)', '%d tests: ~%.1f expected at p < .05' % (len(L), 0.05 * len(L)), 'n'))
    return L, chk, t, R


def model_checks(out):
    """Per modelled region: residuals not white (Ljung-Box, Bonferroni over the
    variables), and samples per coefficient."""
    # one entry per region: a region that was not modelled is not 'bad', and its
    # samples per coefficient are NaN (MATLAB's min and max ignore them)
    M = out['models']
    bad = np.array([m.get('ljungbox_p') is not None and
                    bool(np.any(np.asarray(m['ljungbox_p']) * len(m['ljungbox_p']) < 0.01)) for m in M])
    spc = np.array([m['samples_per_coef'] if m.get('ljungbox_p') is not None else np.nan for m in M], float)
    return bad, spc


def text(fmt, *v):
    """MATLAB sprintf: NaN and Inf spelled as MATLAB does."""
    return (fmt % v).replace('+nan', 'NaN').replace('nan', 'NaN').replace('inf', 'Inf') \
        if any(isinstance(x, (float, np.floating)) and not np.isfinite(x) for x in v) else fmt % v
