"""report_coupling - The brain-heart coupling analysis in sentences: how strongly
EEG power and the heart period fluctuate together beyond respiration
(comodulation coherence), in which direction, directly or through respiration and
the other EEG bands (Granger causality), in which frequency range, and how far to
trust it. Python port of the text of report_coupling.m (its figure is not ported).

Copyright (C) Cedric Cannard, BrainBeats 2026 (MATLAB and Python).
"""
from __future__ import annotations

import numpy as np

from .compute_comod import ECG_REGION
from .matlab_utils import matlab_round
from .coupling_links import coupling_links, model_checks, text

__all__ = ['report_coupling']


def data_summary(S):
    """coupling_data_summary.m: (heartbeats, duration in s, mean heart rate in bpm) of the grid
    samples with a heart period and the band power of at least one region ('uniform' grid: the
    heartbeats are the duration times the heart rate, rounded)."""
    heart = np.asarray(S['heart'], float).ravel()
    eeg = np.asarray(S['eeg'], float).reshape(-1, heart.size)
    ok = np.isfinite(heart) & np.isfinite(eeg).any(axis=0)
    hr = 60000 / heart[ok].mean() if ok.any() else np.nan
    if str(S['grid']).lower() == 'beat':
        return int(ok.sum()), float(heart[ok].sum()) / 1000, hr
    dur = ok.sum() / float(S['fs_out'])
    return int(matlab_round(dur * hr / 60)), float(dur), hr


def report_coupling(out, S, verbose=True):
    """The interpretation, as a list of sentences (printed with verbose).

    out: output of compute_coupling (out['comod'], of compute_comod, optional);
    S: output of get_coupling_series."""
    L, _, t, _ = coupling_links(out, S)
    regs = [r['name'] for r in S['regions']]
    bands = list(S['band_names'])
    low = dict(zip(bands, np.atleast_2d(S['bands'])[:, 0]))
    lines = []
    n_beats, dur, hr = data_summary(S)
    lines.append('Data: %d heartbeats (%.1f min of clean EEG and heart signal), mean heart rate %.0f bpm, '
                 '%d regions x %d bands.' % (n_beats, dur / 60, hr,
                                             len(regs), len(bands)))
    if out.get('comod'):
        lines += _comod_lines(out['comod'])
    D, M, U = ([k for k in L if k['class'] == c] for c in ('direct', 'mediated', 'uncorrected'))
    lines.append('Direction (Granger causality): %d EEG <-> heart links tested; %d significant after FDR '
                 '(direct), %d only before correction (about %.1f would be by chance at p < .05).'
                 % (len(L), len(D), len(U), 0.05 * len(L)))

    # direct links, both directions of a pair in one sentence, strongest first
    pairs = {}
    for k in D:
        pairs.setdefault((k['region'], k['band']), []).append(k)
    for (reg, band), d in sorted(pairs.items(), key=lambda kv: -max(k['gc'] for k in kv[1])):
        both = [k for k in L if k['region'] == reg and k['band'] == band]
        if len(d) == 2:
            hi, lo = (d[0], d[1]) if d[0]['gc'] >= d[1]['gc'] else (d[1], d[0])
            s = ('%s %s <-> heart: direct in both directions (not explained by respiration or the other bands); '
                 '%s stronger (GC %.3f vs %.3f), q <= %.3g, %s.'
                 % (reg, band, _dir_word(hi), hi['gc'], lo['gc'], max(k['q'] for k in d),
                    _freq_word(d[0]['lf'] + d[1]['lf'], d[0]['hf'] + d[1]['hf'])))
            dom = hi
        else:
            dom = d[0]
            s = ('%s: direct (not explained by respiration or the other bands), GC %.3f, q = %.3g, %s.'
                 % (_link_name(dom), dom['gc'], dom['q'], _freq_word(dom['lf'], dom['hf'])))
            if len(both) == 2 and both[2 - dom['dir']]['gc'] > dom['gc']:
                dom = None                                 # not the net direction: no TRGC claim
        if dom is not None and not dom['trgc_ok']:
            s += (' The net direction does not reverse with time (time-reversed GC): it may come from noise or '
                  'mixing.')
        lines.append(s)
    if M:
        lines.append('Pairwise only (the association runs through respiration or the other bands): '
                     + ', '.join(_link_name(k) for k in M) + '.')
    if U:
        lines.append('Significant before correction only (treat as exploratory): '
                     + ', '.join(_link_name(k) for k in U) + '.')
    if not D and not M:
        lines.append('No directed (Granger) EEG <-> heart link stands out in this recording.')
    if any(low[k['band']] >= 13 for k in D):
        lines.append('Beta (and faster) power, at temporal and frontal sites above all, often carries scalp muscle '
                     'activity (EMG), which follows arousal and posture along with heart rate: check that the '
                     'cleaning removed muscle components before reading these links as cortical.')

    # Respiration
    if S.get('resp') is None or np.size(S['resp']) == 0:
        lines.append('Respiration: none in the model. HF coupling may be the respiratory drive of both the heart '
                     'and the EEG: record respiration, or use the ECG- or PPG-derived respiration.')
    else:
        coh = np.atleast_1d(out['resp_heart_coh'])
        qual = 'tracks breathing well'
        if coh.max() < 0.5:
            qual = 'tracks breathing only partly'
        if coh.max() < 0.2:
            qual = 'does not seem to track breathing: HF results may still hold the respiratory drive'
        lines.append('Respiration (%s): coherence with the heart period in HF %s, so it %s.'
                     % (S['resp_source'].replace('+', ' + '), ' / '.join(text('%.2f', c) for c in coh), qual))
        e = [k for k in t if k['model'] == 'exogenous' and k['target'] != 'heart' and k['target'] in bands]
        hit = [k for k in e if k['p_F'] < 0.05 / len(e)]
        if hit:
            lines.append('Respiration modulates EEG power (Bonferroni): '
                         + ', '.join(f"{k['region']} {k['target']}" for k in hit) + '.')
    share = S['cfa'].get('share_var') if S.get('cfa') else None
    if share is not None and np.size(share):
        lines.append(text("Cardiac field: removed by '%s' (median %.1f%% of a channel's variance, max %.1f%%) "
                          'before the band powers.', S['cfa']['method'], 100 * np.median(share),
                          100 * np.nanmax(share)))

    # Model checks
    bad, spc = model_checks(out)
    if bad.any():
        lines.append("Model check: residuals not white in %s (Ljung-Box): those regions' results are less reliable."
                     % ', '.join(r for r, b in zip(regs, bad) if b))
    else:
        lo, hi = np.nanmin(spc), np.nanmax(spc)
        rng = '%.0f-%.0f' % (lo, hi)
        if np.floor(lo + 0.5) == np.floor(hi + 0.5):
            rng = '%.0f' % lo
        lines.append(f'Model check: residuals white in every region; {rng} samples per coefficient.')
    if out['warnings']:
        lines.append(f"{len(out['warnings'])} warning(s): see out.warnings.")
    lines.append('Read with care: a direction is temporal precedence (Granger), not proof of causation; an '
                 'unrecorded source (e.g., brainstem arousal) reaching the heart and the cortex at different delays '
                 'makes one appear to lead. GC values compare across recordings with the same settings.')
    if verbose:
        print('\nBrain-heart coupling report')
        for s in lines:
            print('  - ' + s)
    return lines


def _comod_lines(C):
    """Sentences on the comodulation coherence."""
    def pick(meas, ecg):
        return [k for k in C['table'] if k['measure'] == meas and (k['region'] == ECG_REGION) == ecg]
    pc, lg = pick('PCOH', False), pick('LAG', False)
    n_sig = sum(k['p_corr'] < 0.05 for k in pc)
    cond = 'given respiration' if C['cond_names'] else 'no respiration to condition on'
    s = ('Strength (comodulation coherence of EEG power and the heart period, %s; %d segments of %g s): %d of %d '
         'region x band x LF/HF cells above the circular-shift null (p < .05 corrected)'
         % (cond, C['K'], C['seglen'], n_sig, len(pc)))
    if n_sig:
        top = max((k for k in pc if not np.isnan(k['value'])),
                  key=lambda k: k['value'] * (k['p_corr'] < 0.05))
        lag = [k for k in lg if all(k[c] == top[c] for c in ('region', 'band', 'freq'))]
        s += ('; strongest %s %s in %s (+%.3f over the null, p = %.3g corrected), %s'
              % (top['region'], top['band'], top['freq'], top['value'], top['p_corr'], _lag_word(lag)))
    lines = [s + '.']
    ep = [k for k in pick('PCOH', True) if k['freq'] == 'LF']
    if ep:
        top = max(ep, key=lambda k: k['value'])
        lag = next(k['value'] for k in pick('LAG', True) if k['freq'] == 'LF' and k['band'] == top['band'])
        lines.append(text("ECG reference: the ECG channel's own envelopes reach +%.2f over the null in LF (%s) at a "
                          'lag of %.1f s; a cardiac signal leaking into the EEG would give EEG lags near that '
                          'value.', top['value'], top['band'], lag))
    lines.append('A lag is temporal precedence, not causation: arousal, muscle tone or blood pressure reaching the '
                 'cortex and the heart at different delays gives one too. The Granger model below tests direction '
                 'given the other bands and respiration (when recorded).')
    return lines


def _lag_word(lag):
    """An order only when the confidence interval of the lag excludes 0."""
    if not lag or np.isnan(lag[0]['value']):
        return 'lag undefined'
    v, lo, hi = lag[0]['value'], lag[0]['lo'], lag[0]['hi']
    ci = text('95%% CI %.1f to %.1f s', lo, hi)
    if not (lo > 0 or hi < 0):
        return f'lag {v:+.1f} s, {ci} (no clear order)'
    if v > 0:
        return f'EEG power changing {v:.1f} s before the heart period ({ci})'
    return f'the heart period changing {-v:.1f} s before EEG power (lag {ci})'


def _link_name(k):
    return '%s %s -> heart' % (k['region'], k['band']) if k['dir'] == 1 else 'heart -> %s %s' % (k['region'], k['band'])


def _dir_word(k):
    return f"{k['band']} -> heart" if k['dir'] == 1 else f"heart -> {k['band']}"


def _freq_word(lf, hf):
    if lf > 1.5 * hf:
        return 'mostly in LF (0.04-0.15 Hz)'
    if hf > 1.5 * lf:
        return 'mostly in HF (0.15-0.4 Hz)'
    return 'in both LF and HF'
