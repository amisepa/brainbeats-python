"""Make the figures of README.md (docs/figures) with the tutorial's commands.

    pip install -e ".[hep,plot]"
    python docs/make_readme_figures.py            # all
    python docs/make_readme_figures.py coherence  # one part: heart, hep, ppg, features, coherence

The sample recordings are downloaded once (brainbeats.fetch_sample); set
BRAINBEATS_DATA to the sample_data folder of a BrainBeats clone to use those
instead. The HEP parts run the EEG cleaning (ICA) and the surrogate heartbeat
control: about 20 min each on a laptop. Each part saves its results in
docs/figures/cache (not in git), so the figures can be redrawn without
recomputing (delete the cache to recompute).
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np                                    # noqa: E402
import matplotlib                                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
import eegprep                                        # noqa: E402

from brainbeats import analyze_heart, fetch_sample, pop_run_features, pop_run_hep   # noqa: E402
from brainbeats import plots                          # noqa: E402

OUT = Path(__file__).resolve().parent / 'figures'
CACHE = OUT / 'cache'
DPI = 110


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=DPI, facecolor='w')
    plt.close(fig)
    print(f'  figures/{name}.png')


def cached(name, compute):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f'{name}.pkl'
    if f.is_file():
        with open(f, 'rb') as fh:
            return pickle.load(fh)
    out = compute()
    with open(f, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def hep_ecg():
    EEG = eegprep.pop_loadset(fetch_sample('sub-047_rest.set'))
    EEG = eegprep.pop_select(EEG, nochannel=['PPG'])
    return pop_run_hep(EEG, heart_signal='ecg', heart_channels=['ECG'], clean_eeg=True,
                       hep_level='both', hep_surrogates=100)


def part_heart():
    EEG = eegprep.pop_loadset(fetch_sample('sub-047_rest.set'))
    heart = cached('hep_ecg', hep_ecg)['brainbeats']['heart']
    save(plots.plot_heartbeats(heart, EEG['srate'], unit='a.u.'), 'heartbeats_ecg')


def part_hep():
    HEP = cached('hep_ecg', hep_ecg)
    save(plots.plot_hep(HEP), 'hep_ecg')
    save(plots.plot_hep_tf(HEP), 'hep_tf')
    save(plots.plot_cfa(HEP), 'hep_cfa')
    save(plots.plot_hep_ics(HEP)[0], 'hep_ics_ecg')


def part_ppg():
    def run(**kw):
        def f():
            EEG = eegprep.pop_loadset(fetch_sample('sub-047_rest.set'))
            H = pop_run_hep(EEG, heart_signal='ppg', heart_channels=['PPG'], clean_eeg=True,
                            **{'ppg_transit': 'auto', **kw})
            R = H['brainbeats']['roi']
            return {'hep': np.asarray(R['hep'], float).ravel(), 'times': np.asarray(R['hep_times']),
                    'pat': H['brainbeats'].get('preprocessings', {}).get('ppg_transit'),
                    'fs': EEG['srate']}
        return f
    ecg = cached('hep_ecg', hep_ecg)['brainbeats']['roi']
    ppg = cached('hep_ppg', run())
    off = cached('hep_ppg_off', run(ppg_transit='off', hep_surrogates=0))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ecg['hep_times'], np.asarray(ecg['hep']).ravel(), 'k', lw=2, label='ECG')
    pat = ppg['pat'] or {}
    lab = 'PPG, shifted back' + (f" by {pat['shift'] / ppg['fs'] * 1000:.0f} ms" if 'shift' in pat else '')
    ax.plot(ppg['times'], ppg['hep'], color=plots._BLUE, lw=2, label=lab)
    ax.plot(off['times'], off['hep'], color=plots._ORANGE, lw=1.5, label='PPG, not shifted')
    ax.axvline(0, color='k', ls='--', lw=0.8)
    ax.axhline(0, color='k', ls=':', lw=0.8)
    ax.set_xlim(ecg['hep_times'][0], ecg['hep_times'][-1])
    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel('HEP (µV)')
    ax.set_title('Frontocentral HEP from the ECG and from the PPG', fontweight='bold')
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, 'hep_ecg_ppg')


def part_features():
    def f():
        EEG = eegprep.pop_loadset(fetch_sample('sub-047_rest.set'))
        EEG = eegprep.pop_select(EEG, nochannel=['PPG'])
        EEG, F = pop_run_features(EEG, heart_signal='ecg', heart_channels=['ECG'], clean_eeg=True)
        return {'F': F, 'chanlocs': EEG['brainbeats']['eeg_chanlocs']}
    r = cached('features', f)
    save(plots.plot_features_psd(r['F']), 'features_psd')
    save(plots.plot_eeg_features(r['F'], r['chanlocs']), 'features_eeg')


def part_coherence():
    M = eegprep.pop_loadset(fetch_sample('sub-022_ses-2_meditation.set'))
    labels = [c['labels'] for c in M['chanlocs']]
    fs = M['srate']
    lat = {e['type']: float(e['latency']) for e in M['event']}
    fig, axs = plt.subplots(3, 2, figsize=(13, 8.5))
    for j, (block, title) in enumerate((('baseline', 'Rest'),
                                        ('pre-meditation', 'Meditation, slow breathing'))):
        a, b = int(round(lat[f'{block}-begin'])) - 1, int(round(lat[f'{block}-end']))
        res = analyze_heart(M['data'][labels.index('ECG'), a:b], fs)
        resp = M['data'][labels.index('RESP'), a:b]
        c = res.hrv['frequency']['coherence']
        print(f"  {block}: coherence score {c['score']:.2f}, at {c['freq']:.3f} Hz")
        plots.plot_coherence(res, axes=(axs[0, j], axs[2, j]), title=title, ylim=(0, 8))
        axs[1, j].plot(np.arange(resp.size) / fs, resp, color=plots._BLUE, lw=0.8)
        axs[1, j].set_ylabel('Respiration (a.u.)')
        axs[1, j].set_yticks([])
        for ax in axs[:, j]:
            ax.set_xlim(0, 300)
        axs[0, j].set_ylim(650, 1150)
    fig.tight_layout()
    save(fig, 'coherence')


PARTS = {'heart': part_heart, 'hep': part_hep, 'ppg': part_ppg, 'features': part_features,
         'coherence': part_coherence}

if __name__ == '__main__':
    warnings.simplefilter('ignore')
    for name in sys.argv[1:] or PARTS:
        print(name)
        PARTS[name]()
