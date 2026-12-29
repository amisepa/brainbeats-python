"""analyze_heart, the documented entry point: identical to MATLAB's
brainbeats_process (features mode, EEG off) on the e2e references; right beats,
NN intervals and coherence frequency on synthetic ECG and PPG; the channel
choice; options checked; the README example runs and prints what it shows."""
import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

from brainbeats import HeartResult, analyze_heart
from heart_reference import case_files, load_case, same_tree, vec
from synthetic_signals import FS, beat_times, ecg, ppg

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

E2E = case_files('e2e')
DOMAINS = ('time', 'frequency', 'nonlinear')


@pytest.mark.skipif(not E2E, reason='no e2e reference files')
@pytest.mark.parametrize('path', E2E, ids=[f.stem for f in E2E])
def test_e2e_matches_matlab(path):
    c = load_case(path)
    args = list(c['args'])
    opts = {args[i]: args[i + 1] for i in range(0, len(args), 2)}
    p = c['params']
    kw = {'hrv_spec': p['hrv_spec'], 'hrv_norm': bool(p['hrv_norm']),
          'hrv_overlap': p['hrv_overlap']}
    if 'ectopic_rule' in opts:
        kw['ectopic_rule'] = opts['ectopic_rule']
    if 'ppg_detect_mode' in opts:
        kw['ppg_detect_mode'] = opts['ppg_detect_mode']
    data = np.atleast_2d(np.asarray(c['data'], float))
    labels = [str(s) for s in np.atleast_1d(c['labels'])]
    hrv = tuple(d for d in DOMAINS if bool(p[f'hrv_{d}']))
    res = analyze_heart(data, float(c['fs']), opts['heart_signal'], labels=labels, hrv=hrv, **kw)
    assert isinstance(res, HeartResult)
    ref = c['pre']
    assert res.channel == ref['heart_channel_used']
    np.testing.assert_allclose(res.nn, vec(ref['NN']), rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.nn_times, vec(ref['NN_times']), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(res.bad, vec(ref['bad_heartbeats']).astype(bool))
    np.testing.assert_array_equal(res.interpolated,
                                  vec(ref['interpolated_heartbeats']).astype(bool))
    for got, k in ((res.abnormal_percent, 'abnormal_heartbeats_percent'),
                   (res.sqi_mean, 'heart_SQI_mean'), (res.sqi_bad_percent, 'heart_SQI_badportion'),
                   (res.rr_alternation, 'rr_alternation')):
        assert abs(got - float(ref[k])) < 1e-9, k
    if 'rpeak_qa' in ref:
        assert res.rpeak_qa['flag'] == ref['rpeak_qa']['flag']
    same_tree(res.hrv, c['hrv'], 'HRV')


def _ecg_case(n_sec=300, seed=1, f_mod=0.25):
    return beat_times(n_sec, seed, f_mod), int(n_sec * FS)


def test_synthetic_ecg():
    beats, n = _ecg_case()
    res = analyze_heart(ecg(beats, n, 2), FS)
    assert res.channel == 'ECG'
    assert res.rr_times.size == beats.size - 1                  # the first beat closes no interval
    assert np.max(np.abs(res.rr_times - beats[1:])) < 0.004
    assert not res.interpolated.any() and not res.bad.any()
    np.testing.assert_allclose(res.nn, np.diff(beats), atol=0.003)
    assert res.sqi_mean >= 0.9 and res.abnormal_percent == 0
    assert set(res.hrv) == set(DOMAINS)
    assert abs(res.hrv['time']['heart_rate'] - np.mean(60 / np.diff(beats))) < 0.2
    assert res.hrv['frequency']['hf'] > res.hrv['frequency']['lf']   # 0.25-Hz modulation
    assert {'score', 'ratio', 'freq'} <= set(res.hrv['frequency']['coherence'])
    assert res.rpeak_qa['flag'] == 'ok'


def test_coherence_frequency():
    """A 0.1-Hz heart rhythm: the coherence peak at 0.1 Hz, and LF above HF."""
    beats, n = _ecg_case(f_mod=0.1)
    res = analyze_heart(ecg(beats, n, 2), FS, hrv=('frequency',))
    assert set(res.hrv) == {'frequency'}
    assert abs(res.hrv['frequency']['coherence']['freq'] - 0.1) < 0.005
    assert res.hrv['frequency']['lf'] > res.hrv['frequency']['hf']


def test_synthetic_ppg():
    beats = beat_times(300, 3)
    n = int(300 * FS)
    res = analyze_heart(-ppg(beats, n, 4), FS, 'ppg', hrv=False)     # light-intensity PPG
    assert res.channel == 'PPG' and res.polarity == -1 and res.rpeak_qa is None
    assert res.hrv == {}
    assert abs(res.nn.size - (beats.size - 1)) <= 1
    assert abs(np.mean(res.nn) - np.mean(np.diff(beats))) < 0.002


def test_ppg_upslope_is_the_default():
    """analyze_heart and run_features time a PPG at the upslopes; 'valleys' on request."""
    from brainbeats.run_features import run_features
    beats = beat_times(120, 3)
    x = ppg(beats, int(120 * FS), 4)
    res = analyze_heart(x, FS, 'ppg', hrv=False)
    up = analyze_heart(x, FS, 'ppg', hrv=False, ppg_detect_mode='upslope')
    on = analyze_heart(x, FS, 'ppg', hrv=False, ppg_detect_mode='valleys')
    assert res.params['ppg_detect_mode'] == 'upslope'
    np.testing.assert_array_equal(res.beats, up.beats)
    assert np.median(res.beats - on.beats) > 0.03 * FS
    F, p = run_features(ECG=x, params={'heart_signal': 'ppg', 'fs': FS, 'hrv_time': True})
    assert p['ppg_detect_mode'] == 'upslope'
    np.testing.assert_array_equal(F['heart']['NN'], res.nn)


def test_channel_choice():
    """Two ECG channels, the first flat for 30 s: the second is used."""
    beats, n = _ecg_case(120)
    x = ecg(beats, n, 2)
    flat = x.copy()
    flat[int(40 * FS):int(70 * FS)] = 0
    res = analyze_heart(np.vstack([flat, x]), FS, hrv=('time',))
    assert res.channel == 'ECG2' and res.abnormal_percent == 0
    res = analyze_heart(np.vstack([flat, x]), FS, labels=['chest', 'arm'], hrv=False)
    assert res.channel == 'arm'


def test_options_checked():
    x = np.zeros(1000)
    with pytest.raises(TypeError, match='ecg_peak_thresh'):
        analyze_heart(x, FS, ecg_peak_thresh=0.3)
    with pytest.raises(ValueError, match="'ecg' or 'ppg'"):
        analyze_heart(x, FS, 'rr')
    with pytest.raises(ValueError, match='labels'):
        analyze_heart(np.zeros((2, 1000)), FS, labels=['a'])
    with pytest.raises(ValueError, match='fs'):
        analyze_heart(x, 0)
    with pytest.raises(ValueError, match='domain'):
        analyze_heart(x, FS, hrv=('spectral',))


def test_quiet_unless_verbose(capsys):
    beats, n = _ecg_case(60)
    x = ecg(beats, n, 2)
    analyze_heart(x, FS, hrv=('time',))
    assert capsys.readouterr().out == ''
    analyze_heart(x, FS, hrv=('time',), verbose=True)
    assert 'R peaks' in capsys.readouterr().out


README = Path(__file__).resolve().parents[1] / 'README.md'


@pytest.mark.skipif(not README.is_file(), reason='no README next to the tests')
def test_readme_example():
    """The quick example runs and prints the numbers shown under it (to 1%)."""
    text = README.read_text(encoding='utf-8')
    m = re.search(r'## Heart and HRV from an array.*?```python\n(.*?)```\s+```\n(.*?)```', text, re.S)
    assert m, 'quick example not found in README.md'
    code, shown = m.groups()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, 'README example', 'exec'), {})
    num = r'-?\d+(?:\.\d+)?'
    got = [float(v) for v in re.findall(num, out.getvalue())]
    want = [float(v) for v in re.findall(num, shown)]
    assert len(got) == len(want), out.getvalue()
    np.testing.assert_allclose(got, want, rtol=0.01, atol=0.3)
