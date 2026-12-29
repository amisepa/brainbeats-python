"""run_hep's PPG pulse arrival time ('ppg_transit', ppg_transit_shift) follows
brainbeats_process.m: no shift unless chosen ('off' by default, with a
warning); a number shifts by that delay, 'auto' measures it on an ECG channel
(resampled to the EEG rate) and stops without one, 'default' uses default_pat
(113 ms to the onsets, 252 ms to the upslopes, 407 ms to the systolic peaks),
'eeg' stops when the cardiac field artifact is not clear. For the coupling,
'default' is the default."""
import warnings

import numpy as np
import pytest

from brainbeats.run_hep import ppg_transit_shift

FS = 250.0
PAT = 0.120     # s


def _beats(n_sec, seed=1):
    rng = np.random.default_rng(seed)
    t, out = 0.6, []
    while t < n_sec - 1:
        out.append(t)
        t += 0.857 + 0.05 * np.sin(2 * np.pi * 0.25 * t) + 0.01 * rng.standard_normal()
    return np.array(out)


def _ecg(beats, fs, n_sec, seed=2):
    rng = np.random.default_rng(seed)
    tt = np.arange(int(n_sec * fs)) / fs
    x = np.zeros(tt.size)
    for b in beats:
        for mu, sd, a in ((-0.2, 0.025, 0.15), (-0.03, 0.01, -0.1), (0, 0.01, 1.2),
                          (0.03, 0.01, -0.25), (0.25, 0.04, 0.3)):
            x += a * np.exp(-(tt - b - mu) ** 2 / (2 * sd ** 2))
    return x + 0.02 * rng.standard_normal(tt.size)


def _ppg_beats(beats):
    return np.round((beats + PAT) * FS)               # 0-based samples


def _cardio(labels, data, srate):
    return {'chanlocs': [{'labels': lab} for lab in labels], 'data': np.atleast_2d(data),
            'srate': srate}


def test_number():
    pk = _ppg_beats(_beats(60))
    out, info = ppg_transit_shift({'ppg_transit': 100}, None, None, FS, pk)
    np.testing.assert_array_equal(out, (pk - 25)[pk - 25 >= 0])
    assert info['method'] == 'user'


def test_off_warns_and_keeps_the_pulses():
    pk = _ppg_beats(_beats(60))
    with pytest.warns(UserWarning, match="'ppg_transit' is 'off'"):
        out, info = ppg_transit_shift({'ppg_transit': 'off'}, None, None, FS, pk)
    np.testing.assert_array_equal(out, pk)
    assert info == {}


@pytest.mark.parametrize('ecg_fs', [FS, 500.0])
def test_auto_from_ecg(ecg_fs, capsys):
    beats = _beats(120)
    pk = _ppg_beats(beats)
    card = _cardio(['PPG', 'ECG'], np.vstack([np.zeros(int(120 * ecg_fs)), _ecg(beats, ecg_fs, 120)]),
                   ecg_fs)
    out, info = ppg_transit_shift({'ppg_transit': 'auto'}, card, None, FS, pk)
    assert abs(info['median'] - 1000 * PAT) < 8
    assert info['method'] == 'estimated from ECG channel ECG'
    shift = pk.size and (pk[-1] - out[-1])
    assert abs(shift - PAT * FS) <= 2


def test_auto_without_ecg_stops():
    pk = _ppg_beats(_beats(60))
    rng = np.random.default_rng(3)
    X = rng.standard_normal((8, int(60 * FS)))
    with pytest.raises(ValueError, match='No ECG channel'):
        ppg_transit_shift({'ppg_transit': 'auto'}, _cardio(['PPG'], np.zeros(int(60 * FS)), FS),
                          X, FS, pk)


def test_named_channel_missing():
    with pytest.raises(ValueError, match="'EKG2' \\('ppg_transit'\\) not found"):
        ppg_transit_shift({'ppg_transit': 'EKG2'}, _cardio(['PPG'], np.zeros(100), FS),
                          None, FS, np.array([10.0]))


def test_eeg_without_clear_artifact_stops():
    pk = _ppg_beats(_beats(60))
    X = np.random.default_rng(4).standard_normal((8, int(60 * FS)))
    with pytest.raises(ValueError, match="not clear enough.*'default' for 113 ms"):
        ppg_transit_shift({'ppg_transit': 'eeg'}, None, X, FS, pk)


def test_no_shift_unless_chosen():
    """Without 'ppg_transit' (or None, ''), no shift even with an ECG channel."""
    beats = _beats(60)
    pk = _ppg_beats(beats)
    card = _cardio(['PPG', 'ECG'], np.vstack([np.zeros(int(60 * FS)), _ecg(beats, FS, 60)]), FS)
    for params in ({}, {'ppg_transit': None}, {'ppg_transit': ''}):
        with pytest.warns(UserWarning, match="'ppg_transit' is 'off' \\(the default\\)"):
            out, info = ppg_transit_shift(params, card, None, FS, pk)
        np.testing.assert_array_equal(out, pk)
        assert info == {}


@pytest.mark.parametrize('mode, pat', [('valleys', 113.0), ('upslope', 252.0), ('peaks', 407.0)])
def test_default(mode, pat):
    pk = _ppg_beats(_beats(60))
    with pytest.warns(UserWarning, match=f'default pulse arrival time of {pat:.0f} ms'):
        out, info = ppg_transit_shift({'ppg_transit': 'default', 'ppg_detect_mode': mode},
                                      None, None, FS, pk)
    shift = round(pat / 1000 * FS)
    np.testing.assert_array_equal(out, (pk - shift)[pk - shift >= 0])
    assert info['method'] == 'default' and info['median'] == pat and info['shift'] == shift
    assert 'ds003838' in info['source'] and 'note' not in info


def test_coupling_shifts_by_default(capsys):
    """Coupling: 'default' unless set, without a warning; 'off' warns about the lags."""
    pk = _ppg_beats(_beats(60))
    base = {'analysis': 'coupling', 'ppg_detect_mode': 'upslope'}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out, info = ppg_transit_shift(base, None, None, FS, pk)
    np.testing.assert_array_equal(out, (pk - 63)[pk - 63 >= 0])
    assert info['median'] == 252 and '62 resting recordings' in info['source']
    assert 'Coupling: ' in capsys.readouterr().out
    with pytest.warns(UserWarning, match='EEG-first'):
        out, info = ppg_transit_shift({**base, 'ppg_transit': 'off'}, None, None, FS, pk)
    np.testing.assert_array_equal(out, pk)
    assert info == {}
