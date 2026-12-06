"""Regression checks for feature reuse with the original calibration path."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


F = load('reuse_features', HERE / 'MELD-CNN/features.py')
sys.path.insert(0, str(HERE / 'Hoque'))
H = load('reuse_hoque', HERE / 'Hoque/binary_delta.py')


@pytest.fixture(scope='module')
def reference():
    cfg = yaml.safe_load((HERE / 'MELD-CNN/config.yaml').read_text(encoding='utf-8'))
    cfg['sample_rate_hz'] = 100
    cfg['features'].update(descriptor_samples=2, hop_samples=1)
    cfg.update(evaluation_window_samples=2, evaluation_stride_samples=2)
    rng = np.random.default_rng(2043)
    times = np.arange(1200) / 100.
    values = rng.normal(size=(len(times), 13)) + np.arange(13)
    rec = F.Recording('F0L', values, times, np.zeros(len(times), dtype=np.int64))
    return cfg, rec, F.fit_bank(rec, cfg)


def legacy_sequences(rec, bank, cfg, onset):
    ends, desc, seg = F.descriptors(rec, cfg)
    raw, masks = F.raw_profiles(ends, desc, seg, bank, cfg)
    lag_ends, lraw, lmask, _ = F.lag_raw(rec, bank, cfg, cfg['start_seconds'])
    np.testing.assert_array_equal(ends, lag_ends)
    base = np.concatenate([np.log1p(raw / np.asarray(bank['maxima'])), masks], 1).astype(np.float32)
    lag = np.concatenate([np.log1p(lraw / np.asarray(bank['lag_maxima'])), lmask], 1).astype(np.float32)
    meta = F.window_metadata(rec, cfg, onset)
    grid, keep = F._grid(ends, seg, meta.right_sample_index.to_numpy() + 1, cfg['features']['sequence_length'])
    return base[grid].transpose(0, 2, 1).copy(), lag[grid].transpose(0, 2, 1).copy(), meta.loc[keep].reset_index(drop=True)


@pytest.mark.parametrize('offset,warmup,start,gap', [
    (0., 0., 0., False), (2.3, 0., 2.5, False), (0., .5, .2, False), (0., 0., 0., True),
])
def test_sequences_match_original_contexts_and_timestamp_rules(reference, offset, warmup, start, gap):
    cfg, rec, bank = reference
    cfg = deepcopy(cfg)
    cfg.update(warmup_seconds=warmup, start_seconds=start)
    times = rec.times + offset
    segments = rec.segments.copy()
    if gap:
        times = times.copy()
        times[600:] += 1.
        segments[600:] = 1
    sample = F.Recording('F1M', rec.values, times, segments)
    expected = legacy_sequences(sample, bank, cfg, 7. + offset)
    actual = F.raw_sequences(sample, bank, cfg, 7. + offset)
    for a, b in zip(actual[:2], expected[:2]):
        assert np.array_equal(a, b)
    pd.testing.assert_frame_equal(actual[2], expected[2], check_exact=True)


def test_integral_mmd_matches_direct_kernel_means():
    x = np.array([[0., 1.], [2., 3.], [4., 2.], [1., 5.]])
    for kernel in (F.gaussian_kernel(x, 2., [.5, 1., 2.]), F.energy_kernel(x)):
        bounds = (*[np.array([i]) for i in (0, 2, 2, 4)], np.array([True]))
        integral, tol = F._kernel_integral(kernel)
        score = F._integral_scores(integral, bounds, tol)[0]
        expected = kernel[:2, :2].mean() + kernel[2:, 2:].mean() - 2 * kernel[:2, 2:].mean()
        assert score == pytest.approx(max(expected, 0.), abs=1e-14)


def test_reuse_does_not_read_future_samples(reference):
    cfg, rec, bank = reference
    changed = rec.values.copy()
    changed[900:] += 50.
    other = F.Recording(rec.name, changed, rec.times, rec.segments)
    a, b = F.raw_sequences(rec, bank, cfg), F.raw_sequences(other, bank, cfg)
    past = a[2].right_sample_index.to_numpy() < 900
    assert past.any()
    for old, new in zip(a[:2], b[:2]):
        assert np.array_equal(old[past], new[past])
    assert not np.array_equal(a[0][~past], b[0][~past])


def test_empty_meld_crop_raises(reference):
    _, rec, _ = reference
    with pytest.raises(ValueError, match='empty crop'):
        F.crop(rec, 100.)


@pytest.mark.parametrize('kind', ['nan_time', 'nan_value', 'backwards', 'short'])
def test_meld_rejects_invalid_csv(tmp_path, kind):
    cfg = yaml.safe_load((HERE / 'MELD-CNN/config.yaml').read_text(encoding='utf-8'))
    times = np.arange(300) / cfg['sample_rate_hz']
    values = np.ones((len(times), 13))
    if kind == 'nan_time':
        times[5] = np.nan
    elif kind == 'nan_value':
        values[5, 0] = np.inf
    elif kind == 'backwards':
        times[5] = times[4]
    else:
        times, values = times[:1], values[:1]
    frame = pd.DataFrame(values, columns=F.VARIABLES)
    frame.insert(0, 'Time', times)
    path = tmp_path / 'bad.csv'
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='finite data'):
        F.read_recording(path, cfg)


def test_hoque_gap_segmentation_drops_bridging_window():
    times = np.arange(1000) / 10000.
    times[500:] += .2
    values = np.random.default_rng(7).normal(size=(1000, 13)).astype(np.float32)
    x, starts, _ = H.waveform_windows(times, values)
    # Window starting at 400 spans samples [400, 599], bridging the 0.2 s gap at sample 500 -> dropped!
    assert np.array_equal(starts, np.array([0, 200, 600, 800]))
    assert x.shape == (4, 13, H.WIN)
    for k, s in enumerate(starts):
        assert np.array_equal(x[k], values[s:s + H.WIN].T)


def test_hoque_rejects_bad_input_without_filtering():
    times = np.arange(1000) / 10000.
    values = np.ones((1000, 13), dtype=np.float32)
    with pytest.raises(ValueError, match='empty crop'):
        H.waveform_windows(times, values, crop_start=10.)
    bad = times.copy()
    bad[10] = np.nan
    with pytest.raises(ValueError, match='finite data'):
        H.waveform_windows(bad, values)


def test_hoque_device_default_and_cuda_fallback(monkeypatch):
    monkeypatch.setattr(H, 'DEVICE', 'cpu')
    monkeypatch.setattr(H.torch.cuda, 'is_available', lambda: False)
    assert H.resolve_device() == H.resolve_device('auto') == H.resolve_device('cpu') == 'cpu'
    assert H.resolve_device('cuda') == 'cpu'
