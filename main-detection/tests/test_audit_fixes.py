"""Comprehensive regression tests for all Arm B audit fixes in main-detection."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_DIR = REPO_ROOT / 'main-detection'
MELD_DIR = MAIN_DIR / 'MELD-CNN'
HOQUE_DIR = MAIN_DIR / 'Hoque'

for _p in (str(MELD_DIR), str(HOQUE_DIR), str(MAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import binary_delta as BD  # noqa: E402
import compare  # noqa: E402
import compare_common  # noqa: E402
import compare_starts  # noqa: E402
import features as F  # noqa: E402
import make_scenarios as MS  # noqa: E402
import model as M  # noqa: E402
import repo_cnn  # noqa: E402
import scenarios as meld_scenarios  # noqa: E402
import train as meld_train  # noqa: E402


def _small_cfg(warmup=0.025, startup=0.8, start=0.0, components=('gaussian', 'energy', 'lag')):
    return {
        'sample_rate_hz': 10000,
        'warmup_seconds': warmup,
        'startup_seconds': startup,
        'start_seconds': start,
        'onset_guard_seconds': 0.5,
        'evaluation_window_samples': 200,
        'evaluation_stride_samples': 200,
        'lags': [[0.08, 0.16], [0.08, 0.24], [0.08, 0.32]],
        'features': {
            'components': list(components),
            'descriptor_samples': 200,
            'hop_samples': 100,
            'sequence_length': 32,
            'gaussian_contexts_seconds': [0.04, 0.08, 0.12, 0.16],
            'energy_contexts_seconds': [0.04, 0.08, 0.12],
            'bandwidth_factors': [0.5, 1.0, 2.0],
            'max_reference_points': 64,
            'bandwidth_floor': 0.1,
            'absolute_floor': 0.01,
            'voltage_floor': 0.1,
            'relative_floor': 0.001,
            'mmd_floor': 1e-6,
            'std_floor': 0.1,
            'clip': 10.0,
        },
    }


def _make_synthetic_recording(name='SYN', n_samples=22000, t0=0.0, dt=1e-4, gap_at=None, seed=42):
    rng = np.random.default_rng(seed)
    steps = np.full(n_samples - 1, dt, dtype=np.float64)
    if gap_at is not None:
        for idx, jump in gap_at:
            steps[idx] = jump
    times = np.concatenate([[t0], t0 + np.cumsum(steps)])
    phase = 2.0 * np.pi * 60.0 * times
    values = np.empty((n_samples, len(F.VARIABLES)), dtype=np.float64)
    for j in range(len(F.VARIABLES)):
        values[:, j] = (
            (10.0 + j)
            + 0.5 * np.sin(phase + 0.3 * j)
            + 0.15 * rng.standard_normal(n_samples)
        )
    values[n_samples // 2:, 0] += 1.5
    values[n_samples // 2:, 3] *= 1.4
    period = 1.0 / 10000.0
    segments = np.r_[0, np.cumsum(np.diff(times) > 2.0 * period)].astype(np.int64)
    return F.Recording(name, values, times, segments)


def _make_piece_df(
    times,
    preds,
    *,
    right_indices=None,
    onset=5.0,
    decided=None,
    near_onset=None,
    probs=None,
    model='MELD-CNN',
    direction='L_to_M',
    seed=0,
    scenario='original',
    piece='F1M__original',
    recording='F1M',
):
    n = len(times)
    times = np.asarray(times, dtype=float)
    preds = np.asarray(preds, dtype=int)
    right_indices = np.arange(n, dtype=np.int64) * 200 + 199 if right_indices is None else np.asarray(right_indices, dtype=np.int64)
    decided = np.ones(n, dtype=bool) if decided is None else np.asarray(decided, dtype=bool)
    near_onset = np.zeros(n, dtype=bool) if near_onset is None else np.asarray(near_onset, dtype=bool)
    label = np.zeros(n, dtype=int) if np.isnan(onset) else (times >= onset).astype(int)
    raw_prob = preds.astype(float) if probs is None else np.asarray(probs, dtype=float)
    p_fault = np.where(decided, raw_prob, np.nan)
    return pd.DataFrame({
        'model': model,
        'direction': direction,
        'seed': seed,
        'scenario': scenario,
        'piece': piece,
        'recording': recording,
        'right_sample_index': right_indices,
        'time_since_start': times,
        'onset_since_start': np.full(n, onset, dtype=float),
        'label': label,
        'near_onset': near_onset,
        'decided': decided,
        'p_fault': p_fault,
        'pred': (decided & (p_fault >= 0.5)).astype(int),
    })


# --------------------------------------------------------------------------- MELD-CNN fixes

def test_meld_config_has_0025_warmup_and_130ch_components():
    cfg = yaml.safe_load((MELD_DIR / 'config.yaml').read_text(encoding='utf-8'))
    assert cfg['warmup_seconds'] == pytest.approx(0.025)
    assert cfg['start_seconds'] == 0.0
    assert cfg['startup_seconds'] == 3.0
    assert cfg['features']['components'] == ['gaussian', 'energy', 'lag']
    assert F.selected_components(cfg) == ('gaussian', 'energy', 'lag')
    assert F.channel_group_sizes(cfg) == (4, 3, 3)


def test_meld_assemble_removes_clock_masks_and_supports_all_7_component_subsets():
    cfg = _small_cfg(warmup=0.025, startup=0.8, start=0.0)
    ref = _make_synthetic_recording('F0_SYN', n_samples=22000, seed=1)
    rec = _make_synthetic_recording('F1_SYN', n_samples=22000, seed=2)
    bank = F.fit_bank(ref, cfg)
    base, lag, meta = F.raw_sequences(rec, bank, cfg, onset=1.4)
    scaler = F.fit_scaler(base, lag, cfg)

    full = F.assemble(base, lag, scaler, cfg)
    assert full.shape == (len(meta), 130, 32)
    assert np.isfinite(full).all()

    expected_sizes = {
        ('gaussian', 'energy', 'lag'): (130, (4, 3, 3)),
        ('gaussian', 'energy'): (91, (4, 3)),
        ('gaussian', 'lag'): (91, (4, 3)),
        ('energy', 'lag'): (78, (3, 3)),
        ('gaussian',): (52, (4,)),
        ('energy',): (39, (3,)),
        ('lag',): (39, (3,)),
    }
    for comps, (n_ch, groups) in expected_sizes.items():
        sub_cfg = deepcopy(cfg)
        sub_cfg['features']['components'] = list(comps)
        assert F.channel_group_sizes(sub_cfg) == groups
        sub = F.assemble(base, lag, scaler, sub_cfg)
        assert sub.shape == (len(meta), n_ch, 32)

    # Exact slice parity against full 130ch tensor: [0:52 gaussian | 52:91 energy | 91:130 lag]
    g_cfg = deepcopy(cfg); g_cfg['features']['components'] = ['gaussian']
    e_cfg = deepcopy(cfg); e_cfg['features']['components'] = ['energy']
    l_cfg = deepcopy(cfg); l_cfg['features']['components'] = ['lag']
    np.testing.assert_array_equal(F.assemble(base, lag, scaler, g_cfg), full[:, :52, :])
    np.testing.assert_array_equal(F.assemble(base, lag, scaler, e_cfg), full[:, 52:91, :])
    np.testing.assert_array_equal(F.assemble(base, lag, scaler, l_cfg), full[:, 91:130, :])

    # Invalid or empty components raise ValueError
    for bad in ([], ['masks'], ['gaussian', 'invalid']):
        bad_cfg = deepcopy(cfg)
        bad_cfg['features']['components'] = bad
        with pytest.raises(ValueError):
            F.selected_components(bad_cfg)


def test_meld_warmup_0025_skips_20ms_pmu_hold_and_starts_at_036s():
    cfg = _small_cfg(warmup=0.025, startup=0.8, start=0.0)
    rec = _make_synthetic_recording('F0_PMU', n_samples=22000, t0=0.0, dt=1e-4, seed=5)
    # Inject extreme PMU startup freeze over [0, 0.0201 s] (samples 0..201)
    dirty_vals = rec.values.copy()
    dirty_vals[:202, :] = 1e6
    dirty = F.Recording(rec.name, dirty_vals, rec.times.copy(), rec.segments.copy())

    ends_clean, desc_clean, _ = F.descriptors(rec, cfg)
    ends_dirty, desc_dirty, _ = F.descriptors(dirty, cfg)
    assert int(ends_clean[0]) == 500  # first descriptor starts at sample 300 (0.03 s), ends at 500
    np.testing.assert_array_equal(ends_clean, ends_dirty)
    np.testing.assert_array_equal(desc_clean, desc_dirty)

    bank = F.fit_bank(rec, cfg)
    _, _, meta = F.raw_sequences(dirty, bank, cfg)
    # 32nd descriptor ends at 500 + 31*100 = 3600 -> right_sample_index = 3599, center_time = 0.35 s
    assert int(meta['right_sample_index'].iloc[0]) == 3599
    assert float(meta['center_time'].iloc[0]) == pytest.approx(0.35, abs=1e-6)


def test_masked_moments_zero_count_guard_no_nan():
    x = np.ones((4, 5, 8), dtype=np.float32) * 3.0
    valid = np.ones((4, 5, 8), dtype=bool)
    valid[:, 2, :] = False  # zero valid samples in channel 2
    mean, std = F._masked_moments(x, valid)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert mean[2] == 0.0 and std[2] == 1.0
    assert mean[0] == pytest.approx(3.0) and std[0] == pytest.approx(0.0)


def test_elapsed_time_unification_nonzero_t0_matches_crop0():
    dt = 0.0000999969
    rec_raw = _make_synthetic_recording('T0_TEST', n_samples=16000, t0=0.00008, dt=dt, seed=7)
    cfg = _small_cfg(warmup=0.025, startup=0.8, start=0.51)
    cropped = F.crop(rec_raw, 0.0)

    ends_r, desc_r, seg_r = F.descriptors(rec_raw, cfg)
    ends_c, desc_c, seg_c = F.descriptors(cropped, cfg)
    np.testing.assert_array_equal(ends_r, ends_c)
    np.testing.assert_array_equal(desc_r, desc_c)
    np.testing.assert_array_equal(seg_r, seg_c)

    m_rec = F.window_metadata(rec_raw, cfg)
    m_crop = F.window_metadata(cropped, cfg)
    np.testing.assert_array_equal(m_rec['right_sample_index'].to_numpy(), m_crop['right_sample_index'].to_numpy())

    # Onset comparison stays in rec.times coordinates
    first_center_idx = int(m_rec['right_sample_index'].iloc[0]) - cfg['evaluation_window_samples'] // 2 + 1
    onset_between = float(rec_raw.times[first_center_idx] - 3e-5)
    m_onset = F.window_metadata(rec_raw, cfg, onset=onset_between)
    assert int(m_onset['label'].iloc[0]) == 1

    bank_r = F.fit_bank(rec_raw, cfg)
    bank_c = F.fit_bank(cropped, cfg)
    np.testing.assert_allclose(bank_r['maxima'], bank_c['maxima'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(bank_r['lag_maxima'], bank_c['lag_maxima'], rtol=0, atol=1e-12)


def test_kernel_scores_rejects_non_psd_and_non_finite():
    non_psd = np.array([
        [0.0, 0.0, 2.0, 2.0],
        [0.0, 0.0, 2.0, 2.0],
        [2.0, 2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0, 0.0],
    ], dtype=np.float64)
    bounds = (np.array([0]), np.array([2]), np.array([2]), np.array([4]), np.array([True]))
    with pytest.raises(ValueError):
        F._kernel_scores(non_psd, bounds)

    tiny_neg = np.array([
        [1.0, 1.0, 1.0 + 1e-12, 1.0 + 1e-12],
        [1.0, 1.0, 1.0 + 1e-12, 1.0 + 1e-12],
        [1.0 + 1e-12, 1.0 + 1e-12, 1.0, 1.0],
        [1.0 + 1e-12, 1.0 + 1e-12, 1.0, 1.0],
    ], dtype=np.float64)
    assert float(F._kernel_scores(tiny_neg, bounds)[0]) == 0.0

    bad = np.ones((4, 4), dtype=np.float64)
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        F._kernel_scores(bad, bounds)


def test_feature_dropout_adjacent_default_symmetric_option_and_all_7_ablation_subsets():
    torch.manual_seed(0)
    x = torch.ones((64, 130, 32), dtype=torch.float32)
    p = 0.5

    # Default Arm B layout (drop_lag=False): drops G(4) + E(3) together per sensor, preserves L(39) intact
    cfg_full = _small_cfg(components=('gaussian', 'energy', 'lag'))
    drop_sizes, tail = F.dropout_layout(cfg_full, drop_lag=False)
    assert (drop_sizes, tail) == ((4, 3), 39)
    out_adj = M.feature_dropout(x, p, group_sizes=drop_sizes, trailing_channels=tail)
    for b in range(len(x)):
        for j in range(13):
            g_vals = out_adj[b, j * 4:(j + 1) * 4, :]
            e_vals = out_adj[b, 52 + j * 3:52 + (j + 1) * 3, :]
            unique = torch.unique(torch.cat([g_vals, e_vals], dim=0))
            assert len(unique) == 1, f'Asymmetric G/E dropout on sample {b}, sensor {j}: {unique}'
            assert float(unique[0]) in (0.0, pytest.approx(1.0 / (1.0 - p)))
    assert (out_adj[:, :91, :] == 0.0).any()
    assert torch.equal(out_adj[:, 91:, :], x[:, 91:, :])

    # Optional drop_lag=True layout: drops G(4) + E(3) + L(3) symmetrically across all 130ch
    drop_sym, tail_sym = F.dropout_layout(cfg_full, drop_lag=True)
    assert (drop_sym, tail_sym) == ((4, 3, 3), 0)
    out_sym = M.feature_dropout(x, p, group_sizes=drop_sym, trailing_channels=tail_sym)
    for b in range(len(x)):
        for j in range(13):
            all_vals = torch.cat([
                out_sym[b, j * 4:(j + 1) * 4, :],
                out_sym[b, 52 + j * 3:52 + (j + 1) * 3, :],
                out_sym[b, 91 + j * 3:91 + (j + 1) * 3, :],
            ], dim=0)
            unique = torch.unique(all_vals)
            assert len(unique) == 1
            assert float(unique[0]) in (0.0, pytest.approx(1.0 / (1.0 - p)))
    assert (out_sym[:, 91:, :] == 0.0).any() and (out_sym[:, 91:, :] > 0.0).any()

    # Works cleanly for every one of the 7 non-empty component subsets (both drop_lag=False and True)
    subsets = [
        ('gaussian', 'energy', 'lag'),
        ('gaussian', 'energy'),
        ('gaussian', 'lag'),
        ('energy', 'lag'),
        ('gaussian',),
        ('energy',),
        ('lag',),
    ]
    for comps in subsets:
        sub_cfg = _small_cfg(components=comps)
        ch = 13 * sum(F.channel_group_sizes(sub_cfg))
        sub = torch.ones((16, ch, 8), dtype=torch.float32)
        for dl in (False, True):
            ds, tl = F.dropout_layout(sub_cfg, drop_lag=dl)
            y = M.feature_dropout(sub, 0.25, group_sizes=ds, trailing_channels=tl)
            assert y.shape == sub.shape
            if comps == ('lag',) and not dl:
                assert torch.equal(y, sub)
            assert torch.equal(M.feature_dropout(sub, 0.0, group_sizes=ds, trailing_channels=tl), sub)

    with pytest.raises(ValueError):
        M.feature_dropout(torch.ones((4, 130, 8)), 0.1, group_sizes=(4, 3))
    with pytest.raises(ValueError):
        M.feature_dropout(torch.ones((4, 130, 8)), 1.0, group_sizes=(4, 3, 3))
    with pytest.raises(ValueError):
        M.feature_dropout(torch.ones((4, 130, 8)), 0.1, group_sizes=(4, 3), trailing_channels=-1)


def test_meld_cnn_130ch_exact_parameter_count():
    net = M.BinaryCNN1D(130, hidden_features=64, dropout=0.1)
    total = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert total == 226818


def test_weighted_epoch_loss_logging_is_exact(tmp_path):
    """Verify MELD-CNN train_seed logs exact weighted loss sum(w_i * l_i) / sum(w_i)."""
    cfg = deepcopy(meld_train.load_config())
    cfg['output_dir'] = str(tmp_path)
    cfg['model']['dropout'] = 0.0
    cfg['train'].update(epochs=1, batch_size=3, lr=0.0, feature_dropout=0.0, device='cpu')
    rng = np.random.default_rng(11)
    # Strongly imbalanced 10 normal + 2 fault across 4 batches (3, 3, 3, 3)
    xs = rng.normal(size=(12, 130, 32)).astype(np.float32)
    y = np.array([0] * 10 + [1] * 2, dtype=np.int64)
    ms = pd.DataFrame({'label': y})
    data = (xs, ms, xs.copy(), ms.copy(), {}, {})
    meld_train.train_seed(cfg, data, 'L_to_M', seed=0, device=torch.device('cpu'))

    hist = pd.read_csv(tmp_path / 'L_to_M' / 'seed_0' / 'history.csv')
    logged_loss = float(hist.loc[0, 'loss'])

    # With lr=0 and dropout=0, model outputs are identical across batches and full dataset,
    # so exact weighted batch aggregation MUST equal full-dataset weighted CrossEntropyLoss!
    ckpt = torch.load(tmp_path / 'L_to_M' / 'seed_0' / 'checkpoint.pt', map_location='cpu', weights_only=True)
    net = M.BinaryCNN1D(130, cfg['model']['hidden_features'], cfg['model']['dropout'])
    net.load_state_dict(ckpt['model_state'])
    net.eval()
    counts = np.bincount(y, minlength=2)
    weights = torch.tensor(len(y) / (2 * counts), dtype=torch.float32)
    with torch.no_grad():
        exact_loss = float(torch.nn.CrossEntropyLoss(weight=weights)(net(torch.as_tensor(xs)), torch.as_tensor(y)))
    assert logged_loss == pytest.approx(exact_loss, rel=1e-6, abs=1e-6)
    assert ckpt['components'] == ['gaussian', 'energy', 'lag']
    assert ckpt['group_sizes'] == [4, 3, 3]


def test_meld_scenarios_restores_ablation_components_and_aligns_time_since_start(tmp_path, monkeypatch):
    """scenarios.py uses checkpoint components/warmup and aligns time_since_start to crop start 0.0."""
    cfg = _small_cfg(warmup=0.025, startup=0.8, start=0.0, components=('gaussian', 'lag'))
    cfg['model'] = {'hidden_features': 16, 'dropout': 0.0}
    cfg['train'] = {'device': 'cpu', 'epochs': 1, 'batch_size': 8, 'lr': 1e-3,
                    'weight_decay': 0.0, 'feature_dropout': 0.1, 'gradient_clip': 1.0}
    cfg['output_dir'] = str(tmp_path / 'out')
    data_dir = tmp_path / 'data'; data_dir.mkdir()
    rec = _make_synthetic_recording('F1M', n_samples=6000, t0=0.0, dt=1e-4, seed=21)
    df = pd.DataFrame(rec.values, columns=F.VARIABLES)
    df.insert(0, 'Time', rec.times)
    df.to_csv(data_dir / 'F1M.csv', index=False)
    ref = _make_synthetic_recording('F0L', n_samples=22000, t0=0.0, dt=1e-4, seed=22)
    bank = F.fit_bank(ref, cfg)
    base, lag, meta = F.raw_sequences(rec, bank, cfg, onset=0.5)
    scaler = F.fit_scaler(base, lag, cfg)
    x = F.assemble(base, lag, scaler, cfg)
    assert x.shape[1] == 91  # 52 gaussian + 39 lag

    # Save a checkpoint trained on ('gaussian', 'lag') = 91 channels
    ckpt_dir = tmp_path / 'out' / 'L_to_M' / 'seed_0'
    ckpt_dir.mkdir(parents=True)
    net = M.BinaryCNN1D(91, 16, 0.0)
    torch.save(dict(config=cfg, bank=bank, scaler=scaler, in_channels=91,
                    components=['gaussian', 'lag'], group_sizes=[4, 3],
                    direction='L_to_M', seed=0,
                    model_state={k: v.cpu() for k, v in net.state_dict().items()}), ckpt_dir / 'checkpoint.pt')

    scen_csv = tmp_path / 'scenarios.csv'
    pd.DataFrame([dict(piece=0, scenario='original', recording='F1M', mode='M',
                       crop_start=0.0, crop_end=np.nan, onset_in_crop=0.5)]).to_csv(scen_csv, index=False)

    monkeypatch.setattr(sys, 'argv', [
        'scenarios.py', '--directions', 'L', '--output-dir', str(tmp_path / 'out'),
        '--data-dir', str(data_dir), '--scenario-file', str(scen_csv), '--device', 'cpu',
    ])
    meld_scenarios.main()

    out_df = pd.read_csv(tmp_path / 'out' / 'scenarios' / 'L_to_M' / 'seed_0.csv.gz')
    # First window center_time is 0.01 s -> time_since_start MUST be 0.01 s (NOT 0.01 - 0.025 = -0.015 s!)
    assert float(out_df['time_since_start'].iloc[0]) == pytest.approx(0.01, abs=1e-6)
    assert float(out_df['onset_since_start'].iloc[0]) == pytest.approx(0.5, abs=1e-6)
    # First decided window under warmup=0.025 is right_sample_index == 3599 (0.35 s center)
    first_dec = out_df.loc[out_df['decided']].iloc[0]
    assert int(first_dec['right_sample_index']) == 3599
    assert float(first_dec['time_since_start']) == pytest.approx(0.35, abs=1e-6)


# --------------------------------------------------------------------------- Hoque fixes

def test_hoque_predict_proba_forces_eval_mode_and_preserves_bn_stats():
    torch.manual_seed(0)
    net = repo_cnn.CNN(13, 2)
    net.train()  # intentionally leave in train mode
    mu = np.zeros((1, 13, 1), dtype=np.float32)
    sd = np.ones((1, 13, 1), dtype=np.float32)
    x = np.random.default_rng(3).normal(size=(8, 13, 200)).astype(np.float32)
    before_mean = net.net[1].running_mean.clone()
    p1 = repo_cnn.predict_proba(net, mu, sd, x, device='cpu')
    assert not net.training
    assert torch.equal(net.net[1].running_mean, before_mean)
    # Single-sample inference matches batch inference (proving eval BN, not batch BN)
    p_single = repo_cnn.predict_proba(net, mu, sd, x[:1], device='cpu')
    np.testing.assert_allclose(p1[:1], p_single, rtol=1e-6, atol=1e-6)


def test_hoque_gap_parity_single_class_metrics_and_empty_delta_base():
    rec = _make_synthetic_recording(
        'GAP_SYN', n_samples=35000, t0=0.00004, dt=1e-4,
        gap_at=[(10050, 0.05), (19999, 0.05)], seed=19,
    )
    cfg = _small_cfg(warmup=0.0, startup=0.8, start=0.0)
    vals = rec.values.astype(np.float32)
    for crop_start, crop_end, onset in ((0.0, None, 2.2), (0.3, 2.5, 1.9)):
        _, meta_bd = BD.windows(rec.times, vals, crop_start=crop_start, crop_end=crop_end,
                                onset=onset, input_kind='raw', raw_from_start=True)
        meta_meld = F.window_metadata(F.crop(rec, crop_start, crop_end), cfg, onset=onset)
        pd.testing.assert_frame_equal(
            meta_bd[['right_sample_index', 'label', 'near_onset']].reset_index(drop=True),
            meta_meld[['right_sample_index', 'label', 'near_onset']].reset_index(drop=True),
            check_dtype=False,
        )
        np.testing.assert_array_equal(meta_bd['center_time'].to_numpy(), meta_meld['center_time'].to_numpy())

    # Single-class metrics guard
    y_single = np.zeros(10, dtype=int)
    res = BD.metrics(y_single, np.zeros(10, dtype=int), np.full(10, 0.1))
    assert np.isnan(res['auroc']) and np.isnan(res['auprc'])
    assert res['precision_normal'] == 1.0

    # Empty Delta reference (gap spanning >3s at start) sets decided=False safely
    rec_eb = _make_synthetic_recording('H_EB', n_samples=15000, t0=0.0, dt=1e-4, gap_at=[(50, 3.5)], seed=12)
    x_eb, meta_eb = BD.windows(rec_eb.times, rec_eb.values.astype(np.float32), input_kind='delta')
    assert len(meta_eb) > 0 and np.isfinite(x_eb).all() and not meta_eb['decided'].any()


# --------------------------------------------------------------------------- make_scenarios fixes

def test_make_scenarios_guards_negative_start_short_piece_and_empty_table(tmp_path):
    data_dir = tmp_path / 'data'; data_dir.mkdir()
    onset_dir = tmp_path / 'onsets'; onset_dir.mkdir()
    out_csv = tmp_path / 'scenarios.csv'

    specs = {'F0L': (9.0, None), 'F0M': (8.9, None), 'F1L': (4.2, 1.6), 'F2L': (4.2, 1.4)}
    for name, (end_t, onset_t) in specs.items():
        times = np.linspace(0.0, end_t, int(round(end_t * 100)) + 1)
        pd.DataFrame({'Time': times}).to_csv(data_dir / f'{name}.csv', index=False)
        pd.DataFrame({'Time': [] if onset_t is None else [onset_t]}).to_csv(onset_dir / f'{name}.csv', index=False)

    orig = MS.RECORDINGS
    try:
        MS.RECORDINGS = list(specs.keys())
        MS.main(out_csv, data_dir=data_dir, onset_dir=onset_dir)
    finally:
        MS.RECORDINGS = orig

    df = pd.read_csv(out_csv)
    assert (df['crop_start'] >= 0.0).all()
    got = {(r.recording, r.scenario, round(r.crop_start, 6)) for r in df.itertuples(index=False)}
    assert ('F1L', 'onset_after_1.5', 0.1) in got
    assert ('F1L', 'onset_after_2', -0.4) not in got
    assert ('F2L', 'healthy_start', 0.0) not in got

    # Empty table guard when all recordings are < 1.0 s
    short_data = tmp_path / 'short_data'; short_data.mkdir()
    short_out = tmp_path / 'empty_scenarios.csv'
    pd.DataFrame({'Time': np.linspace(0.0, 0.5, 51)}).to_csv(short_data / 'F0L.csv', index=False)
    try:
        MS.RECORDINGS = ['F0L']
        MS.main(short_out, data_dir=short_data, onset_dir=onset_dir)
    finally:
        MS.RECORDINGS = orig
    empty_df = pd.read_csv(short_out)
    assert empty_df.empty and list(empty_df.columns) == ['piece', 'scenario', 'recording', 'mode', 'crop_start', 'crop_end', 'onset_in_crop']


# --------------------------------------------------------------------------- compare & compare_common fixes

def test_compare_and_compare_common_3rd_window_straddling_and_gap_safety():
    times = [4.95, 4.97, 4.99, 5.01, 5.03, 5.05, 5.07]
    preds = [0, 0, 0, 1, 1, 1, 1]
    df = _make_piece_df(times, preds, onset=5.0)
    ev = compare.events(df).iloc[0]
    cev = compare_common.common_events(df).iloc[0]
    assert bool(ev['detected']) and bool(ev['clean_detected']) and not bool(ev['false_alarm'])
    assert bool(cev['detected']) and bool(cev['clean_detected']) and not bool(cev['false_alarm'])
    assert float(ev['confirmation_delay_s']) == pytest.approx(0.05)
    assert float(cev['confirmation_delay_s']) == pytest.approx(0.05)
    assert float(ev['first_flag_delay_s']) == pytest.approx(0.01)

    # Straddling pre-onset FA rejected as detection
    df_strad = _make_piece_df([4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05, 5.07], [1] * 8, onset=5.0)
    for row in (compare.events(df_strad).iloc[0], compare_common.common_events(df_strad).iloc[0]):
        assert bool(row['false_alarm']) and bool(row['straddled_false_alarm'])
        assert not bool(row['detected']) and not bool(row['clean_detected'])
        assert np.isnan(row['confirmation_delay_s'])

    # Cleared pre-onset FA: detected=True, clean_detected=False
    df_clr = _make_piece_df([4.91, 4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05], [1, 1, 1, 0, 0, 1, 1, 1], onset=5.0)
    for row in (compare.events(df_clr).iloc[0], compare_common.common_events(df_clr).iloc[0]):
        assert bool(row['false_alarm']) and not bool(row['straddled_false_alarm'])
        assert bool(row['detected']) and not bool(row['clean_detected'])

    # Gap safety blocks confirmation across [199, 399, 10599]
    df_gap = _make_piece_df([5.01, 5.03, 6.05], [1, 1, 1], right_indices=[199, 399, 10599], onset=5.0)
    assert not bool(compare.events(df_gap).iloc[0]['detected'])
    assert pd.isna(compare_common.common_events(df_gap).iloc[0]['detected'])

    # Long unbroken latched pre-onset FA spanning many post-onset windows stays strictly rejected
    df_long_latch = _make_piece_df(
        [4.91, 4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05, 5.07, 5.09, 5.11],
        [1] * 11,
        onset=5.0,
    )
    for row in (compare.events(df_long_latch).iloc[0], compare_common.common_events(df_long_latch).iloc[0]):
        assert bool(row['false_alarm']) and bool(row['straddled_false_alarm'])
        assert not bool(row['detected']) and not bool(row['clean_detected'])
        assert np.isnan(row['confirmation_delay_s'])

    # Pre-onset FA crosses onset, resets to pred=0, then triggers a new K=3 post-onset alarm -> accepted (not clean)
    df_reset = _make_piece_df(
        [4.93, 4.95, 4.97, 4.99, 5.01, 5.03, 5.05, 5.07, 5.09, 5.11, 5.13],
        [1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1],
        onset=5.0,
    )
    for row in (compare.events(df_reset).iloc[0], compare_common.common_events(df_reset).iloc[0]):
        assert bool(row['false_alarm']) and bool(row['straddled_false_alarm'])
        assert bool(row['detected']) and not bool(row['clean_detected'])
        assert float(row['confirmation_delay_s']) == pytest.approx(0.13)
        assert float(row['first_flag_delay_s']) == pytest.approx(0.09)

    # Unconfirmed 2-window pre-onset run continuing across onset is NOT a K=3 pre-onset FA
    df_two_pre = _make_piece_df([4.95, 4.97, 4.99, 5.01, 5.03, 5.05], [0, 1, 1, 1, 1, 1], onset=5.0)
    for row in (compare.events(df_two_pre).iloc[0], compare_common.common_events(df_two_pre).iloc[0]):
        assert not bool(row['false_alarm']) and not bool(row['straddled_false_alarm'])
        assert bool(row['detected']) and bool(row['clean_detected'])
        assert float(row['confirmation_delay_s']) == pytest.approx(0.05)

    # Pre-existing fault (negative onset_in_crop = -1.0) measures delay from crop start (0.0) or common start (3.0)
    df_pre = _make_piece_df([3.01, 3.03, 3.05, 3.07], [0, 1, 1, 1], onset=-1.0, scenario='pre_existing')
    ev_pre = compare.events(df_pre).iloc[0]
    cev_pre = compare_common.common_events(df_pre).iloc[0]
    assert bool(ev_pre['detected']) and bool(ev_pre['clean_detected']) and not bool(ev_pre['false_alarm'])
    assert not bool(ev_pre['has_before']) and float(ev_pre['confirmation_delay_s']) == pytest.approx(3.07)
    assert bool(cev_pre['detected']) and bool(cev_pre['clean_detected']) and pd.isna(cev_pre['false_alarm'])
    assert float(cev_pre['confirmation_delay_s']) == pytest.approx(0.07)


def test_make_scenarios_supplementary_suite_and_invalid_suite(tmp_path):
    data_dir = tmp_path / 'data'; data_dir.mkdir()
    onset_dir = tmp_path / 'onsets'; onset_dir.mkdir()
    out_csv = tmp_path / 'supp_scenarios.csv'

    # F1L has long post-onset tail -> keeps pre_existing; F3L ends 1.5 s after onset -> pre_existing < 1 s dropped
    specs = {'F0L': (10.0, None), 'F1L': (10.0, 5.0), 'F3L': (6.5, 5.0)}
    for name, (end_t, onset_t) in specs.items():
        times = np.linspace(0.0, end_t, int(round(end_t * 100)) + 1)
        pd.DataFrame({'Time': times}).to_csv(data_dir / f'{name}.csv', index=False)
        pd.DataFrame({'Time': [] if onset_t is None else [onset_t]}).to_csv(onset_dir / f'{name}.csv', index=False)

    orig = MS.RECORDINGS
    try:
        MS.RECORDINGS = list(specs.keys())
        MS.main(out_csv, data_dir=data_dir, onset_dir=onset_dir, suite='supplementary')
        with pytest.raises(ValueError, match='Unknown scenario suite'):
            MS.main(out_csv, data_dir=data_dir, onset_dir=onset_dir, suite='unknown')
    finally:
        MS.RECORDINGS = orig

    df = pd.read_csv(out_csv)
    got = {(r.recording, r.scenario) for r in df.itertuples(index=False)}
    assert ('F1L', 'onset_after_3') in got
    assert ('F1L', 'pre_existing') in got
    assert ('F3L', 'pre_existing') not in got
    assert ('F1L', 'healthy_start') not in got
    assert ('F0L', 'healthy_start') in got
    pre_row = df[(df.recording == 'F1L') & (df.scenario == 'pre_existing')].iloc[0]
    assert float(pre_row['onset_in_crop']) == pytest.approx(-1.0, abs=1e-6)


def test_simple_diff_and_zero_pattern_controls_match_meld_shape_masks_and_invariants():
    cfg_meld = _small_cfg(warmup=0.025, startup=0.8, start=0.0)
    cfg_diff = deepcopy(cfg_meld)
    cfg_diff['features']['score_kind'] = 'simple_diff'
    cfg_zero = deepcopy(cfg_meld)
    cfg_zero['features']['score_kind'] = 'zero_pattern'

    ref = _make_synthetic_recording('F0_SD', n_samples=22000, seed=31)
    rec = _make_synthetic_recording('F1_SD', n_samples=22000, seed=32)

    # Exact formula check for _simple_diff_scores on a 2D array
    arr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0], [7.0, 9.0]], dtype=np.float64)
    s1, s2 = F._simple_diff_integral(arr)
    bounds = (np.array([0]), np.array([2]), np.array([2]), np.array([4]), np.array([True]))
    expected = float(np.sum((arr[2:].mean(0) - arr[:2].mean(0)) ** 2) + np.sum((arr[2:].std(0) - arr[:2].std(0)) ** 2))
    assert float(F._simple_diff_scores(s1, s2, bounds)[0]) == pytest.approx(expected, rel=1e-12, abs=1e-12)

    # Exact shift-invariance under constant DC offset + exact shape & validity mask parity with MELD
    bank_m = F.fit_bank(ref, cfg_meld)
    bank_d = F.fit_bank(ref, cfg_diff)
    bm, lm, mm = F.raw_sequences(rec, bank_m, cfg_meld, onset=1.4)
    bd, ld, md = F.raw_sequences(rec, bank_d, cfg_diff, onset=1.4)
    pd.testing.assert_frame_equal(mm, md, check_exact=True)
    np.testing.assert_array_equal(bm[:, 91:, :], bd[:, 91:, :])
    np.testing.assert_array_equal(lm[:, 39:, :], ld[:, 39:, :])

    shifted = F.Recording(rec.name, rec.values + 25.0, rec.times.copy(), rec.segments.copy())
    # Level channels shift mean identically, leaving mean/std differences invariant once scaled by F0;
    # verify _simple_diff_scores invariance directly on arbitrary additive shift
    s1_sh, s2_sh = F._simple_diff_integral(arr + np.array([100.0, -50.0]))
    assert float(F._simple_diff_scores(s1_sh, s2_sh, bounds)[0]) == pytest.approx(expected, rel=1e-10, abs=1e-10)

    scaler_d = F.fit_scaler(bd, ld, cfg_diff)
    xd = F.assemble(bd, ld, scaler_d, cfg_diff)
    assert xd.shape == (len(md), 130, 32)
    assert np.isfinite(xd).all()
    assert sum(p.numel() for p in M.BinaryCNN1D(xd.shape[1], 64, 0.1).parameters() if p.requires_grad) == 226818

    # ZeroPattern preserves exact missing-history 0.0 pattern while replacing valid slots with clipped N(0,1)
    scaler_m = F.fit_scaler(bm, lm, cfg_meld)
    xz1 = F.assemble(bm, lm, scaler_m, cfg_zero, rng=np.random.default_rng(123))
    xz2 = F.assemble(bm, lm, scaler_m, cfg_zero, rng=np.random.default_rng(456))
    assert xz1.shape == (len(mm), 130, 32)
    assert np.isfinite(xz1).all()
    valid_full = np.concatenate([F._base_valid(bm), F._lag_valid(lm)], axis=1)
    assert np.all(xz1[~valid_full] == 0.0)
    assert np.all(xz2[~valid_full] == 0.0)
    assert not np.array_equal(xz1[valid_full], xz2[valid_full])
    assert abs(float(xz1[valid_full].mean())) < 0.05
    assert 0.9 < float(xz1[valid_full].std()) < 1.1


def test_compare_decided_only_fpr_clean_metrics_and_no_mcc_or_recall_at_fpr(tmp_path):
    times = np.concatenate([np.arange(10) * 0.02 + 0.01, np.arange(10) * 0.02 + 6.01])
    decided = np.array([False] * 5 + [True] * 5 + [False] * 2 + [True] * 8, dtype=bool)
    preds = np.array([0] * 5 + [1, 0, 0, 0, 0] + [0] * 2 + [1] * 6 + [0] * 2, dtype=int)
    probs = np.array([0.0] * 5 + [0.8, 0.1, 0.2, 0.1, 0.3] + [0.0] * 2 + [0.9] * 6 + [0.2, 0.3])
    df0 = _make_piece_df(times, preds, probs=probs, onset=5.0, decided=decided, seed=0)
    df1 = _make_piece_df([0.01, 0.03, 0.05, 0.07], [0, 0, 0, 0], onset=np.nan, decided=[False] * 4,
                         piece='F0M__original', recording='F0M', seed=1)
    both = pd.concat([df0, df1], ignore_index=True)

    wm = compare.window_metrics(both)
    expected_cols = {'f1', 'macro_f1', 'precision', 'precision_normal', 'recall',
                     'false_alarm', 'decision_coverage', 'auroc', 'auprc'}
    assert expected_cols <= set(wm.columns)
    assert not any('mcc' in c.lower() or 'recall_at_fpr' in c.lower() for c in wm.columns)

    r0 = wm.loc[wm.seed.eq(0)].iloc[0]
    # Decided healthy windows = 5 (1 FP) -> false_alarm = 1/5 = 0.2 (NOT diluted 1/10 = 0.1!)
    assert float(r0['false_alarm']) == pytest.approx(0.2)
    assert float(r0['recall']) == pytest.approx(6.0 / 8.0)
    assert float(r0['decision_coverage']) == pytest.approx(13.0 / 20.0)
    assert np.isfinite(r0['auroc']) and np.isfinite(r0['auprc'])

    r1 = wm.loc[wm.seed.eq(1)].iloc[0]
    assert np.isnan(r1['false_alarm']) and float(r1['decision_coverage']) == 0.0

    # Healthy metrics CSV also uses decided healthy denominator
    compare.write_healthy_window_metrics(both, tmp_path)
    by_seed = pd.read_csv(tmp_path / 'healthy_fp_by_recording_and_seed.csv')
    f1_row = by_seed.loc[(by_seed.scope == 'all_pre_onset') & (by_seed.recording == 'F1M')].iloc[0]
    assert float(f1_row['false_alarm']) == pytest.approx(0.2)
    assert float(f1_row['decision_coverage']) == pytest.approx(0.5)
    f0_row = by_seed.loc[(by_seed.scope == 'all_pre_onset') & (by_seed.recording == 'F0M')].iloc[0]
    assert np.isnan(f0_row['false_alarm']) and float(f0_row['decision_coverage']) == 0.0


def test_compare_end_to_end_early_has_before_filter_and_seed_std(tmp_path):
    times = np.round(np.arange(300) * 0.02 + 0.01, 6)  # 0.01 .. 5.99 s
    right = np.arange(300, dtype=np.int64) * 200 + 199
    scenarios_spec = [
        ('original', 0, 'F0', np.nan),
        ('original', 1, 'F1', 4.5),
        ('healthy_start', 2, 'F0', np.nan),
        ('healthy_start', 3, 'F1', np.nan),
        ('onset_after_1', 4, 'F1', 1.0),
    ]
    for model_name, folder in (('MELD-CNN', 'MELD-CNN'), ('Hoque (Delta)', 'Hoque-Delta'), ('Hoque (Raw)', 'Hoque-Raw')):
        for direction, target in (('L_to_M', 'M'), ('M_to_L', 'L')):
            dir_path = tmp_path / folder / 'scenarios' / direction
            dir_path.mkdir(parents=True, exist_ok=True)
            for seed in (0, 1):
                parts = []
                for scen, piece, rec_prefix, onset in scenarios_spec:
                    rec = f'{rec_prefix}{target}'
                    if model_name == 'Hoque (Delta)':
                        decided = times >= 3.0
                    elif model_name == 'MELD-CNN':
                        decided = times >= 0.35
                    else:
                        decided = np.ones(len(times), dtype=bool)
                    if np.isnan(onset):
                        label = np.zeros(len(times), dtype=int)
                        near = np.zeros(len(times), dtype=bool)
                        p_fault = np.where(decided, 0.05 + 0.02 * seed, np.nan)
                    else:
                        label = (times >= onset).astype(int)
                        near = np.abs(times - onset) < 0.5
                        p_fault = np.where(decided, np.where(times >= onset, 0.9 - 0.05 * seed, 0.1), np.nan)
                    parts.append(pd.DataFrame({
                        'piece': piece, 'scenario': scen, 'recording': rec,
                        'right_sample_index': right, 'time_since_start': times,
                        'onset_since_start': onset, 'label': label, 'near_onset': near,
                        'decided': decided, 'p_fault': p_fault,
                    }))
                pd.concat(parts, ignore_index=True).to_csv(dir_path / f'seed_{seed}.csv.gz', index=False)

    compare.main(tmp_path)
    compare_common.main(tmp_path)
    compare_starts.write_comparison(tmp_path)

    out = tmp_path / 'comparison'
    early = pd.read_csv(out / 'early_summary.csv')
    # Hoque (Delta) has zero decided pre-onset windows on onset_after_1 -> has_before=False -> false_alarm_fraction is NaN!
    delta_early = early.loc[early.model == 'Hoque (Delta)']
    assert delta_early['false_alarm_fraction'].isna().all()
    meld_early = early.loc[early.model == 'MELD-CNN']
    assert (meld_early['false_alarm_fraction'] == 0.0).all()

    win_sum = pd.read_csv(out / 'window_summary.csv')
    for col in ('f1_mean', 'f1_std', 'macro_f1_mean', 'macro_f1_std', 'precision_normal_mean',
                'false_alarm_mean', 'decision_coverage_mean', 'auroc_mean', 'auprc_mean'):
        assert col in win_sum.columns
    assert not any('mcc' in c.lower() or 'recall_at_fpr' in c.lower() for c in win_sum.columns)


# --------------------------------------------------------------------------- CLI flag checks

def test_cli_flags_for_ablations_and_device():
    checks = [
        (MELD_DIR / 'train.py', ['--device', '--components', '--score-kind', '--feature-dropout', '--warmup-seconds', '--onset-dir', '--output-dir']),
        (MELD_DIR / 'scenarios.py', ['--device', '--output-dir', '--scenario-file']),
        (MELD_DIR / 'ablation.py', ['--variants', '--include-controls', '--device']),
        (MAIN_DIR / 'make_scenarios.py', ['--suite', '--output-dir', '--onset-dir']),
        (HOQUE_DIR / 'binary_delta.py', ['--device', '--onset-dir', '--output-dir']),
        (MAIN_DIR / 'retrain.py', ['--device', '--max-workers']),
    ]
    for script, flags in checks:
        proc = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, f'{script.name} --help failed: {proc.stderr}'
        for flag in flags:
            assert flag in proc.stdout, f'{script.name} missing CLI flag {flag}'
