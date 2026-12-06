"""Unit and end-to-end smoke tests for MELD-CNN ablation.py, Stage 1 CPD baselines, and Stage 3 baselines."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
MAIN_DET = ROOT / 'main-detection'
MELD_DIR = MAIN_DET / 'MELD-CNN'
for _p in (str(ROOT), str(MAIN_DET), str(MELD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ABL = _load('meld_ablation_mod', MELD_DIR / 'ablation.py')
S3 = _load('stage3_baselines_mod', MAIN_DET / 'baselines.py')
from mmd_onset import baselines as S1  # noqa: E402
import features as F  # noqa: E402
import train as T  # noqa: E402


# ---------------------------------------------------------------------------
# 1. MELD-CNN Ablation Runner Tests
# ---------------------------------------------------------------------------
def test_ablation_variants_cover_all_9_canonical_arm_b_configs():
    names = [v.name for v in ABL.ABLATION_VARIANTS]
    assert names == ['G+E+L', 'G+E+L_sym_fd', 'G+E+L_no_fd', 'G+E', 'G+L', 'E+L', 'G', 'E', 'L']
    base_cfg = T.load_config()
    expected_channels = {
        'G+E+L': 130,
        'G+E+L_sym_fd': 130,
        'G+E+L_no_fd': 130,
        'G+E': 91,
        'G+L': 91,
        'E+L': 78,
        'G': 52,
        'E': 39,
        'L': 39,
    }
    for v in ABL.ABLATION_VARIANTS:
        vcfg = ABL.variant_config(base_cfg, v, Path('tmp_out') / v.name)
        assert F.selected_components(vcfg) == v.components
        assert F.selected_score_kind(vcfg) == 'meld'
        n_ch = len(F.VARIABLES) * sum(F.channel_group_sizes(vcfg))
        assert n_ch == expected_channels[v.name]
        drop_sizes, trailing = F.dropout_layout(vcfg, drop_lag=v.drop_lag)
        assert len(F.VARIABLES) * sum(drop_sizes) + trailing == expected_channels[v.name]
        if v.name == 'G+E+L':
            assert drop_sizes == (4, 3) and trailing == 39
        elif v.name == 'G+E+L_sym_fd':
            assert drop_sizes == (4, 3, 3) and trailing == 0

    ctrl_names = [v.name for v in ABL.CONTROL_VARIANTS]
    assert ctrl_names == ['SimpleDiff', 'ZeroPattern']
    for v in ABL.CONTROL_VARIANTS:
        vcfg = ABL.variant_config(base_cfg, v, Path('tmp_out') / v.name)
        assert F.selected_components(vcfg) == ('gaussian', 'energy', 'lag')
        assert len(F.VARIABLES) * sum(F.channel_group_sizes(vcfg)) == 130
        assert F.selected_score_kind(vcfg) == v.score_kind


def test_ablation_event_summary_handles_original_and_early_scenarios():
    ev = pd.DataFrame([
        dict(model='G+E+L', direction='L_to_M', seed=0, piece=1, scenario='original', recording='F1M',
             false_alarm=False, has_before=True, detected=True, straddled_false_alarm=False,
             clean_detected=True, confirmation_delay_s=0.40, first_flag_delay_s=0.36),
        dict(model='G+E+L', direction='L_to_M', seed=0, piece=2, scenario=ABL.CMP.EARLY[0], recording='F1M',
             false_alarm=False, has_before=True, detected=True, straddled_false_alarm=False,
             clean_detected=True, confirmation_delay_s=0.25, first_flag_delay_s=0.21),
        dict(model='G+E+L', direction='L_to_M', seed=0, piece=3, scenario=ABL.CMP.EARLY[-1], recording='F2M',
             false_alarm=True, has_before=True, detected=True, straddled_false_alarm=False,
             clean_detected=False, confirmation_delay_s=0.80, first_flag_delay_s=0.76),
    ])
    summary = ABL.summarize_event_metrics(ev)
    early = summary[summary['scenario'] == 'early_le_2s'].iloc[0]
    assert early['n_fault_trials'] == 2
    assert early['detected'] == pytest.approx(1.0)
    assert early['clean_detected'] == pytest.approx(0.5)
    assert early['pre_onset_fa_decided'] == pytest.approx(0.5)
    assert early['median_clean_delay_s'] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 2. Stage 1 CPD Baselines Tests (Synthetic Step Change, Zero External Data)
# ---------------------------------------------------------------------------
def _synthetic_stage1_maps():
    rng = np.random.default_rng(42)
    t = np.arange(0.01, 12.0, 0.01, dtype=np.float64)  # 1,199 frames at 10 ms hop
    n = len(t)
    d = 26
    f0 = rng.normal(0.0, 0.4, size=(n, d))
    fault = rng.normal(0.0, 0.4, size=(n, d))
    onset_idx = int(np.searchsorted(t, 7.0))
    fault[onset_idx:, :6] += 4.5  # clear step change at t = 7.0 s
    desc_map = {'F0L': (t, f0), 'F1L': (t, fault)}
    z_map = {'F0L': f0, 'F1L': fault}
    return desc_map, z_map


def test_stage1_exact_split_gains_locate_synthetic_step():
    desc_map, z_map = _synthetic_stage1_maps()
    t, _ = desc_map['F1L']
    z = z_map['F1L']
    lo, hi = 50, len(z) - 50
    k_l2, g_l2 = S1._l2_single_split_gain(z, lo, hi)
    k_rbf, g_rbf = S1._rbf_single_split_gain(z, gamma=1.0 / 26.0, lo=lo, hi=hi)
    assert abs(t[k_l2] - 7.0) <= 0.05 and g_l2 > 0
    assert abs(t[k_rbf] - 7.0) <= 0.05 and g_rbf > 0


def test_stage1_builtin_cpd_baselines_detect_step_and_zero_f0_fa():
    desc_map, z_map = _synthetic_stage1_maps()
    recs = ('F0L', 'F1L')
    for fn, tol in (
        (S1.run_pca_t2_spe, 0.25),
        (S1.run_multivariate_cusum, 2.05),  # 26-d M-CUSUM backtracks up to 2.0 s from confirmation
    ):
        out, dt_s = fn(desc_map, z_map, recordings=recs)
        assert dt_s >= 0.0
        assert out['F0L'] is None, f'{fn.__name__} raised false alarm on stationary F0L'
        assert out['F1L'] is not None, f'{fn.__name__} missed synthetic step at 7.0 s'
        assert abs(out['F1L'] - 7.0) <= tol, f'{fn.__name__} offset too large: {out["F1L"]}'


def test_stage1_ruptures_cpd_baselines_detect_step_and_zero_f0_fa():
    pytest.importorskip('ruptures')
    desc_map, z_map = _synthetic_stage1_maps()
    recs = ('F0L', 'F1L')
    for fn, tol in (
        (S1.run_kernel_cpd_rbf, 0.25),
        (S1.run_pelt_l2, 0.25),
    ):
        out, dt_s = fn(desc_map, z_map, recordings=recs)
        assert dt_s >= 0.0
        assert out['F0L'] is None, f'{fn.__name__} raised false alarm on stationary F0L'
        assert out['F1L'] is not None, f'{fn.__name__} missed synthetic step at 7.0 s'
        assert abs(out['F1L'] - 7.0) <= tol, f'{fn.__name__} offset too large: {out["F1L"]}'


def test_stage1_summary_metrics_exact():
    ref = {r: 8.0 for r in S1.LOCATABLE_12}
    pred = {r: (8.02 if r != 'F3M' else None) for r in S1.LOCATABLE_12}
    pred.update({'F0L': None, 'F0M': None, 'F4L': None, 'F4M': None})
    row = S1.summarize_cpd_method('TestCPD', pred, ref, ref, runtime_total_s=3.2)
    assert row['fault_detected_of_12'] == 11
    assert row['f0_fa_of_2'] == 0
    assert row['f4_flagged_of_2'] == 0
    assert row['median_abs_diff_vs_mmd_ms'] == pytest.approx(20.0)
    assert row['within_50ms_of_mmd'] == 11
    assert row['runtime_s_per_rec'] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 3. Stage 3 Baselines Architecture, Monotonicity & Source-F0 Leakage Tests
# ---------------------------------------------------------------------------
def test_score_to_prob_monotonic_invariants():
    scores = np.array([-5.0, 0.0, 2.5, 5.0, 100.0])
    probs = S3.score_to_prob_monotonic(scores, threshold=2.5, scale=1.5)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert np.all(np.diff(probs) > 0.0)
    assert probs[2] == pytest.approx(0.5)


def test_group4_f0_mask_never_includes_fault_recordings_or_pre_3s():
    meta = pd.DataFrame({
        'recording': ['F0L', 'F0L', 'F1L', 'F2L'],
        'center_time': [1.0, 4.0, 5.0, 9.0],
        'label': [0, 0, 0, 1],
    })
    mask = S3.f0_healthy_mask(meta, min_time=3.0)
    assert mask.tolist() == [False, True, False, False]


@pytest.mark.parametrize('family', ('1D-TCN', 'BiGRU', 'PatchTST'))
@pytest.mark.parametrize('in_ch,seq_len', ((13, 200), (130, 32)))
def test_group3_architectures_forward_shapes_and_finite_logits(family, in_ch, seq_len):
    net = S3.build_group3_net(family, in_ch, seq_len)
    x = torch.randn(4, in_ch, seq_len)
    out = net(x)
    assert out.shape == (4, 2)
    assert torch.isfinite(out).all()
    assert S3.count_parameters(net) > 10_000


@pytest.mark.parametrize('in_ch,seq_len', ((13, 200), (130, 32)))
def test_group4_conv1d_autoencoder_reconstructs_exact_shape(in_ch, seq_len):
    ae = S3.Conv1DAutoencoder(in_ch, seq_len)
    x = torch.randn(4, in_ch, seq_len)
    rec = ae(x)
    assert rec.shape == x.shape
    assert torch.isfinite(rec).all()


def _synthetic_stage3_bundles():
    rng = np.random.default_rng(7)
    n_tr, n_sc = 120, 60
    rec_tr = ['F0L'] * 60 + ['F1L'] * 60
    t_tr = np.concatenate([np.linspace(3.1, 10.0, 60), np.linspace(4.0, 11.0, 60)])
    y_tr = np.array([0] * 80 + [1] * 40, dtype=np.int64)
    m_tr = pd.DataFrame({'recording': rec_tr, 'center_time': t_tr, 'label': y_tr})

    x_cy_tr = rng.normal(0, 1, size=(n_tr, 26, 32)).astype(np.float32)
    x_cy_tr[y_tr == 1, :4, :] += 3.0
    x_m_tr = rng.normal(0, 1, size=(n_tr, 130, 32)).astype(np.float32)
    x_m_tr[y_tr == 1, :10, :] += 3.0

    right_idx = np.arange(1, n_sc + 1, dtype=np.int64) * 200
    y_sc = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    cohort_df = pd.DataFrame({
        'piece': 1, 'scenario': 'original', 'recording': 'F1M',
        'right_sample_index': right_idx,
        'time_since_start': np.linspace(0.5, 12.0, n_sc),
        'onset_since_start': 6.25,
        'label': y_sc,
        'near_onset': False,
    })
    m_sc = cohort_df[['piece', 'scenario', 'recording', 'right_sample_index']].copy()
    x_cy_sc = rng.normal(0, 1, size=(n_sc, 26, 32)).astype(np.float32)
    x_cy_sc[y_sc == 1, :4, :] += 3.0
    x_m_sc = rng.normal(0, 1, size=(n_sc, 130, 32)).astype(np.float32)
    x_m_sc[y_sc == 1, :10, :] += 3.0

    return {
        'L': dict(
            direction='L_to_M',
            cohort_df=cohort_df,
            csv_load_ms=10.0,
            cy=dict(x_tr=x_cy_tr, m_tr=m_tr, x_sc=x_cy_sc, m_sc=m_sc,
                    f0_bank_fit_s=0.0, feat_s_per_rec=0.1, feat_ms_per_win=0.1),
            meld=dict(x_tr=x_m_tr, m_tr=m_tr, x_sc=x_m_sc, m_sc=m_sc,
                      f0_bank_fit_s=1.0, feat_s_per_rec=1.0, feat_ms_per_win=2.0),
        )
    }


def test_stage3_group2_logreg_group4_and_common_window_summary_end_to_end():
    bundles = _synthetic_stage3_bundles()
    frames_all = []
    for rep in ('standalone', 'meld'):
        name, frames, eff = S3._run_group2('LogReg', rep, bundles, seeds=[0])
        assert name.endswith('LogReg') and len(frames) == 1
        assert frames[0]['p_fault'].notna().all() and eff['n_params'] > 0
        frames_all.extend(frames)

    for rep in ('standalone', 'meld'):
        name_p, frames_p, _ = S3._run_group4_pca(rep, bundles, seeds=[0])
        name_i, frames_i, _ = S3._run_group4_iforest(rep, bundles, seeds=[0])
        assert frames_p[0]['p_fault'].notna().all()
        assert frames_i[0]['p_fault'].notna().all()
        assert 'PCA' in name_p and 'iForest' in name_i
        frames_all.extend(frames_p)

    common = S3.summarize_common_windows(pd.concat(frames_all, ignore_index=True), start_seconds_list=(0.36, 3.0))
    assert set(common['common_start_s']) == {0.36, 3.0}
    assert set(common['model']) == {'Standalone_LogReg', 'MELD_LogReg', 'Standalone_PCA-KDE-KLD', 'MELD_PCA-T2-SPE'}
    assert S3._run_group3.__defaults__[-1] == 60


def test_stage3_group2_lightgbm_synthetic_runner():
    pytest.importorskip('lightgbm')
    bundles = _synthetic_stage3_bundles()
    for rep in ('standalone', 'meld'):
        name, frames, eff = S3._run_group2('LightGBM', rep, bundles, seeds=[0])
        assert name.endswith('LightGBM') and len(frames) == 1
        assert frames[0]['p_fault'].notna().all() and eff['n_params'] > 0
