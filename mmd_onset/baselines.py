"""Benchmark mmd_onset branch ablations and multivariate CPD baselines on GPVS-Faults.

Compares:
- mmd_onset cascade variants: mmd_Full, mmd_ED_only, mmd_G_only, mmd_J_only, mmd_NoRefine.
- Four same-mode F0-calibrated CPD baselines on shared 26-d grid-cycle descriptors
  (excluding the initial 20 ms virtual-PMU hold via warmup_calib_s = 0.025 s):
    * KernelCPD_RBF       (ruptures.KernelCPD rbf; Arlot 2019 / Truong 2020)
    * PELT_L2             (ruptures.Pelt l2; Killick 2012 / Truong 2020)
    * Multivariate_CUSUM  (Crosier 1988)
    * PCA_T2_SPE          (Bakdi 2021 / Qin 2003)

Run from repository root:
    python -m mmd_onset.baselines [--config mmd_onset/config.yaml] [--hoque-onsets CSV]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import joint as mmd_joint
from .configuration import load_config, validate
from .data import read_recording
from .detector import extract, fit
from .refinement import CycleResidualRefiner
from .selection import maximum, select_local, strong_energy_events

ALL_16_RECS = tuple(f'F{f}{m}' for m in ('L', 'M') for f in range(8))
LOCATABLE_12 = tuple(f'F{f}{m}' for m in ('L', 'M') for f in (1, 2, 3, 5, 6, 7))
HEALTHY_2 = ('F0L', 'F0M')
SHADING_2 = ('F4L', 'F4M')

LEVEL_CHANNELS = frozenset({'Ipv', 'Vpv', 'Vdc', 'Iabc', 'If', 'Vabc', 'Vf'})
DEFAULT_CHANNELS = (
    'Ipv', 'Vpv', 'Vdc', 'ia', 'ib', 'ic', 'va', 'vb', 'vc', 'Iabc', 'If', 'Vabc', 'Vf'
)
SEARCH_START_S = 0.5
SEARCH_END_MARGIN_S = 0.5
WARMUP_CALIB_S = 0.025


def _require_ruptures():
    try:
        import ruptures as rpt
    except ImportError as exc:
        raise ImportError(
            'ruptures is required for KernelCPD_RBF and PELT_L2 baselines. '
            'Install dependencies with: python -m pip install -r requirements.txt'
        ) from exc
    return rpt


def extract_26d_descriptors(
    csv_path: Path,
    channels: Iterable[str] = DEFAULT_CHANNELS,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract 20 ms window, 10 ms hop 26-d grid-cycle descriptors matching mmd_onset."""
    channels = tuple(channels)
    df = pd.read_csv(csv_path)
    times = df['Time'].to_numpy(dtype=np.float64)
    vals = df[list(channels)].to_numpy(dtype=np.float64)
    t0 = float(times[0])
    elapsed = times - t0
    dt = float(np.median(np.diff(times)))
    width = int(round(0.020 / dt))
    hop = int(round(0.010 / dt))
    starts = np.arange(0, len(times) - width + 1, hop, dtype=np.int64)
    seg = np.r_[0, np.cumsum(np.diff(times) > 5.0 * dt)]
    starts = starts[seg[starts] == seg[starts + width - 1]]
    raw = vals[starts[:, None] + np.arange(width)]
    feats = np.empty((len(starts), 2 * len(channels)), dtype=np.float64)
    for j, ch in enumerate(channels):
        x = raw[:, :, j]
        if ch in LEVEL_CHANNELS:
            feats[:, 2 * j] = x.mean(axis=1)
            feats[:, 2 * j + 1] = x.std(axis=1, ddof=0)
        else:
            feats[:, 2 * j] = np.sqrt(np.mean(x * x, axis=1))
            feats[:, 2 * j + 1] = x.mean(axis=1)
    win_times = elapsed[starts + width // 2]
    return win_times, feats, t0


def fit_f0_robust_scaler(
    win_times: np.ndarray,
    feats: np.ndarray,
    raw_csv: Path,
    channels: Iterable[str] = DEFAULT_CHANNELS,
    warmup_s: float = WARMUP_CALIB_S,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit median/MAD robust scaling on F0 descriptors for elapsed >= warmup_s."""
    channels = tuple(channels)
    x = feats[win_times >= warmup_s]
    med = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - med), axis=0)
    df = pd.read_csv(raw_csv)
    times = df['Time'].to_numpy(dtype=np.float64)
    elapsed = times - times[0]
    amp = np.median(
        np.abs(df.loc[elapsed >= warmup_s, list(channels)].to_numpy(dtype=np.float64)),
        axis=0,
    )
    floors = np.zeros(2 * len(channels), dtype=np.float64)
    for j, ch in enumerate(channels):
        abs_floor = 0.1 if ch in ('Vpv', 'Vdc', 'Vabc') else 0.01
        floor_val = max(abs_floor, 0.001 * float(amp[j]))
        floors[2 * j] = floor_val
        floors[2 * j + 1] = floor_val
    return med, np.maximum(mad, floors)


def _rbf_single_split_gain(z: np.ndarray, gamma: float, lo: int, hi: int) -> Tuple[int, float]:
    """Exact optimal 1-change-point RBF kernel cost reduction in [lo, hi) via 2D prefix sums."""
    n = len(z)
    if hi <= lo:
        return lo, 0.0
    sq = np.sum(z * z, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (z @ z.T), 0.0)
    gram = np.exp(-gamma * dist2)
    prefix = np.pad(gram.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    total_sum = prefix[n, n]
    cost_full = n - total_sum / n
    ks = np.arange(lo, hi, dtype=np.int64)
    s_left = prefix[ks, ks]
    s_right = total_sum - prefix[ks, n] - prefix[n, ks] + prefix[ks, ks]
    cost_split = n - (s_left / ks) - (s_right / (n - ks))
    gains = cost_full - cost_split
    best_i = int(np.argmax(gains))
    return int(ks[best_i]), float(gains[best_i])


def _l2_single_split_gain(z: np.ndarray, lo: int, hi: int) -> Tuple[int, float]:
    """Exact optimal 1-change-point L2 mean-shift cost reduction in [lo, hi)."""
    n = len(z)
    if hi <= lo:
        return lo, 0.0
    cs = np.cumsum(z, axis=0)
    total = cs[-1]
    ks = np.arange(lo, hi, dtype=np.int64)
    m1 = cs[ks - 1] / ks[:, None]
    m2 = (total[None, :] - cs[ks - 1]) / (n - ks)[:, None]
    gains = (ks * (n - ks) / n) * np.sum((m1 - m2) ** 2, axis=1)
    best_i = int(np.argmax(gains))
    return int(ks[best_i]), float(gains[best_i])


def run_kernel_cpd_rbf(
    desc_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    z_map: Dict[str, np.ndarray],
    recordings: Iterable[str] = ALL_16_RECS,
) -> Tuple[Dict[str, Optional[float]], float]:
    """ruptures.KernelCPD(kernel='rbf') single-split detector calibrated on same-mode F0."""
    rpt = _require_ruptures()
    t0 = time.perf_counter()
    recordings = tuple(recordings)
    modes = sorted({name[-1] for name in recordings})
    gamma_by_mode, thresh_by_mode = {}, {}
    for mode in modes:
        t_f0, _ = desc_map[f'F0{mode}']
        z_f0 = z_map[f'F0{mode}']
        valid = t_f0 >= WARMUP_CALIB_S
        t_v, z_v = t_f0[valid], z_f0[valid]
        sub_idx = np.linspace(0, len(z_v) - 1, min(len(z_v), 512), dtype=int)
        zs = z_v[sub_idx]
        sq = np.sum(zs * zs, axis=1, keepdims=True)
        d2 = np.maximum(sq + sq.T - 2.0 * (zs @ zs.T), 0.0)
        med_d2 = float(np.median(d2[np.triu_indices(len(zs), 1)]))
        gamma = 1.0 / max(med_d2, 1e-3)
        gamma_by_mode[mode] = gamma
        lo = int(np.searchsorted(t_v, SEARCH_START_S))
        hi = int(np.searchsorted(t_v, t_v[-1] - SEARCH_END_MARGIN_S))
        _, g_full = _rbf_single_split_gain(z_v, gamma, lo, hi)
        mid = len(z_v) // 2
        _, g_h1 = _rbf_single_split_gain(z_v[:mid], gamma, max(5, lo), max(6, mid - 50))
        _, g_h2 = _rbf_single_split_gain(z_v[mid:], gamma, 50, max(51, len(z_v) - mid - 50))
        thresh_by_mode[mode] = 1.2 * max(g_full, g_h1, g_h2, 1e-6)

    out: Dict[str, Optional[float]] = {}
    for name in recordings:
        mode = name[-1]
        t_arr, _ = desc_map[name]
        z_arr = z_map[name]
        valid = t_arr >= WARMUP_CALIB_S
        t_v, z_v = t_arr[valid], z_arr[valid]
        lo = int(np.searchsorted(t_v, SEARCH_START_S))
        hi = int(np.searchsorted(t_v, t_v[-1] - SEARCH_END_MARGIN_S))
        if hi <= lo:
            hi = int(np.searchsorted(t_v, t_v[-1] - 0.1))
        best_k, gain = _rbf_single_split_gain(z_v, gamma_by_mode[mode], lo, hi)
        if gain >= thresh_by_mode[mode]:
            algo = rpt.KernelCPD(kernel='rbf', min_size=5, params={'gamma': gamma_by_mode[mode]}).fit(z_v)
            bk = int(algo.predict(n_bkps=1)[0])
            if lo <= bk < hi:
                best_k = bk
            out[name] = float(t_v[best_k])
        else:
            out[name] = None
    return out, time.perf_counter() - t0


def run_pelt_l2(
    desc_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    z_map: Dict[str, np.ndarray],
    recordings: Iterable[str] = ALL_16_RECS,
) -> Tuple[Dict[str, Optional[float]], float]:
    """ruptures.Pelt(model='l2', min_size=5, jump=5) with F0-calibrated zero-FA penalty."""
    rpt = _require_ruptures()
    t0 = time.perf_counter()
    recordings = tuple(recordings)
    modes = sorted({name[-1] for name in recordings})
    pen_by_mode = {}
    for mode in modes:
        t_f0, _ = desc_map[f'F0{mode}']
        z_f0 = z_map[f'F0{mode}']
        valid = t_f0 >= WARMUP_CALIB_S
        t_v, z_v = t_f0[valid], z_f0[valid]
        lo = int(np.searchsorted(t_v, SEARCH_START_S))
        hi = int(np.searchsorted(t_v, t_v[-1] - SEARCH_END_MARGIN_S))
        _, g_full = _l2_single_split_gain(z_v, lo, hi)
        beta = 1.2 * max(g_full, 1e-6)
        algo = rpt.Pelt(model='l2', min_size=5, jump=5).fit(z_v)
        for _ in range(10):
            if len(algo.predict(pen=beta)) <= 1:
                break
            beta *= 1.5
        pen_by_mode[mode] = beta

    out: Dict[str, Optional[float]] = {}
    for name in recordings:
        mode = name[-1]
        t_arr, _ = desc_map[name]
        z_arr = z_map[name]
        valid = t_arr >= WARMUP_CALIB_S
        t_v, z_v = t_arr[valid], z_arr[valid]
        algo = rpt.Pelt(model='l2', min_size=5, jump=5).fit(z_v)
        bkps = [b for b in algo.predict(pen=pen_by_mode[mode]) if b < len(t_v)]
        in_window = [b for b in bkps if SEARCH_START_S <= t_v[b] <= t_v[-1] - 0.1]
        out[name] = float(t_v[in_window[0]]) if in_window else None
    return out, time.perf_counter() - t0


def run_multivariate_cusum(
    desc_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    z_map: Dict[str, np.ndarray],
    recordings: Iterable[str] = ALL_16_RECS,
    k_ref: float = 0.5,
) -> Tuple[Dict[str, Optional[float]], float]:
    """Crosier (1988) Multivariate CUSUM on F0-whitened 26-d descriptors."""
    t0 = time.perf_counter()
    recordings = tuple(recordings)
    modes = sorted({name[-1] for name in recordings})

    def mcusum_norms(zw: np.ndarray) -> np.ndarray:
        s = np.zeros(zw.shape[1], dtype=np.float64)
        norms = np.zeros(len(zw), dtype=np.float64)
        for i in range(len(zw)):
            cand = s + zw[i]
            c_norm = float(np.linalg.norm(cand))
            if c_norm <= k_ref:
                s[:] = 0.0
                norms[i] = 0.0
            else:
                s = (1.0 - k_ref / c_norm) * cand
                norms[i] = c_norm - k_ref
        return norms

    whiten_by_mode, h_by_mode = {}, {}
    for mode in modes:
        t_f0, _ = desc_map[f'F0{mode}']
        z_f0 = z_map[f'F0{mode}']
        valid = t_f0 >= WARMUP_CALIB_S
        t_v, z_v = t_f0[valid], z_f0[valid]
        mu = z_v.mean(axis=0)
        cov = np.cov(z_v, rowvar=False) + 1e-2 * np.eye(z_v.shape[1])
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-4))) @ eigvecs.T
        whiten_by_mode[mode] = (mu, inv_sqrt)
        norms_f0 = mcusum_norms((z_v - mu) @ inv_sqrt)
        h_by_mode[mode] = 1.2 * float(np.max(norms_f0[t_v >= SEARCH_START_S]))

    out: Dict[str, Optional[float]] = {}
    for name in recordings:
        mode = name[-1]
        t_arr, _ = desc_map[name]
        z_arr = z_map[name]
        valid = t_arr >= WARMUP_CALIB_S
        t_v, z_v = t_arr[valid], z_arr[valid]
        mu, inv_sqrt = whiten_by_mode[mode]
        norms = mcusum_norms((z_v - mu) @ inv_sqrt)
        exceed = (norms > h_by_mode[mode]) & (t_v >= SEARCH_START_S)
        run, chosen = 0, None
        for i in range(len(exceed)):
            run = run + 1 if exceed[i] else 0
            if run >= 3:
                j = i
                while j > 0 and norms[j - 1] > 0.0 and (t_v[i] - t_v[j - 1]) <= 2.0:
                    j -= 1
                chosen = float(t_v[j])
                break
        out[name] = chosen
    return out, time.perf_counter() - t0


def run_pca_t2_spe(
    desc_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
    z_map: Dict[str, np.ndarray],
    recordings: Iterable[str] = ALL_16_RECS,
) -> Tuple[Dict[str, Optional[float]], float]:
    """PCA Hotelling T^2 + SPE (95% variance on F0, 1.2x max F0 gate, 5-step confirmation)."""
    t0 = time.perf_counter()
    recordings = tuple(recordings)
    modes = sorted({name[-1] for name in recordings})
    pca_by_mode = {}
    for mode in modes:
        t_f0, _ = desc_map[f'F0{mode}']
        z_f0 = z_map[f'F0{mode}']
        valid = t_f0 >= WARMUP_CALIB_S
        t_v, z_v = t_f0[valid], z_f0[valid]
        pca = PCA(n_components=0.95, svd_solver='full').fit(z_v)
        scores = pca.transform(z_v)
        recon = pca.inverse_transform(scores)
        t2 = np.sum((scores ** 2) / np.maximum(pca.explained_variance_, 1e-6), axis=1)
        spe = np.sum((z_v - recon) ** 2, axis=1)
        sr = t_v >= SEARCH_START_S
        t2_lim = 1.2 * max(float(np.max(t2[sr])), 1e-6)
        spe_lim = 1.2 * max(float(np.max(spe[sr])), 1e-6)
        pca_by_mode[mode] = (pca, t2_lim, spe_lim)

    out: Dict[str, Optional[float]] = {}
    for name in recordings:
        mode = name[-1]
        t_arr, _ = desc_map[name]
        z_arr = z_map[name]
        valid = t_arr >= WARMUP_CALIB_S
        t_v, z_v = t_arr[valid], z_arr[valid]
        pca, t2_lim, spe_lim = pca_by_mode[mode]
        scores = pca.transform(z_v)
        recon = pca.inverse_transform(scores)
        t2 = np.sum((scores ** 2) / np.maximum(pca.explained_variance_, 1e-6), axis=1)
        spe = np.sum((z_v - recon) ** 2, axis=1)
        exceed = (np.maximum(t2 / t2_lim, spe / spe_lim) > 1.0) & (t_v >= SEARCH_START_S)
        run, chosen = 0, None
        for i in range(len(exceed)):
            run = run + 1 if exceed[i] else 0
            if run >= 5:
                chosen = float(t_v[i - 4])
                break
        out[name] = chosen
    return out, time.perf_counter() - t0


def run_mmd_branch_ablations(config: dict) -> Tuple[List[dict], Dict[str, Dict[str, Optional[float]]]]:
    """Run mmd_onset cascade and single-branch ablations (Full, ED_only, G_only, J_only, NoRefine)."""
    data_dir = Path(config['data_dir'])
    recordings = tuple(config['recordings'])
    modes = sorted({name[-1] for name in recordings})

    t0_fit = time.perf_counter()
    recs = {
        name: read_recording(
            data_dir / f'{name}.csv', config['warmup_seconds'], config['gap_factor'], config['channels']
        )
        for name in recordings
    }
    models = {m: fit(recs[f'F0{m}'], config) for m in modes}
    refiners = {m: CycleResidualRefiner.fit(recs[f'F0{m}'], config) for m in modes}
    for m in modes:
        models[m].ensure_joint()
    fit_s = time.perf_counter() - t0_fit

    names_order = ('mmd_Full', 'mmd_ED_only', 'mmd_G_only', 'mmd_J_only', 'mmd_NoRefine')
    results: Dict[str, Dict[str, Optional[float]]] = {k: {} for k in names_order}
    timings = {k: fit_s for k in names_order}

    for name in recordings:
        mode = name[-1]
        rec = recs[name]
        model = models[mode]
        refiner = refiners[mode]

        t_s0 = time.perf_counter()
        extracted = extract(rec, config)
        frames, windows, values, _ = extracted
        cols = model.local_scores(rec, extracted)
        cols.update(model.ensure_joint().score(rec, frames, windows, values))
        cols['joint_evaluated'] = np.ones(len(frames), dtype=np.uint8)
        table = pd.concat([frames, pd.DataFrame(cols, index=frames.index)], axis=1)
        score_dt = time.perf_counter() - t_s0
        for k in timings:
            timings[k] += score_dt

        local_choice = select_local(table, rec, config)
        full_choice = mmd_joint.select(table, config, local_choice)
        if full_choice is None:
            results['mmd_Full'][name] = None
            results['mmd_NoRefine'][name] = None
        else:
            br, idx, peak, _cnt = full_choice
            row = table.iloc[idx]
            results['mmd_NoRefine'][name] = float(row.split_elapsed)
            if br == 'short_energy':
                onset_series = pd.Series({
                    'branch': br, 'segment_id': int(row.segment_id),
                    'group_index': idx, 'peak_group_index': peak,
                    'coarse_sample_index': int(row.original_split),
                    'coarse_Time': float(row.split_time),
                    'coarse_elapsed': float(row.split_elapsed),
                })
                res, _ = refiner.refine(rec, onset_series, table)
                results['mmd_Full'][name] = float(res.get('elapsed', row.split_elapsed))
            else:
                results['mmd_Full'][name] = float(row.split_elapsed)

        ed_cands = strong_energy_events(table, rec, config)
        if not ed_cands:
            results['mmd_ED_only'][name] = None
        else:
            times_arr = table.split_elapsed.to_numpy(float)
            idx, peak = min(ed_cands, key=lambda item: (times_arr[item[0]], times_arr[item[1]]))
            row = table.iloc[idx]
            onset_series = pd.Series({
                'branch': 'short_energy', 'segment_id': int(row.segment_id),
                'group_index': idx, 'peak_group_index': peak,
                'coarse_sample_index': int(row.original_split),
                'coarse_Time': float(row.split_time),
                'coarse_elapsed': float(row.split_elapsed),
            })
            res, _ = refiner.refine(rec, onset_series, table)
            results['mmd_ED_only'][name] = float(res.get('elapsed', row.split_elapsed))

        g_choice = maximum(table, '', config)
        if (
            g_choice is None
            or float(table['ratio'].iloc[g_choice[1]]) < float(config['joint_confirmation']['max_local_ratio'])
        ):
            results['mmd_G_only'][name] = None
        else:
            results['mmd_G_only'][name] = float(table.iloc[g_choice[0]].split_elapsed)

        j_opts = mmd_joint.options(config)
        confirmation = np.zeros(len(table), dtype=int)
        for context in j_opts['contexts_seconds']:
            tag = f'{context:g}s'
            confirmation += (
                table[f'joint_valid__{tag}'].to_numpy(bool)
                & (table[f'joint_ratio__{tag}'].to_numpy() > j_opts['context_ratio'])
            )
        j_view = table.assign(
            joint_valid=table.joint_valid.to_numpy(bool)
            & (confirmation >= j_opts['min_confirming_contexts'])
        )
        j_choice = maximum(j_view, 'joint_', config, early_edge=True)
        results['mmd_J_only'][name] = None if j_choice is None else float(table.iloc[j_choice[0]].split_elapsed)

    meta_rows = [dict(method=k, runtime_total_s=timings[k]) for k in names_order]
    return meta_rows, results


def summarize_cpd_method(
    method_name: str,
    onsets_elapsed: Dict[str, Optional[float]],
    ref_mmd_elapsed: Dict[str, float],
    ref_hoque_elapsed: Optional[Dict[str, float]],
    runtime_total_s: float,
    n_recordings: int = 16,
) -> dict:
    """Compute standardized Stage 1 summary row for one onset / CPD method."""
    det_12 = [r for r in LOCATABLE_12 if onsets_elapsed.get(r) is not None and np.isfinite(onsets_elapsed[r])]
    f0_fa = sum(1 for r in HEALTHY_2 if onsets_elapsed.get(r) is not None and np.isfinite(onsets_elapsed[r]))
    f4_det = sum(1 for r in SHADING_2 if onsets_elapsed.get(r) is not None and np.isfinite(onsets_elapsed[r]))
    diffs_mmd = [abs(onsets_elapsed[r] - ref_mmd_elapsed[r]) * 1000.0 for r in det_12 if r in ref_mmd_elapsed]
    row = dict(
        method=method_name,
        fault_detected_of_12=len(det_12),
        f0_fa_of_2=f0_fa,
        f4_flagged_of_2=f4_det,
        median_abs_diff_vs_mmd_ms=round(float(np.median(diffs_mmd)), 2) if diffs_mmd else float('nan'),
        max_abs_diff_vs_mmd_ms=round(float(np.max(diffs_mmd)), 2) if diffs_mmd else float('nan'),
        within_50ms_of_mmd=sum(1 for d in diffs_mmd if d <= 50.0),
        within_100ms_of_mmd=sum(1 for d in diffs_mmd if d <= 100.0),
        runtime_total_s=round(float(runtime_total_s), 3),
        runtime_s_per_rec=round(float(runtime_total_s) / max(n_recordings, 1), 4),
    )
    if ref_hoque_elapsed:
        diffs_h = [abs(onsets_elapsed[r] - ref_hoque_elapsed[r]) * 1000.0 for r in det_12 if r in ref_hoque_elapsed]
        row['median_abs_diff_vs_hoque_ms'] = round(float(np.median(diffs_h)), 2) if diffs_h else float('nan')
        row['within_50ms_of_hoque'] = sum(1 for d in diffs_h if d <= 50.0)
    return row


def run_baselines(
    config: dict,
    output_dir: Path,
    hoque_onsets_csv: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run mmd_onset ablations and 4 CPD baselines, saving per_recording.csv & summary.csv."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(config['data_dir'])
    recordings = tuple(config['recordings'])

    meta_mmd, res_mmd = run_mmd_branch_ablations(config)
    ref_mmd = {k: v for k, v in res_mmd['mmd_Full'].items() if v is not None}

    t_desc0 = time.perf_counter()
    desc_map, t0_map = {}, {}
    for rec in recordings:
        wt, feats, t0_val = extract_26d_descriptors(data_dir / f'{rec}.csv', config['channels'])
        desc_map[rec] = (wt, feats)
        t0_map[rec] = t0_val
    scalers = {
        m: fit_f0_robust_scaler(desc_map[f'F0{m}'][0], desc_map[f'F0{m}'][1], data_dir / f'F0{m}.csv', config['channels'])
        for m in sorted({r[-1] for r in recordings})
    }
    z_map = {rec: (desc_map[rec][1] - scalers[rec[-1]][0]) / scalers[rec[-1]][1] for rec in recordings}
    desc_dt = time.perf_counter() - t_desc0

    ref_hoque = None
    all_methods: List[Tuple[str, Dict[str, Optional[float]], float]] = [
        (m['method'], res_mmd[m['method']], m['runtime_total_s']) for m in meta_mmd
    ]
    if hoque_onsets_csv is not None and Path(hoque_onsets_csv).is_file():
        hdf = pd.read_csv(hoque_onsets_csv).set_index('file')
        hoque_elapsed = {
            rec: (float(hdf.loc[rec, 'onset_t']) - t0_map[rec] if bool(hdf.loc[rec, 'locatable']) else None)
            for rec in recordings
            if rec in hdf.index
        }
        ref_hoque = {k: v for k, v in hoque_elapsed.items() if v is not None}
        all_methods.append(('Hoque_03_onset', hoque_elapsed, float('nan')))

    for name, fn in (
        ('KernelCPD_RBF', run_kernel_cpd_rbf),
        ('PELT_L2', run_pelt_l2),
        ('Multivariate_CUSUM', run_multivariate_cusum),
        ('PCA_T2_SPE', run_pca_t2_spe),
    ):
        onsets_out, dt_s = fn(desc_map, z_map, recordings)
        all_methods.append((name, onsets_out, desc_dt + dt_s))

    summary_rows, per_rec_rows = [], []
    for method_name, onsets_el, rt_s in all_methods:
        summary_rows.append(
            summarize_cpd_method(method_name, onsets_el, ref_mmd, ref_hoque, rt_s, len(recordings))
        )
        for rec in recordings:
            val = onsets_el.get(rec)
            diff_mmd = (val - ref_mmd[rec]) * 1000.0 if (val is not None and rec in ref_mmd) else float('nan')
            per_rec_rows.append(dict(
                method=method_name,
                recording=rec,
                onset_elapsed_s=val,
                diff_vs_mmd_ms=diff_mmd,
            ))

    summary_df = pd.DataFrame(summary_rows)
    per_rec_df = pd.DataFrame(per_rec_rows)
    summary_df.to_csv(output_dir / 'summary.csv', index=False)
    per_rec_df.to_csv(output_dir / 'per_recording.csv', index=False)
    print(summary_df.to_string(index=False), flush=True)
    print(f'Output: {output_dir}', flush=True)
    return summary_df, per_rec_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--data-dir', type=Path, default=None, help='override data_dir in config.yaml')
    parser.add_argument('--hoque-onsets', type=Path, default=None, help='optional external onsets.csv reference')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(__file__).resolve().parent.parent / 'outputs' / 'mmd_onset' / 'baselines',
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.data_dir is not None:
        cfg['data_dir'] = str(args.data_dir.expanduser().resolve())
    run_baselines(validate(cfg), args.output_dir, args.hoque_onsets)


if __name__ == '__main__':
    main()
