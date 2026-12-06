"""Cross-mode baseline suite: 8 model families x 2 input representations (Standalone & MELD).

Evaluates standard open-source implementations across three method groups on the
exact recording-disjoint MPPT <-> IPPT protocol and shared target scenarios:
- Group 2 (Linear / GBDT):         LogReg, LightGBM
- Group 3 (Deep 1D Sequence):      1D-TCN, BiGRU, PatchTST
- Group 4 (Unsupervised F0-only):  PCA (PCA-KDE-KLD standalone / PCA-T2-SPE MELD),
                                   iForest, 1D-CAE

Each family is tested in paired representations:
- standalone: raw 13x200 waveforms (deep sequence / 1D-CAE) or 26x32 causal
              grid-cycle descriptor sequences / 104-d summaries (tabular / PCA)
- meld:       clean 130-channel causal MELD features (52 G + 39 E + 39 L,
              mask-free, warmup_seconds = 0.025 s) or 390-d summaries

Run from repository root:
    python main-detection/baselines.py [--models LogReg LightGBM ...] [--representations standalone meld]
"""
from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
MELD_DIR = HERE / 'MELD-CNN'
for _p in (str(HERE), str(MELD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compare as CMP  # noqa: E402
import features as F  # noqa: E402
from model import feature_dropout, resolve_device  # noqa: E402
import train as T  # noqa: E402

WIN_SAMPLES = 200
SEQ_LEN = 32
GROUP_SIZES_130 = (4, 3, 3)

ALL_FAMILIES = ('LogReg', 'LightGBM', '1D-TCN', 'BiGRU', 'PatchTST', 'PCA', 'iForest', '1D-CAE')
ALL_REPS = ('standalone', 'meld')


def score_to_prob_monotonic(scores: np.ndarray, threshold: float, scale: float) -> np.ndarray:
    """Strictly monotonic map (-inf, +inf) -> (0, 1) with score == threshold <=> p == 0.5."""
    s = np.asarray(scores, dtype=np.float64)
    denom = max(float(scale), 1e-6)
    z = (s - float(threshold)) / denom
    return 0.5 + 0.5 * (z / (1.0 + np.abs(z)))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# Feature Extraction Helpers (Standalone Waveforms / Cycle Seqs & MELD 130ch)
# ---------------------------------------------------------------------------
def extract_raw_waveforms(rec, cfg: dict, onset: Optional[float] = None) -> Tuple[np.ndarray, pd.DataFrame]:
    """Extract [N, 13, 200] causal raw waveforms for complete 20 ms windows starting at elapsed >= warmup."""
    meta = F.window_metadata(rec, dict(cfg, start_seconds=0.0), onset)
    elapsed = rec.times - rec.times[0]
    starts = meta['right_sample_index'].to_numpy(dtype=np.int64) - (WIN_SAMPLES - 1)
    keep = elapsed[starts] >= cfg['warmup_seconds']
    starts_k = starts[keep]
    meta_k = meta.loc[keep].reset_index(drop=True)
    if not len(starts_k):
        return np.zeros((0, len(F.VARIABLES), WIN_SAMPLES), dtype=np.float32), meta_k
    x = rec.values[starts_k[:, None] + np.arange(WIN_SAMPLES)].transpose(0, 2, 1).astype(np.float32)
    return x, meta_k


def extract_cycle_sequences(rec, cfg: dict, onset: Optional[float] = None) -> Tuple[np.ndarray, pd.DataFrame]:
    """Extract [N, 26, 32] causal 32-step sequences of 26-d grid-cycle descriptors."""
    ends, desc, seg = F.descriptors(rec, cfg)
    desc26 = desc.reshape(len(desc), 2 * len(F.VARIABLES)).astype(np.float32)
    meta = F.window_metadata(rec, dict(cfg, start_seconds=0.0), onset)
    grid, keep = F._grid(ends, seg, meta['right_sample_index'].to_numpy() + 1, SEQ_LEN)
    meta_k = meta.loc[keep].reset_index(drop=True)
    if not len(meta_k):
        return np.zeros((0, 2 * len(F.VARIABLES), SEQ_LEN), dtype=np.float32), meta_k
    return desc26[grid].transpose(0, 2, 1).copy(), meta_k


def cycle_seq_to_104d(seq: np.ndarray) -> np.ndarray:
    """[N, 26, 32] -> [N, 104]: [last, mean, std, last - first]."""
    if len(seq) == 0:
        return np.zeros((0, 104), dtype=np.float32)
    return np.concatenate(
        [seq[:, :, -1], seq.mean(axis=2), seq.std(axis=2), seq[:, :, -1] - seq[:, :, 0]],
        axis=1,
    ).astype(np.float32)


def meld_seq_to_390d(seq130: np.ndarray) -> np.ndarray:
    """[N, C, 32] -> [N, 3*C]: [last, mean, max]."""
    c = seq130.shape[1] if seq130.ndim == 3 else 130
    if len(seq130) == 0:
        return np.zeros((0, 3 * c), dtype=np.float32)
    return np.concatenate([seq130[:, :, -1], seq130.mean(axis=2), seq130.max(axis=2)], axis=1).astype(np.float32)


def f0_healthy_mask(meta_tr: pd.DataFrame, min_time: float = 3.0) -> np.ndarray:
    """Strict source-F0 healthy mask (t >= min_time) for Group 4 unsupervised fitting."""
    return (meta_tr['recording'].str.startswith('F0') & (meta_tr['center_time'] >= min_time)).to_numpy()


# ---------------------------------------------------------------------------
# PyTorch Architectures (Group 3 Deep 1D Sequence & Group 4 1D-CAE)
# ---------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, bias=False)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_ch, out_ch, kernel_size, dilation),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(),
            nn.Dropout(dropout),
            CausalConv1d(out_ch, out_ch, kernel_size, dilation),
            nn.GroupNorm(8, out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1, bias=False), nn.GroupNorm(8, out_ch)
        )

    def forward(self, x):
        return torch.relu(self.net(x) + self.skip(x))


class DilatedCausalTCN(nn.Module):
    """4-block residual dilated causal 1D-TCN (dilations 1, 2, 4, 8)."""

    def __init__(self, in_channels: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            CausalConv1d(in_channels, hidden, 3, dilation=1),
            nn.GroupNorm(8, hidden),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            TCNBlock(hidden, hidden, 3, 1, dropout),
            TCNBlock(hidden, hidden, 3, 2, dropout),
            TCNBlock(hidden, hidden, 3, 4, dropout),
            TCNBlock(hidden, hidden, 3, 8, dropout),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class BiGRUClassifier(nn.Module):
    """Conv1d stem + 2-layer bidirectional GRU classifier."""

    def __init__(self, in_channels: int, seq_len: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        if seq_len >= 100:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, hidden, kernel_size=5, stride=2, padding=2, bias=False),
                nn.GroupNorm(8, hidden),
                nn.ReLU(),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, hidden, kernel_size=1, bias=False),
                nn.GroupNorm(8, hidden),
                nn.ReLU(),
            )
        self.gru = nn.GRU(hidden, hidden, num_layers=2, bidirectional=True, dropout=dropout, batch_first=True)
        self.head = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)
        out, _ = self.gru(h)
        return self.head(out.mean(dim=1))


class PatchTSTLite(nn.Module):
    """Compact PatchTST-style temporal Transformer for 13x200 waveforms or 130x32 MELD sequences."""

    def __init__(self, in_channels: int, seq_len: int, d_model: int = 64, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        if seq_len >= 100:
            self.patch_len, self.stride = 20, 10
        else:
            self.patch_len, self.stride = 4, 2
        n_patches = (seq_len - self.patch_len) // self.stride + 1
        self.proj = nn.Linear(in_channels * self.patch_len, d_model)
        pos = torch.arange(n_patches, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, n_patches, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x):
        patches = x.unfold(dimension=2, size=self.patch_len, step=self.stride)
        patches = patches.permute(0, 2, 1, 3).reshape(x.shape[0], patches.shape[2], -1)
        h = self.proj(patches) + self.pe[:, : patches.shape[1], :]
        h = self.norm(self.encoder(h))
        return self.head(h.mean(dim=1))


class Conv1DAutoencoder(nn.Module):
    """Symmetric 3-layer 1D Conv-Autoencoder trained strictly on source-F0 healthy windows."""

    def __init__(self, in_channels: int, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(48, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 48, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(48, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(64, in_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x):
        rec = self.decoder(self.encoder(x))
        if rec.shape[2] != self.seq_len:
            rec = nn.functional.interpolate(rec, size=self.seq_len, mode='linear', align_corners=False)
        return rec


def build_group3_net(family: str, in_ch: int, seq_len: int) -> nn.Module:
    if family == '1D-TCN':
        return DilatedCausalTCN(in_ch, hidden=64, dropout=0.1)
    if family == 'BiGRU':
        return BiGRUClassifier(in_ch, seq_len=seq_len, hidden=64, dropout=0.1)
    if family == 'PatchTST':
        return PatchTSTLite(in_ch, seq_len=seq_len, d_model=64, nhead=4, dropout=0.1)
    raise ValueError(f'Unknown Group 3 family: {family}')


@torch.inference_mode()
def _torch_predict_proba(model: nn.Module, x_np: np.ndarray, device: torch.device, batch: int = 512) -> np.ndarray:
    model.eval()
    if not len(x_np):
        return np.zeros(0, dtype=np.float32)
    out = []
    for i in range(0, len(x_np), batch):
        xb = torch.as_tensor(x_np[i : i + batch], device=device)
        out.append(model(xb).softmax(dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


@torch.inference_mode()
def _cae_mse_scores(model: nn.Module, x_np: np.ndarray, device: torch.device, batch: int = 512) -> np.ndarray:
    model.eval()
    if not len(x_np):
        return np.zeros(0, dtype=np.float32)
    out = []
    for i in range(0, len(x_np), batch):
        xb = torch.as_tensor(x_np[i : i + batch], device=device)
        rec = model(xb)
        out.append(((xb - rec) ** 2).mean(dim=(1, 2)).cpu())
    return torch.cat(out).numpy()


def _kde_kld_scores(pc_seq: np.ndarray, ref_kdes: List[Tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
    """Vectorized 1D KDE KL-divergence over 32-step sliding windows per retained principal component."""
    n, k_dim, _ = pc_seq.shape
    total_kld = np.zeros(n, dtype=np.float64)
    eps = 1e-12
    for j in range(k_dim):
        grid, p_ref, bw = ref_kdes[j]
        vals = pc_seq[:, j, :]
        inv_2bw2 = 0.5 / (bw * bw)
        for lo in range(0, n, 1024):
            chunk = vals[lo : lo + 1024]
            diff = chunk[:, :, None] - grid[None, None, :]
            dens = np.exp(-diff * diff * inv_2bw2).mean(axis=1) + eps
            p_win = dens / dens.sum(axis=1, keepdims=True)
            total_kld[lo : lo + 1024] += np.sum(p_win * np.log(p_win / p_ref[None, :]), axis=1)
    return total_kld


# ---------------------------------------------------------------------------
# Data Preparation & Cohort Alignment
# ---------------------------------------------------------------------------
def _prepare_direction_bundle(cfg: dict, source: str, pieces: pd.DataFrame, need_standalone: bool, need_meld: bool) -> dict:
    folder = Path(cfg['data_dir'])
    onset_table = T.read_onsets(cfg['onset_dir'])
    target = T.other(source)
    direction = f'{source}_to_{target}'
    src_names = [f'F{f}{source}' for f in cfg['recordings']]
    tgt_pieces = pieces[pieces['mode'] == target]
    all_names = sorted(set(src_names) | set(tgt_pieces['recording'].unique()))

    t_csv0 = time.perf_counter()
    recs = {n: F.read_recording(folder / f'{n}.csv', cfg) for n in all_names}
    csv_load_ms = (time.perf_counter() - t_csv0) * 1000.0 / max(len(all_names), 1)

    cohort_cfg = dict(cfg, start_seconds=0.0)
    cropped_pieces = []
    cohort_parts = []
    for row in tgt_pieces.itertuples():
        end = getattr(row, 'crop_end', np.nan)
        piece = F.crop(recs[row.recording], row.crop_start, None if np.isnan(end) else end)
        onset = None if np.isnan(row.onset_in_crop) else float(row.onset_in_crop)
        cohort = F.window_metadata(piece, cohort_cfg, onset).assign(
            piece=int(row.piece),
            scenario=str(row.scenario),
            time_since_start=lambda df: df['center_time'],
            onset_since_start=np.nan if onset is None else onset,
        )
        cropped_pieces.append((row, piece, onset))
        cohort_parts.append(cohort)
    cohort_df = pd.concat(cohort_parts, ignore_index=True)

    bundle = dict(direction=direction, cohort_df=cohort_df, csv_load_ms=csv_load_ms)

    if need_meld:
        tb0 = time.perf_counter()
        bank = F.fit_bank(recs[f'F0{source}'], cfg)
        bank_s = time.perf_counter() - tb0
        tm0 = time.perf_counter()
        sb_l, sl_l, sm_l = [], [], []
        for n in src_names:
            on = None if n.startswith('F0') else float(onset_table[n])
            b, l, m = F.raw_sequences(recs[n], bank, cfg, on)
            keep = ~m.near_onset.to_numpy()
            sb_l.append(b[keep]); sl_l.append(l[keep]); sm_l.append(m.loc[keep].reset_index(drop=True))
        sb, sl = np.concatenate(sb_l), np.concatenate(sl_l)
        sm = pd.concat(sm_l, ignore_index=True)
        scaler = F.fit_scaler(sb, sl, cfg)
        x_tr = F.assemble(sb, sl, scaler, cfg)

        sc_x, sc_m = [], []
        orig_wins, orig_recs = 0, 0
        for row, piece, onset in cropped_pieces:
            b, l, m = F.raw_sequences(piece, bank, cfg, onset)
            sc_x.append(F.assemble(b, l, scaler, cfg))
            sc_m.append(m.assign(piece=int(row.piece), scenario=str(row.scenario)))
            if row.scenario == 'original':
                orig_wins += len(m); orig_recs += 1
        meld_dt = time.perf_counter() - tm0
        bundle['meld'] = dict(
            x_tr=x_tr, m_tr=sm, x_sc=np.concatenate(sc_x), m_sc=pd.concat(sc_m, ignore_index=True),
            f0_bank_fit_s=bank_s,
            feat_s_per_rec=meld_dt / max(len(src_names) + orig_recs, 1),
            feat_ms_per_win=meld_dt * 1000.0 / max(len(sm) + orig_wins, 1),
        )

    if need_standalone:
        tw0 = time.perf_counter()
        wf_tr_l, wf_tr_m = [], []
        for n in src_names:
            on = None if n.startswith('F0') else float(onset_table[n])
            x, m = extract_raw_waveforms(recs[n], cfg, on)
            keep = ~m.near_onset.to_numpy()
            wf_tr_l.append(x[keep]); wf_tr_m.append(m.loc[keep].reset_index(drop=True))
        wf_sc_l, wf_sc_m = [], []
        orig_w, orig_r = 0, 0
        for row, piece, onset in cropped_pieces:
            x, m = extract_raw_waveforms(piece, cfg, onset)
            wf_sc_l.append(x); wf_sc_m.append(m.assign(piece=int(row.piece), scenario=str(row.scenario)))
            if row.scenario == 'original':
                orig_w += len(m); orig_r += 1
        wf_dt = time.perf_counter() - tw0
        bundle['wf'] = dict(
            x_tr=np.concatenate(wf_tr_l), m_tr=pd.concat(wf_tr_m, ignore_index=True),
            x_sc=np.concatenate(wf_sc_l), m_sc=pd.concat(wf_sc_m, ignore_index=True),
            f0_bank_fit_s=0.0,
            feat_s_per_rec=wf_dt / max(len(src_names) + orig_r, 1),
            feat_ms_per_win=wf_dt * 1000.0 / max(sum(len(m) for m in wf_tr_m) + orig_w, 1),
        )

        tc0 = time.perf_counter()
        cy_tr_l, cy_tr_m = [], []
        for n in src_names:
            on = None if n.startswith('F0') else float(onset_table[n])
            x, m = extract_cycle_sequences(recs[n], cfg, on)
            keep = ~m.near_onset.to_numpy()
            cy_tr_l.append(x[keep]); cy_tr_m.append(m.loc[keep].reset_index(drop=True))
        cy_sc_l, cy_sc_m = [], []
        orig_cw, orig_cr = 0, 0
        for row, piece, onset in cropped_pieces:
            x, m = extract_cycle_sequences(piece, cfg, onset)
            cy_sc_l.append(x); cy_sc_m.append(m.assign(piece=int(row.piece), scenario=str(row.scenario)))
            if row.scenario == 'original':
                orig_cw += len(m); orig_cr += 1
        cy_dt = time.perf_counter() - tc0
        bundle['cy'] = dict(
            x_tr=np.concatenate(cy_tr_l), m_tr=pd.concat(cy_tr_m, ignore_index=True),
            x_sc=np.concatenate(cy_sc_l), m_sc=pd.concat(cy_sc_m, ignore_index=True),
            f0_bank_fit_s=0.0,
            feat_s_per_rec=cy_dt / max(len(src_names) + orig_cr, 1),
            feat_ms_per_win=cy_dt * 1000.0 / max(sum(len(m) for m in cy_tr_m) + orig_cw, 1),
        )
    return bundle


def _merge_preds(cohort_df: pd.DataFrame, m_sc: pd.DataFrame, prob: np.ndarray, direction: str, seed: int, model_name: str) -> pd.DataFrame:
    p_df = m_sc[['piece', 'right_sample_index']].assign(p_fault=prob.astype(np.float64))
    merged = cohort_df.merge(p_df, on=['piece', 'right_sample_index'], how='left')
    merged['decided'] = merged['p_fault'].notna()
    merged['pred'] = (merged['decided'] & (merged['p_fault'] >= 0.5)).astype(int)
    return merged.assign(model=model_name, direction=direction, seed=seed)


# ---------------------------------------------------------------------------
# Runners for Groups 2, 3, 4
# ---------------------------------------------------------------------------
def _run_group2(family: str, rep: str, bundles: Dict[str, dict], seeds: Sequence[int]) -> Tuple[str, List[pd.DataFrame], dict]:
    rep_tag = 'Standalone' if rep == 'standalone' else 'MELD'
    model_name = f'{rep_tag}_{family}'
    if family == 'LightGBM':
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                'lightgbm is required for LightGBM baselines. '
                'Install dependencies with: python -m pip install -r requirements.txt'
            ) from exc
    frames, tr_s, inf_w, inf_r, fm = [], [], [], [], []
    n_params = 0
    for b in bundles.values():
        slot = b['cy'] if rep == 'standalone' else b['meld']
        x_tr = cycle_seq_to_104d(slot['x_tr']) if rep == 'standalone' else meld_seq_to_390d(slot['x_tr'])
        x_sc = cycle_seq_to_104d(slot['x_sc']) if rep == 'standalone' else meld_seq_to_390d(slot['x_sc'])
        m_tr, m_sc = slot['m_tr'], slot['m_sc']
        fm.append((b['csv_load_ms'], slot['f0_bank_fit_s'], slot['feat_s_per_rec'], slot['feat_ms_per_win']))

        y_tr = (m_tr['label'].to_numpy() > 0).astype(np.int64)
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        x_tr_s = np.clip((x_tr - mu) / sd, -10.0, 10.0)
        x_sc_s = np.clip((x_sc - mu) / sd, -10.0, 10.0)
        orig_m = (m_sc['scenario'] == 'original').to_numpy()
        n_orig_recs = int(m_sc.loc[orig_m, 'recording'].nunique())

        for seed in seeds:
            t0 = time.perf_counter()
            if family == 'LogReg':
                clf = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', solver='lbfgs', random_state=seed)
                clf.fit(x_tr_s, y_tr)
                n_params = int(clf.coef_.size + clf.intercept_.size)
            else:
                clf = lgb.LGBMClassifier(
                    n_estimators=300, num_leaves=31, learning_rate=0.05,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    class_weight='balanced', random_state=seed, verbose=-1, n_jobs=4,
                )
                clf.fit(x_tr_s, y_tr)
                n_params = int(clf.booster_.num_trees() * 31)
            tr_s.append(time.perf_counter() - t0)

            ti0 = time.perf_counter()
            _ = clf.predict_proba(x_sc_s[orig_m])[:, 1]
            ti = time.perf_counter() - ti0
            inf_w.append(ti * 1000.0 / max(int(orig_m.sum()), 1))
            inf_r.append(ti * 1000.0 / max(n_orig_recs, 1))
            prob = clf.predict_proba(x_sc_s)[:, 1]
            frames.append(_merge_preds(b['cohort_df'], m_sc, prob, b['direction'], seed, model_name))

    eff = _pack_eff(model_name, 'Group2_Tabular', rep_tag, family, n_params, 'cpu', fm, tr_s, tr_s, inf_w, inf_r, [0.0])
    return model_name, frames, eff


def _run_group3(
    family: str, rep: str, bundles: Dict[str, dict], seeds: Sequence[int], device: torch.device,
    meld_group_sizes: Tuple[int, ...] = GROUP_SIZES_130,
    epochs: int = 60,
) -> Tuple[str, List[pd.DataFrame], dict]:
    rep_tag = 'Standalone' if rep == 'standalone' else 'MELD'
    model_name = f'{rep_tag}_{family}'
    epochs = int(epochs)
    use_fd = rep == 'meld'
    frames, tr_s, tr_ep, inf_w, inf_r, vram, fm = [], [], [], [], [], [], []
    n_params = 0

    for b in bundles.values():
        slot = b['wf'] if rep == 'standalone' else b['meld']
        x_tr, m_tr, x_sc, m_sc = slot['x_tr'], slot['m_tr'], slot['x_sc'], slot['m_sc']
        fm.append((b['csv_load_ms'], slot['f0_bank_fit_s'], slot['feat_s_per_rec'], slot['feat_ms_per_win']))

        if rep == 'standalone':
            mu = x_tr.mean(axis=(0, 2), keepdims=True)
            sd = x_tr.std(axis=(0, 2), keepdims=True) + 1e-6
            x_tr_s = ((x_tr - mu) / sd).astype(np.float32)
            x_sc_s = ((x_sc - mu) / sd).astype(np.float32)
        else:
            x_tr_s = x_tr.astype(np.float32, copy=False)
            x_sc_s = x_sc.astype(np.float32, copy=False)

        y_np = (m_tr['label'].to_numpy() > 0).astype(np.int64)
        counts = np.bincount(y_np, minlength=2)
        weights = torch.tensor(len(y_np) / (2.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        x_tr_t = torch.as_tensor(x_tr_s, device=device)
        y_tr_t = torch.as_tensor(y_np, device=device)
        in_ch, seq_len = int(x_tr_s.shape[1]), int(x_tr_s.shape[2])
        orig_m = (m_sc['scenario'] == 'original').to_numpy()
        n_orig_recs = int(m_sc.loc[orig_m, 'recording'].nunique())

        for seed in seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                torch.cuda.reset_peak_memory_stats(device)

            model = build_group3_net(family, in_ch, seq_len).to(device)
            n_params = count_parameters(model)
            criterion = nn.CrossEntropyLoss(weight=weights)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=3e-4 * 0.05)

            _sync_device(device)
            t0 = time.perf_counter()
            for _ in range(epochs):
                model.train()
                order = torch.randperm(len(x_tr_t), device=device)
                for lo in range(0, len(x_tr_t), 128):
                    idx = order[lo : lo + 128]
                    optimizer.zero_grad(set_to_none=True)
                    xb = x_tr_t[idx]
                    if use_fd:
                        xb = feature_dropout(xb, 0.1, group_sizes=meld_group_sizes)
                    loss = criterion(model(xb), y_tr_t[idx])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                scheduler.step()
            _sync_device(device)
            dt_seed = time.perf_counter() - t0
            tr_s.append(dt_seed); tr_ep.append(dt_seed / epochs)

            _sync_device(device)
            ti0 = time.perf_counter()
            _ = _torch_predict_proba(model, x_sc_s[orig_m], device)
            _sync_device(device)
            ti = time.perf_counter() - ti0
            inf_w.append(ti * 1000.0 / max(int(orig_m.sum()), 1))
            inf_r.append(ti * 1000.0 / max(n_orig_recs, 1))
            vram.append(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if device.type == 'cuda' else 0.0)
            prob = _torch_predict_proba(model, x_sc_s, device)
            frames.append(_merge_preds(b['cohort_df'], m_sc, prob, b['direction'], seed, model_name))
            del model, optimizer, scheduler
        del x_tr_t, y_tr_t
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

    eff = _pack_eff(model_name, 'Group3_DeepSeq', rep_tag, family, n_params, str(device), fm, tr_ep, tr_s, inf_w, inf_r, vram)
    return model_name, frames, eff


def _run_group4_pca(rep: str, bundles: Dict[str, dict], seeds: Sequence[int]) -> Tuple[str, List[pd.DataFrame], dict]:
    rep_tag = 'Standalone' if rep == 'standalone' else 'MELD'
    model_name = 'Standalone_PCA-KDE-KLD' if rep == 'standalone' else 'MELD_PCA-T2-SPE'
    frames, tr_s, inf_w, inf_r, fm = [], [], [], [], []
    n_params = 0

    for b in bundles.values():
        slot = b['cy'] if rep == 'standalone' else b['meld']
        x_tr, m_tr, x_sc, m_sc = slot['x_tr'], slot['m_tr'], slot['x_sc'], slot['m_sc']
        fm.append((b['csv_load_ms'], slot['f0_bank_fit_s'], slot['feat_s_per_rec'], slot['feat_ms_per_win']))
        f0_idx = f0_healthy_mask(m_tr, min_time=3.0)
        orig_m = (m_sc['scenario'] == 'original').to_numpy()
        n_orig_recs = int(m_sc.loc[orig_m, 'recording'].nunique())

        t0 = time.perf_counter()
        if rep == 'standalone':
            x_f0_seq = x_tr[f0_idx]
            x_f0_flat = x_f0_seq[:, :, -1]
            mu = x_f0_flat.mean(axis=0)
            sd = np.maximum(x_f0_flat.std(axis=0), 1e-6)
            pca = PCA(n_components=0.95, svd_solver='full').fit(np.clip((x_f0_flat - mu) / sd, -10.0, 10.0))
            n_params = int(pca.components_.size + mu.size * 2)

            z_f0_seq = np.clip((x_f0_seq - mu[None, :, None]) / sd[None, :, None], -10.0, 10.0)
            pc_f0_seq = np.einsum('nct,kc->nkt', z_f0_seq, pca.components_)
            ref_kdes = []
            for j in range(pca.n_components_):
                vals = pc_f0_seq[:, j, :].ravel()
                grid = np.linspace(float(np.percentile(vals, 0.5)) - 3.0, float(np.percentile(vals, 99.5)) + 3.0, 64)
                bw = max(1.06 * float(np.std(vals)) * (SEQ_LEN ** -0.2), 0.15)
                p_ref = gaussian_kde(vals)(grid) + 1e-12
                ref_kdes.append((grid, p_ref / p_ref.sum(), bw))

            def _score_sa(arr):
                z_s = np.clip((arr - mu[None, :, None]) / sd[None, :, None], -10.0, 10.0)
                pc_s = np.einsum('nct,kc->nkt', z_s, pca.components_)
                kld = _kde_kld_scores(pc_s, ref_kdes)
                z_last = z_s[:, :, -1]
                spe = np.sum((z_last - pca.inverse_transform(pca.transform(z_last))) ** 2, axis=1)
                return kld, spe

            kld_f0, spe_f0 = _score_sa(x_f0_seq)
            kld_lim, spe_lim = max(float(np.percentile(kld_f0, 99.0)), 1e-6), max(float(np.percentile(spe_f0, 99.0)), 1e-6)
            score_f0 = np.maximum(kld_f0 / kld_lim, spe_f0 / spe_lim)
            thresh, scale = float(np.percentile(score_f0, 99.0)), max(float(np.std(score_f0)), 0.1)
            tr_s.append(time.perf_counter() - t0)

            ti0 = time.perf_counter()
            kld_o, spe_o = _score_sa(x_sc[orig_m])
            _ = np.maximum(kld_o / kld_lim, spe_o / spe_lim)
            ti = time.perf_counter() - ti0
            kld_sc, spe_sc = _score_sa(x_sc)
            sc_scores = np.maximum(kld_sc / kld_lim, spe_sc / spe_lim)
        else:
            x_f0 = x_tr[f0_idx, :, -1]
            mu = x_f0.mean(axis=0)
            sd = np.maximum(x_f0.std(axis=0), 1e-6)
            pca = PCA(n_components=0.95, svd_solver='full').fit(np.clip((x_f0 - mu) / sd, -10.0, 10.0))
            n_params = int(pca.components_.size + mu.size * 2)

            def _score_m(arr):
                z = np.clip((arr - mu) / sd, -10.0, 10.0)
                sc = pca.transform(z)
                t2 = np.sum((sc ** 2) / np.maximum(pca.explained_variance_, 1e-6), axis=1)
                spe = np.sum((z - pca.inverse_transform(sc)) ** 2, axis=1)
                return t2, spe

            t2_f0, spe_f0 = _score_m(x_f0)
            t2_lim, spe_lim = max(float(np.percentile(t2_f0, 99.0)), 1e-6), max(float(np.percentile(spe_f0, 99.0)), 1e-6)
            score_f0 = np.maximum(t2_f0 / t2_lim, spe_f0 / spe_lim)
            thresh, scale = float(np.percentile(score_f0, 99.0)), max(float(np.std(score_f0)), 0.1)
            tr_s.append(time.perf_counter() - t0)

            ti0 = time.perf_counter()
            t2_o, spe_o = _score_m(x_sc[orig_m, :, -1])
            _ = np.maximum(t2_o / t2_lim, spe_o / spe_lim)
            ti = time.perf_counter() - ti0
            t2_sc, spe_sc = _score_m(x_sc[:, :, -1])
            sc_scores = np.maximum(t2_sc / t2_lim, spe_sc / spe_lim)

        inf_w.append(ti * 1000.0 / max(int(orig_m.sum()), 1))
        inf_r.append(ti * 1000.0 / max(n_orig_recs, 1))
        prob = score_to_prob_monotonic(sc_scores, thresh, scale)
        for seed in seeds:
            frames.append(_merge_preds(b['cohort_df'], m_sc, prob, b['direction'], seed, model_name))

    eff = _pack_eff(model_name, 'Group4_UnsupF0', rep_tag, 'PCA', n_params, 'cpu', fm, tr_s, tr_s, inf_w, inf_r, [0.0])
    return model_name, frames, eff


def _run_group4_iforest(rep: str, bundles: Dict[str, dict], seeds: Sequence[int]) -> Tuple[str, List[pd.DataFrame], dict]:
    rep_tag = 'Standalone' if rep == 'standalone' else 'MELD'
    model_name = f'{rep_tag}_iForest'
    frames, tr_s, inf_w, inf_r, fm = [], [], [], [], []
    n_params = 0

    for b in bundles.values():
        slot = b['cy'] if rep == 'standalone' else b['meld']
        x_tr = cycle_seq_to_104d(slot['x_tr']) if rep == 'standalone' else meld_seq_to_390d(slot['x_tr'])
        x_sc = cycle_seq_to_104d(slot['x_sc']) if rep == 'standalone' else meld_seq_to_390d(slot['x_sc'])
        m_tr, m_sc = slot['m_tr'], slot['m_sc']
        fm.append((b['csv_load_ms'], slot['f0_bank_fit_s'], slot['feat_s_per_rec'], slot['feat_ms_per_win']))

        x_f0 = x_tr[f0_healthy_mask(m_tr, min_time=3.0)]
        mu, sd = x_f0.mean(axis=0, keepdims=True), np.maximum(x_f0.std(axis=0, keepdims=True), 1e-6)
        x_f0_s = np.clip((x_f0 - mu) / sd, -10.0, 10.0)
        x_sc_s = np.clip((x_sc - mu) / sd, -10.0, 10.0)
        orig_m = (m_sc['scenario'] == 'original').to_numpy()
        n_orig_recs = int(m_sc.loc[orig_m, 'recording'].nunique())

        for seed in seeds:
            t0 = time.perf_counter()
            clf = IsolationForest(n_estimators=200, max_samples='auto', random_state=seed, n_jobs=4).fit(x_f0_s)
            score_f0 = -clf.decision_function(x_f0_s)
            thresh, scale = float(np.percentile(score_f0, 99.0)), max(float(np.std(score_f0)), 0.05)
            tr_s.append(time.perf_counter() - t0)
            n_params = int(sum(est.tree_.node_count for est in clf.estimators_))

            ti0 = time.perf_counter()
            _ = -clf.decision_function(x_sc_s[orig_m])
            ti = time.perf_counter() - ti0
            inf_w.append(ti * 1000.0 / max(int(orig_m.sum()), 1))
            inf_r.append(ti * 1000.0 / max(n_orig_recs, 1))
            prob = score_to_prob_monotonic(-clf.decision_function(x_sc_s), thresh, scale)
            frames.append(_merge_preds(b['cohort_df'], m_sc, prob, b['direction'], seed, model_name))

    eff = _pack_eff(model_name, 'Group4_UnsupF0', rep_tag, 'iForest', n_params, 'cpu', fm, tr_s, tr_s, inf_w, inf_r, [0.0])
    return model_name, frames, eff


def _run_group4_cae(
    rep: str, bundles: Dict[str, dict], seeds: Sequence[int], device: torch.device
) -> Tuple[str, List[pd.DataFrame], dict]:
    rep_tag = 'Standalone' if rep == 'standalone' else 'MELD'
    model_name = f'{rep_tag}_1D-CAE'
    epochs = 40
    frames, tr_s, tr_ep, inf_w, inf_r, vram, fm = [], [], [], [], [], [], []
    n_params = 0

    for b in bundles.values():
        slot = b['wf'] if rep == 'standalone' else b['meld']
        x_tr, m_tr, x_sc, m_sc = slot['x_tr'], slot['m_tr'], slot['x_sc'], slot['m_sc']
        fm.append((b['csv_load_ms'], slot['f0_bank_fit_s'], slot['feat_s_per_rec'], slot['feat_ms_per_win']))

        x_f0 = x_tr[f0_healthy_mask(m_tr, min_time=3.0)]
        mu = x_f0.mean(axis=(0, 2), keepdims=True)
        sd = x_f0.std(axis=(0, 2), keepdims=True) + 1e-6
        x_f0_s = np.clip((x_f0 - mu) / sd, -10.0, 10.0).astype(np.float32)
        x_sc_s = np.clip((x_sc - mu) / sd, -10.0, 10.0).astype(np.float32)
        x_f0_t = torch.as_tensor(x_f0_s, device=device)
        in_ch, seq_len = int(x_f0_s.shape[1]), int(x_f0_s.shape[2])
        orig_m = (m_sc['scenario'] == 'original').to_numpy()
        n_orig_recs = int(m_sc.loc[orig_m, 'recording'].nunique())

        for seed in seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
                torch.cuda.reset_peak_memory_stats(device)

            model = Conv1DAutoencoder(in_ch, seq_len).to(device)
            n_params = count_parameters(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

            _sync_device(device)
            t0 = time.perf_counter()
            for _ in range(epochs):
                model.train()
                order = torch.randperm(len(x_f0_t), device=device)
                for lo in range(0, len(x_f0_t), 64):
                    xb = x_f0_t[order[lo : lo + 64]]
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.mse_loss(model(xb), xb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
            _sync_device(device)
            dt_seed = time.perf_counter() - t0
            tr_s.append(dt_seed); tr_ep.append(dt_seed / epochs)

            score_f0 = _cae_mse_scores(model, x_f0_s, device)
            thresh, scale = float(np.percentile(score_f0, 99.0)), max(float(np.std(score_f0)), 1e-4)
            _sync_device(device)
            ti0 = time.perf_counter()
            _ = _cae_mse_scores(model, x_sc_s[orig_m], device)
            _sync_device(device)
            ti = time.perf_counter() - ti0
            inf_w.append(ti * 1000.0 / max(int(orig_m.sum()), 1))
            inf_r.append(ti * 1000.0 / max(n_orig_recs, 1))
            vram.append(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if device.type == 'cuda' else 0.0)

            prob = score_to_prob_monotonic(_cae_mse_scores(model, x_sc_s, device), thresh, scale)
            frames.append(_merge_preds(b['cohort_df'], m_sc, prob, b['direction'], seed, model_name))
            del model, optimizer
        del x_f0_t
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

    eff = _pack_eff(model_name, 'Group4_UnsupF0', rep_tag, '1D-CAE', n_params, str(device), fm, tr_ep, tr_s, inf_w, inf_r, vram)
    return model_name, frames, eff


def _pack_eff(model_name, group, rep, family, n_params, device, fm, tr_ep, tr_s, inf_w, inf_r, vram) -> dict:
    return dict(
        model=model_name, group=group, representation=rep, family=family,
        n_params=int(n_params), device=device,
        csv_load_ms_per_file=round(float(np.mean([x[0] for x in fm])), 3),
        f0_bank_fit_s=round(float(np.mean([x[1] for x in fm])), 4),
        feat_extract_s_per_rec=round(float(np.mean([x[2] for x in fm])), 5),
        feat_extract_ms_per_20ms_win=round(float(np.mean([x[3] for x in fm])), 5),
        train_s_per_epoch=round(float(np.mean(tr_ep)), 4),
        train_s_per_seed=round(float(np.mean(tr_s)), 3),
        infer_ms_per_win=round(float(np.mean(inf_w)), 5),
        infer_ms_per_rec=round(float(np.mean(inf_r)), 3),
        peak_vram_mb=round(float(np.max(vram)), 2),
    )


def _summarize_events(ev: pd.DataFrame) -> pd.DataFrame:
    if ev.empty:
        return pd.DataFrame()
    rows = []
    early_set = set(CMP.EARLY)
    for (model, direction), g_all in ev.groupby(['model', 'direction'], sort=False):
        for sc_name, mask in (('original', g_all.scenario == 'original'), ('early_le_2s', g_all.scenario.isin(early_set))):
            g = g_all.loc[mask]
            if g.empty:
                continue
            faults = g[g.detected.notna()]
            dec_pre = g[g.has_before]
            clean_ok = faults[faults.clean_detected.fillna(False).astype(bool)]
            rows.append(dict(
                model=model, direction=direction, scenario=sc_name,
                n_fault_trials=len(faults), n_trials=len(g),
                detected=float(faults.detected.mean()) if len(faults) else np.nan,
                clean_detected=float(faults.clean_detected.mean()) if len(faults) else np.nan,
                straddled_false_alarm=float(faults.straddled_false_alarm.mean()) if len(faults) else np.nan,
                pre_onset_fa_decided=float(dec_pre.false_alarm.mean()) if len(dec_pre) else np.nan,
                median_delay_s=float(faults.confirmation_delay_s.median()) if len(faults) else np.nan,
                median_clean_delay_s=float(clean_ok.confirmation_delay_s.median()) if len(clean_ok) else np.nan,
            ))
    return pd.DataFrame(rows)


def summarize_common_windows(
    full_w: pd.DataFrame,
    start_seconds_list: Sequence[float] = (0.36, 3.0),
) -> pd.DataFrame:
    """Score all baseline models strictly on shared decided windows at each common start cutoff."""
    if full_w.empty:
        return pd.DataFrame()
    keys = ['direction', 'seed', 'piece', 'right_sample_index']
    n_models = int(full_w['model'].nunique())
    parts = []
    for cutoff in start_seconds_list:
        eligible = (
            full_w['time_since_start'].ge(float(cutoff))
            & full_w['decided'].astype(bool)
            & full_w['p_fault'].notna()
        )
        counts = eligible.groupby([full_w[c] for c in keys], sort=False).transform('sum')
        shared = full_w.loc[eligible & counts.eq(n_models)]
        if shared.empty:
            continue
        early = shared.loc[shared['scenario'].isin(CMP.EARLY)].assign(scenario='early_le_2s')
        pooled = pd.concat([shared, early], ignore_index=True) if not early.empty else shared
        summary = CMP.summarize_windows(CMP.window_metrics(pooled)).round(4).reset_index()
        summary.insert(0, 'common_start_s', float(cutoff))
        parts.append(summary)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run_baselines(
    cfg: dict,
    families: Sequence[str],
    representations: Sequence[str],
    directions: Sequence[str],
    seeds: Sequence[int],
    scenario_file: Path,
    output_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run requested baseline families x representations and write unified CSV summaries."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg['train'].get('device', 'auto'))
    pieces = pd.read_csv(scenario_file)

    need_sa = 'standalone' in representations
    need_meld = 'meld' in representations
    bundles = {}
    for source in directions:
        print(f'[baselines] Preparing shared features for source={source}...', flush=True)
        bundles[source] = _prepare_direction_bundle(cfg, source, pieces, need_sa, need_meld)

    all_frames: List[pd.DataFrame] = []
    eff_rows: List[dict] = []

    for family in families:
        for rep in representations:
            if family in ('LogReg', 'LightGBM'):
                name, frames, eff = _run_group2(family, rep, bundles, seeds)
            elif family in ('1D-TCN', 'BiGRU', 'PatchTST'):
                name, frames, eff = _run_group3(
                    family, rep, bundles, seeds, device,
                    meld_group_sizes=F.channel_group_sizes(cfg),
                    epochs=int(cfg['train']['epochs']),
                )
            elif family == 'PCA':
                name, frames, eff = _run_group4_pca(rep, bundles, seeds)
            elif family == 'iForest':
                name, frames, eff = _run_group4_iforest(rep, bundles, seeds)
            elif family == '1D-CAE':
                name, frames, eff = _run_group4_cae(rep, bundles, seeds, device)
            else:
                raise ValueError(f'Unknown family: {family}')

            model_df = pd.concat(frames, ignore_index=True)
            for (direction, seed), g in model_df.groupby(['direction', 'seed']):
                sc_dir = output_dir / name / 'scenarios' / direction
                sc_dir.mkdir(parents=True, exist_ok=True)
                g.drop(columns=['model', 'direction', 'seed', 'pred']).to_csv(sc_dir / f'seed_{seed}.csv.gz', index=False)

            all_frames.append(model_df)
            eff_rows.append(eff)
            w_sub = CMP.summarize_windows(CMP.window_metrics(model_df)).reset_index()
            orig = w_sub[w_sub['scenario'] == 'original']
            summary_str = ' | '.join(
                f'{r.direction}: F1={r.f1_mean:.4f}±{r.f1_std:.4f} FPR={r.false_alarm_mean * 100:.2f}% AUROC={r.auroc_mean:.4f}'
                for r in orig.itertuples()
            )
            print(f'[baselines] {name} ({eff["train_s_per_seed"]:.2f}s/seed) -> {summary_str}', flush=True)

    full_w = pd.concat(all_frames, ignore_index=True)
    win_summary = CMP.summarize_windows(CMP.window_metrics(full_w)).round(4).reset_index()
    common_win_summary = summarize_common_windows(full_w)
    ev_summary = _summarize_events(CMP.events(full_w)).round(4)
    eff_df = pd.DataFrame(eff_rows)

    win_summary.to_csv(output_dir / 'baselines_window_summary.csv', index=False)
    if not common_win_summary.empty:
        common_win_summary.to_csv(output_dir / 'baselines_common_window_summary.csv', index=False)
    ev_summary.to_csv(output_dir / 'baselines_event_summary.csv', index=False)
    eff_df.to_csv(output_dir / 'baselines_efficiency.csv', index=False)
    print(f'[baselines] Complete. Outputs saved under {output_dir}', flush=True)
    return win_summary, ev_summary, eff_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None, help='path to MELD-CNN config.yaml')
    parser.add_argument('--models', nargs='+', default=list(ALL_FAMILIES), choices=list(ALL_FAMILIES))
    parser.add_argument('--representations', nargs='+', default=list(ALL_REPS), choices=list(ALL_REPS))
    parser.add_argument('--directions', nargs='+', default=['L', 'M'], choices=['L', 'M'])
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--onset-dir', type=Path, default=None)
    parser.add_argument('--scenario-file', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=HERE.parent / 'outputs' / 'baselines')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default=None)
    args = parser.parse_args()

    cfg = T.load_config() if args.config is None else T.load_config(args.config)
    if args.device is not None:
        cfg['train']['device'] = args.device
    for key in ('data_dir', 'onset_dir', 'scenario_file'):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = str(val.expanduser().resolve())
    scenario_file = Path(cfg['scenario_file'])
    if not scenario_file.is_file():
        parser.error(f'Scenario file not found: {scenario_file}. Run python main-detection/make_scenarios.py first.')
    seeds = args.seeds if args.seeds is not None else list(cfg['seeds'])
    run_baselines(cfg, args.models, args.representations, args.directions, seeds, scenario_file, args.output_dir)


if __name__ == '__main__':
    main()
