"""Run the full 9-variant MELD-CNN component and feature-dropout ablation study.

Reuses source-calibrated MELD raw sequences once per direction, then trains and
evaluates all requested variants (default: all 2^3 - 1 = 7 non-empty subsets of
{gaussian, energy, lag} plus symmetric lag-drop control and no-dropout control)
through the exact gap-safe, straddle-rejecting evaluator in compare.py.

Run from repository root:
    python main-detection/MELD-CNN/ablation.py [--variants G+E+L G+E ...] [--seeds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
MAIN_DETECTION = HERE.parent
for _p in (str(HERE), str(MAIN_DETECTION)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compare as CMP  # noqa: E402
import features as F  # noqa: E402
from model import BinaryCNN1D, predict_proba, resolve_device  # noqa: E402
import train as T  # noqa: E402


@dataclass(frozen=True)
class AblationVariant:
    name: str
    components: Tuple[str, ...]
    feature_dropout: float = 0.1
    drop_lag: bool = False


ABLATION_VARIANTS: Tuple[AblationVariant, ...] = (
    AblationVariant('G+E+L', ('gaussian', 'energy', 'lag'), 0.1, False),
    AblationVariant('G+E+L_sym_fd', ('gaussian', 'energy', 'lag'), 0.1, True),
    AblationVariant('G+E+L_no_fd', ('gaussian', 'energy', 'lag'), 0.0, False),
    AblationVariant('G+E', ('gaussian', 'energy'), 0.1, False),
    AblationVariant('G+L', ('gaussian', 'lag'), 0.1, False),
    AblationVariant('E+L', ('energy', 'lag'), 0.1, False),
    AblationVariant('G', ('gaussian',), 0.1, False),
    AblationVariant('E', ('energy',), 0.1, False),
    AblationVariant('L', ('lag',), 0.1, False),
)
VARIANT_MAP: Dict[str, AblationVariant] = {v.name: v for v in ABLATION_VARIANTS}


def variant_config(base_cfg: dict, variant: AblationVariant, output_dir: Path) -> dict:
    """Build an isolated MELD-CNN config for one ablation variant."""
    cfg = deepcopy(base_cfg)
    cfg['output_dir'] = str(Path(output_dir).expanduser().resolve())
    cfg['features']['components'] = list(variant.components)
    cfg['train']['feature_dropout'] = float(variant.feature_dropout)
    cfg['train']['drop_lag_in_feature_dropout'] = bool(variant.drop_lag)
    return cfg


def _extract_direction_raw(cfg: dict, source: str, pieces: Optional[pd.DataFrame]) -> dict:
    """Compute raw source/target/scenario MELD tensors ONCE per direction."""
    folder = Path(cfg['data_dir'])
    onset_table = T.read_onsets(cfg['onset_dir'])
    target = T.other(source)
    names = {m: [f'F{f}{m}' for f in cfg['recordings']] for m in (source, target)}
    onsets = {n: float(onset_table[n]) for m in names for n in names[m] if not n.startswith('F0')}
    all_names = [n for m in names for n in names[m]]
    recs = {n: F.read_recording(folder / f'{n}.csv', cfg) for n in all_names}
    bank = F.fit_bank(recs[f'F0{source}'], cfg)

    sb, sl, sm = T.build_inputs([recs[n] for n in names[source]], bank, None, cfg, onsets)
    keep_s = ~sm.near_onset.to_numpy()
    sb, sl, sm = sb[keep_s], sl[keep_s], sm.loc[keep_s].reset_index(drop=True)
    scaler = F.fit_scaler(sb, sl, cfg)

    tb, tl, tm = T.build_inputs([recs[n] for n in names[target]], bank, None, cfg, onsets)
    keep_t = ~tm.near_onset.to_numpy()
    tb, tl, tm = tb[keep_t], tl[keep_t], tm.loc[keep_t].reset_index(drop=True)

    sc_items = []
    if pieces is not None:
        cohort_cfg = dict(cfg, start_seconds=0.0)
        for row in pieces[pieces['mode'] == target].itertuples():
            if row.recording not in recs:
                recs[row.recording] = F.read_recording(folder / f'{row.recording}.csv', cfg)
            end = getattr(row, 'crop_end', np.nan)
            piece = F.crop(recs[row.recording], row.crop_start, None if np.isnan(end) else end)
            onset = None if np.isnan(row.onset_in_crop) else float(row.onset_in_crop)
            cohort = F.window_metadata(piece, cohort_cfg, onset)
            pb, pl, pm = F.raw_sequences(piece, bank, cfg)
            sc_items.append((row, onset, cohort, pb, pl, pm))

    return dict(
        source=source,
        target=target,
        direction=f'{source}_to_{target}',
        bank=bank,
        scaler=scaler,
        sb=sb, sl=sl, sm=sm,
        tb=tb, tl=tl, tm=tm,
        sc_items=sc_items,
    )


def _score_scenarios_cached(
    vcfg: dict,
    cached: dict,
    seeds: Sequence[int],
    device: torch.device,
) -> pd.DataFrame:
    """Evaluate trained checkpoints of one variant on cached target scenarios."""
    direction = cached['direction']
    out_dir = Path(vcfg['output_dir'])
    sc_out = out_dir / 'scenarios' / direction
    sc_out.mkdir(parents=True, exist_ok=True)
    models = []
    for seed in seeds:
        ckpt = torch.load(out_dir / direction / f'seed_{seed}' / 'checkpoint.pt', map_location='cpu', weights_only=True)
        settings = ckpt['config']['model']
        m = BinaryCNN1D(ckpt['in_channels'], settings['hidden_features'], settings['dropout'])
        m.load_state_dict(ckpt['model_state'])
        models.append((seed, m.to(device)))

    frames = {seed: [] for seed, _ in models}
    for row, onset, cohort, pb, pl, pm in cached['sc_items']:
        x = F.assemble(pb, pl, cached['scaler'], vcfg)
        for seed, model in models:
            p = pm[['right_sample_index']].assign(p_fault=predict_proba(model, x, device))
            merged = cohort.merge(p, on='right_sample_index', how='left')
            frames[seed].append(merged.assign(
                piece=row.piece,
                scenario=row.scenario,
                decided=merged.p_fault.notna(),
                time_since_start=merged.center_time,
                onset_since_start=np.nan if onset is None else onset,
            ))

    all_frames = []
    for seed, parts in frames.items():
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(sc_out / f'seed_{seed}.csv.gz', index=False)
        df['pred'] = (df.decided & (df.p_fault >= 0.5)).astype(int)
        all_frames.append(df.assign(direction=direction, seed=seed))
    return pd.concat(all_frames, ignore_index=True)


def summarize_event_metrics(ev: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event-level metrics (original and pooled early_le_2s) cleanly."""
    if ev.empty:
        return pd.DataFrame()
    rows = []
    early_set = set(CMP.EARLY)
    for (model, direction), g_all in ev.groupby(['model', 'direction'], sort=False):
        for sc_name, mask in (
            ('original', g_all.scenario == 'original'),
            ('early_le_2s', g_all.scenario.isin(early_set)),
        ):
            g = g_all.loc[mask]
            if g.empty:
                continue
            faults = g[g.detected.notna()]
            dec_pre = g[g.has_before]
            clean_ok = faults[faults.clean_detected.fillna(False).astype(bool)]
            rows.append(dict(
                model=model,
                direction=direction,
                scenario=sc_name,
                n_fault_trials=len(faults),
                n_trials=len(g),
                detected=float(faults.detected.mean()) if len(faults) else np.nan,
                clean_detected=float(faults.clean_detected.mean()) if len(faults) else np.nan,
                straddled_false_alarm=float(faults.straddled_false_alarm.mean()) if len(faults) else np.nan,
                pre_onset_fa_decided=float(dec_pre.false_alarm.mean()) if len(dec_pre) else np.nan,
                median_delay_s=float(faults.confirmation_delay_s.median()) if len(faults) else np.nan,
                median_clean_delay_s=float(clean_ok.confirmation_delay_s.median()) if len(clean_ok) else np.nan,
            ))
    return pd.DataFrame(rows)


def run_ablation(
    base_cfg: dict,
    variants: Sequence[AblationVariant],
    directions: Sequence[str],
    seeds: Sequence[int],
    output_dir: Path,
    scenario_file: Optional[Path] = None,
    skip_scenarios: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train and evaluate all requested ablation variants, returning (window_summary, event_summary)."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(base_cfg['train'].get('device', 'auto'))

    pieces = None
    if not skip_scenarios and scenario_file is not None and Path(scenario_file).is_file():
        pieces = pd.read_csv(scenario_file)

    cached_by_dir = {}
    for source in directions:
        t0 = time.perf_counter()
        print(f'[ablation] Extracting shared raw MELD features for source={source}...', flush=True)
        cached_by_dir[source] = _extract_direction_raw(base_cfg, source, pieces)
        print(f'[ablation] Ready source={source} in {time.perf_counter() - t0:.1f}s', flush=True)

    scenario_frames: List[pd.DataFrame] = []
    orig_rows: List[pd.DataFrame] = []

    for variant in variants:
        v_out = output_dir / variant.name
        vcfg = variant_config(base_cfg, variant, v_out)
        print(
            f'\n[ablation] Variant={variant.name} components={list(variant.components)} '
            f'fd={variant.feature_dropout} drop_lag={variant.drop_lag}',
            flush=True,
        )
        for source in directions:
            cached = cached_by_dir[source]
            xs = F.assemble(cached['sb'], cached['sl'], cached['scaler'], vcfg)
            xt = F.assemble(cached['tb'], cached['tl'], cached['scaler'], vcfg)
            data = (xs, cached['sm'], xt, cached['tm'], cached['bank'], cached['scaler'])
            for seed in seeds:
                T.train_seed(vcfg, data, cached['direction'], seed, device)
            if pieces is not None:
                sc_df = _score_scenarios_cached(vcfg, cached, seeds, device)
                scenario_frames.append(sc_df.assign(model=variant.name))
        T.summarize(vcfg)
        s_df = pd.read_csv(v_out / 'summary.csv')
        orig_rows.append(s_df.assign(variant=variant.name))

    orig_summary = pd.concat(orig_rows, ignore_index=True)
    orig_summary.to_csv(output_dir / 'ablation_original_summary.csv', index=False)

    if scenario_frames:
        all_w = pd.concat(scenario_frames, ignore_index=True)
        win_per_seed = CMP.window_metrics(all_w)
        win_summary = CMP.summarize_windows(win_per_seed).round(4).reset_index()
        ev = CMP.events(all_w)
        ev_summary = summarize_event_metrics(ev).round(4)
        win_summary.to_csv(output_dir / 'ablation_window_summary.csv', index=False)
        ev_summary.to_csv(output_dir / 'ablation_event_summary.csv', index=False)
    else:
        win_summary = orig_summary
        ev_summary = pd.DataFrame()

    print(f'[ablation] Complete. Outputs saved under {output_dir}', flush=True)
    return win_summary, ev_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None, help='path to MELD-CNN config.yaml')
    parser.add_argument(
        '--variants',
        nargs='+',
        default=[v.name for v in ABLATION_VARIANTS],
        choices=list(VARIANT_MAP),
        help='ablation variants to run (default: all 9 Arm B variants)',
    )
    parser.add_argument('--directions', nargs='+', default=['L', 'M'], choices=['L', 'M'])
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--data-dir', type=Path, default=None)
    parser.add_argument('--onset-dir', type=Path, default=None)
    parser.add_argument('--scenario-file', type=Path, default=None)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=MAIN_DETECTION.parent / 'outputs' / 'ablation',
    )
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default=None)
    parser.add_argument('--skip-scenarios', action='store_true', help='evaluate original recordings only')
    args = parser.parse_args()

    cfg = T.load_config() if args.config is None else T.load_config(args.config)
    if args.device is not None:
        cfg['train']['device'] = args.device
    for key in ('data_dir', 'onset_dir', 'scenario_file'):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = str(val.expanduser().resolve())
    seeds = args.seeds if args.seeds is not None else list(cfg['seeds'])
    selected = [VARIANT_MAP[name] for name in args.variants]
    run_ablation(
        cfg,
        selected,
        args.directions,
        seeds,
        args.output_dir,
        scenario_file=Path(cfg['scenario_file']),
        skip_scenarios=args.skip_scenarios,
    )


if __name__ == '__main__':
    main()
