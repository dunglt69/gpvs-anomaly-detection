"""Score the shared target-side pieces with every trained MELD-CNN seed.

The cohort contains every complete 200-sample window from the crop start.
Windows with fewer than 32 descriptors are written with decided = False and p_fault = NaN.
Run: python scenarios.py [--output-dir DIR] [--scenario-file CSV]
"""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import features as F
from model import BinaryCNN1D, predict_proba, resolve_device
from train import HERE, load_config, other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None, help='path to config.yaml')
    parser.add_argument('--directions', nargs='+', default=['L', 'M'], choices=['L', 'M'], help='source modes')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--scenario-file', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default=None, help='override train.device')
    args = parser.parse_args()
    cfg = load_config() if args.config is None else load_config(args.config)
    if args.device is not None:
        cfg['train']['device'] = args.device
    if args.data_dir is not None:
        cfg['data_dir'] = str(args.data_dir.expanduser().resolve())
    device = resolve_device(cfg['train'].get('device', 'auto'))
    output = (args.output_dir or Path(cfg['output_dir'])).expanduser().resolve()
    scenario_file = args.scenario_file or Path(cfg['scenario_file'])
    if not scenario_file.is_file():
        parser.error(f'Scenario file not found: {scenario_file}. '
                     'Run python main-detection/make_scenarios.py first, or select --scenario-file.')
    if not any(output.glob('*_to_*/seed_*/checkpoint.pt')):
        parser.error(f'No checkpoints found in {output}. Train MELD-CNN first or select --output-dir.')
    print(f'Scenario predictions: {output / "scenarios"}', flush=True)
    pieces = pd.read_csv(scenario_file)
    for source in args.directions:
        direction = f'{source}_to_{other(source)}'
        paths = sorted((output / direction).glob('seed_*/checkpoint.pt'))
        if not paths:
            continue
        bundles = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
        bank, scaler = bundles[0]['bank'], bundles[0]['scaler']  # source-only and identical across seeds
        eval_cfg = deepcopy(bundles[0]['config'])
        eval_cfg['data_dir'] = cfg['data_dir']
        eval_cfg['train']['device'] = cfg['train'].get('device', 'auto')
        expected_components = F.selected_components(eval_cfg)
        expected_score_kind = F.selected_score_kind(eval_cfg)
        cohort_cfg = dict(eval_cfg, start_seconds=0.0)
        cohort_start = cohort_cfg['start_seconds']
        models = []
        for b in bundles:
            assert b['bank'] == bank and b['scaler'] == scaler
            assert b['in_channels'] == bundles[0]['in_channels']
            assert F.selected_components(b['config']) == expected_components
            assert F.selected_score_kind(b['config']) == expected_score_kind
            assert b['config']['warmup_seconds'] == eval_cfg['warmup_seconds']
            settings = b['config']['model']
            m = BinaryCNN1D(b['in_channels'], settings['hidden_features'], settings['dropout'])
            m.load_state_dict(b['model_state'])
            models.append((b['seed'], m.to(device)))
        frames = {seed: [] for seed, _ in models}
        recs = {}
        for row in pieces[pieces['mode'] == other(source)].itertuples():
            if row.recording not in recs:
                recs[row.recording] = F.read_recording(Path(eval_cfg['data_dir']) / f'{row.recording}.csv', eval_cfg)
            end = getattr(row, 'crop_end', np.nan)
            piece = F.crop(recs[row.recording], row.crop_start, None if np.isnan(end) else end)
            onset = None if np.isnan(row.onset_in_crop) else row.onset_in_crop
            cohort = F.window_metadata(piece, cohort_cfg, onset)
            base, lag, meta = F.raw_sequences(piece, bank, eval_cfg)  # label-free
            is_zero = expected_score_kind == 'zero_pattern'
            x_shared = None if is_zero else F.assemble(base, lag, scaler, eval_cfg)
            for seed, model in models:
                if is_zero:
                    x = F.assemble(
                        base, lag, scaler, eval_cfg,
                        rng=np.random.default_rng(30_000 + int(seed) * 1000 + int(row.piece)),
                    )
                else:
                    x = x_shared
                p = meta[['right_sample_index']].assign(p_fault=predict_proba(model, x, device))
                f = cohort.merge(p, on='right_sample_index', how='left')
                frames[seed].append(f.assign(piece=row.piece, scenario=row.scenario, decided=f.p_fault.notna(),
                                             time_since_start=f.center_time - cohort_start,
                                             onset_since_start=np.nan if onset is None else onset - cohort_start))
        out = output / 'scenarios' / direction
        out.mkdir(parents=True, exist_ok=True)
        for seed, parts in frames.items():
            pd.concat(parts, ignore_index=True).to_csv(out / f'seed_{seed}.csv.gz', index=False)
        print(f'{direction}: {len(frames)} seeds, {sum(len(p) for p in parts)} windows per seed', flush=True)


if __name__ == '__main__':
    main()
