"""Train MELD-CNN (binary normal/fault) cross-mode: fit on one mode, test on the original recordings of the other.

Run: python train.py [--directions L M] [--seeds 0 1 2 3 4] [--output-dir DIR]
Writes <output_dir>/<L_to_M|M_to_L>/seed_<k>/{checkpoint.pt, history.csv, predictions.csv, metrics.json}
and <output_dir>/summary.csv. Target data never touch fitting, scaling or checkpoint choice (fixed last epoch).
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from tqdm import tqdm

import features as F
from model import BinaryCNN1D, feature_dropout, predict_proba, resolve_device

HERE = Path(__file__).resolve().parent


def load_config(path=HERE / 'config.yaml'):
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ('data_dir', 'onset_dir', 'scenario_file', 'output_dir'):
        cfg[key] = str((Path(path).parent / cfg[key]).resolve())
    return cfg


def other(mode):
    return 'M' if mode == 'L' else 'L'


def read_onsets(folder):
    """Recording -> estimated boundary (original file time, column Time) from an mmd_onset onsets/ folder.
    Recordings without a boundary (F0, F4) have an empty file and are left out."""
    out = {}
    for path in sorted(Path(folder).glob('*.csv')):
        time = pd.read_csv(path).Time
        if len(time):
            out[path.stem] = float(time.iloc[0])
    return out


def build_inputs(recs, bank, scaler, cfg, onsets):
    """Scaled inputs and metadata for a list of recordings (scaler=None returns raw parts)."""
    parts = []
    with tqdm(recs, desc=f'{recs[0].name[-1]} features', unit='recording',
              file=sys.stdout, dynamic_ncols=True, mininterval=1.) as progress:
        for rec in progress:
            progress.set_postfix(recording=rec.name)
            parts.append(F.raw_sequences(rec, bank, cfg, onsets.get(rec.name)))
    base, lag = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    meta = pd.concat([p[2] for p in parts], ignore_index=True)
    return base, lag, meta


def prepare_direction(cfg, source):
    folder = Path(cfg['data_dir'])
    onset_table = read_onsets(cfg['onset_dir'])
    names = {m: [f'F{f}{m}' for f in cfg['recordings']] for m in (source, other(source))}
    onsets = {n: float(onset_table[n]) for m in names for n in names[m] if not n.startswith('F0')}
    all_names = [n for m in names for n in names[m]]
    recs = {n: F.read_recording(folder / f'{n}.csv', cfg)
            for n in tqdm(all_names, desc='Reading CSVs', unit='recording', file=sys.stdout,
                          dynamic_ncols=True, mininterval=1.)}
    print(f'Calibrating source F0{source} reference bank (CPU)...', flush=True)
    bank = F.fit_bank(recs[f'F0{source}'], cfg)  # source F0 only
    print('Reference bank ready.', flush=True)
    sb, sl, sm = build_inputs([recs[n] for n in names[source]], bank, None, cfg, onsets)
    keep = ~sm.near_onset.to_numpy()
    sb, sl, sm = sb[keep], sl[keep], sm.loc[keep].reset_index(drop=True)
    scaler = F.fit_scaler(sb, sl, cfg)  # source train only
    tb, tl, tm = build_inputs([recs[n] for n in names[other(source)]], bank, None, cfg, onsets)
    keep = ~tm.near_onset.to_numpy()
    if F.selected_score_kind(cfg) == 'zero_pattern':
        xs = F.assemble(sb, sl, scaler, cfg, rng=np.random.default_rng(10_000))
        xt = F.assemble(tb[keep], tl[keep], scaler, cfg, rng=np.random.default_rng(20_000))
    else:
        xs = F.assemble(sb, sl, scaler, cfg)
        xt = F.assemble(tb[keep], tl[keep], scaler, cfg)
    return xs, sm, xt, tm.loc[keep].reset_index(drop=True), bank, scaler


def binary_metrics(y, p, prob):
    from sklearn.metrics import average_precision_score, roc_auc_score
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    f1n = 2 * tn / max(2 * tn + fp + fn, 1)
    both_classes = 0 < y.sum() < len(y)
    return dict(f1=f1, macro_f1=(f1 + f1n) / 2, accuracy=(tp + tn) / max(len(y), 1),
                precision=tp / max(tp + fp, 1), precision_normal=tn / max(tn + fn, 1),
                recall=tp / max(tp + fn, 1), false_alarm_rate=fp / max(fp + tn, 1),
                auroc=float(roc_auc_score(y, prob)) if both_classes else float('nan'),
                auprc=float(average_precision_score(y, prob)) if both_classes else float('nan'),
                tp=tp, fp=fp, fn=fn, tn=tn)


def train_seed(cfg, data, direction, seed, device):
    out = Path(cfg['output_dir']) / direction / f'seed_{seed}'
    if (out / 'checkpoint.pt').exists():
        print(f'{direction} seed={seed}: exists, skipped', flush=True)
        return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    xs, ms, xt, mt, bank, scaler = data
    y = (ms.label.to_numpy() > 0).astype(np.int64)
    counts = np.bincount(y, minlength=2)
    if (counts == 0).any():
        raise ValueError(f'{direction}: training set requires both normal and fault classes (counts={counts.tolist()})')
    weights = torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=device)
    x, yt = torch.as_tensor(xs, device=device), torch.as_tensor(y, device=device)
    tr = cfg['train']
    components = F.selected_components(cfg)
    group_sizes = F.channel_group_sizes(cfg)
    drop_lag = bool(tr.get('drop_lag_in_feature_dropout', False))
    drop_group_sizes, trailing_channels = F.dropout_layout(cfg, drop_lag=drop_lag)
    model = BinaryCNN1D(x.shape[1], cfg['model']['hidden_features'], cfg['model']['dropout']).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr['lr'], weight_decay=tr['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, tr['epochs'], eta_min=tr['lr'] * .05)
    history, t0 = [], time.time()
    print(f'{direction} seed={seed}: training on {device}, {len(x)} samples, {x.shape[1]}ch '
          f'{list(components)}, {tr["epochs"]} epochs', flush=True)
    for epoch in range(1, tr['epochs'] + 1):
        model.train()
        order = torch.randperm(len(x), device=device)
        total_loss, total_weight = 0.0, 0.0
        with tqdm(range(0, len(x), tr['batch_size']),
                  desc=f'{direction} seed={seed} epoch {epoch}/{tr["epochs"]}',
                  unit='batch', file=sys.stdout, dynamic_ncols=True, mininterval=1.) as progress:
            for lo in progress:
                idx = order[lo:lo + tr['batch_size']]
                yb = yt[idx]
                optimizer.zero_grad(set_to_none=True)
                dropped = feature_dropout(
                    x[idx], tr['feature_dropout'], drop_group_sizes, len(F.VARIABLES), trailing_channels
                )
                loss = criterion(model(dropped), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), tr['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                batch_weight = float(weights[yb].sum().item())
                total_loss += float(loss.detach().item()) * batch_weight
                total_weight += batch_weight
                progress.set_postfix(loss=f'{total_loss / total_weight:.5f}',
                                     lr=f'{optimizer.param_groups[0]["lr"]:.2e}', refresh=False)
        history.append(dict(epoch=epoch, loss=total_loss / total_weight, lr=optimizer.param_groups[0]['lr']))
        scheduler.step()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
    torch.save(dict(config=cfg, bank=bank, scaler=scaler, in_channels=int(x.shape[1]),
                    components=list(components), group_sizes=list(group_sizes),
                    drop_lag_in_feature_dropout=drop_lag,
                    direction=direction, seed=seed,
                    model_state={k: v.cpu() for k, v in model.state_dict().items()}), out / 'checkpoint.pt')
    print(f'{direction} seed={seed}: evaluating {len(xt)} target samples...', flush=True)
    prob = predict_proba(model, xt, device)
    pred = mt.assign(p_fault=prob, predicted=(prob >= .5).astype(int), true=(mt.label > 0).astype(int))
    pred.to_csv(out / 'predictions.csv', index=False)
    metrics = binary_metrics(pred.true.to_numpy(), pred.predicted.to_numpy(), prob)
    (out / 'metrics.json').write_text(json.dumps(dict(direction=direction, seed=seed, n_train=len(x),
                                                      n_test=len(xt), **metrics), indent=1))
    print(f'{direction} seed={seed} F1={metrics["f1"]:.4f} recall={metrics["recall"]:.4f} '
          f'false_alarm={metrics["false_alarm_rate"]:.4f} ({time.time() - t0:.0f}s)', flush=True)


def summarize(cfg):
    rows = [json.loads(p.read_text()) for p in sorted(Path(cfg['output_dir']).glob('*_to_*/seed_*/metrics.json'))]
    frame = pd.DataFrame(rows)
    # Existing checkpoints may have metrics.json without normal-class precision or auprc.
    frame['precision_normal'] = frame.tn / (frame.tn + frame.fn).clip(lower=1)
    if 'auprc' not in frame.columns:
        frame['auprc'] = float('nan')
    summary = frame.groupby('direction')[['f1', 'macro_f1', 'recall', 'precision', 'precision_normal',
                                          'false_alarm_rate', 'auroc', 'auprc']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.round(4).to_csv(Path(cfg['output_dir']) / 'summary.csv')
    display_columns = {'f1_mean': 'F1 mean', 'macro_f1_mean': 'macro F1 mean',
                       'recall_mean': 'recall mean', 'precision_mean': 'precision mean',
                       'precision_normal_mean': 'precision normal mean'}
    print(summary[list(display_columns)].rename(columns=display_columns).to_string(
        float_format=lambda value: f'{value:.4f}'), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=None, help='path to config.yaml')
    ap.add_argument('--directions', nargs='+', default=['L', 'M'], choices=['L', 'M'], help='source modes')
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--data-dir', type=Path)
    ap.add_argument('--onset-dir', type=Path)
    ap.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default=None, help='override train.device')
    ap.add_argument('--components', nargs='+', choices=list(F.COMPONENTS), default=None,
                    help='subset of score components to include (default from config.yaml: gaussian energy lag)')
    ap.add_argument('--score-kind', choices=list(F.SCORE_KINDS), default=None,
                    help='discrepancy score statistic: meld (default), simple_diff, or zero_pattern')
    ap.add_argument('--feature-dropout', type=float, default=None,
                    help='override train.feature_dropout in [0, 1) (use 0 to disable)')
    ap.add_argument('--drop-lag', action='store_true', default=None,
                    help='also drop lag channels during feature_dropout (default: drop adjacent G/E only)')
    ap.add_argument('--warmup-seconds', type=float, default=None,
                    help='override warmup_seconds (default from config.yaml: 0.025)')
    args = ap.parse_args()
    cfg = load_config() if args.config is None else load_config(args.config)
    if args.device is not None:
        cfg['train']['device'] = args.device
    if args.components is not None:
        cfg['features']['components'] = list(F.selected_components({'features': {'components': args.components}}))
    else:
        cfg['features']['components'] = list(F.selected_components(cfg))
    if args.score_kind is not None:
        cfg['features']['score_kind'] = args.score_kind
    else:
        cfg['features']['score_kind'] = F.selected_score_kind(cfg)
    if args.feature_dropout is not None:
        if not 0.0 <= args.feature_dropout < 1.0:
            ap.error('--feature-dropout must lie in [0, 1)')
        cfg['train']['feature_dropout'] = float(args.feature_dropout)
    if args.drop_lag:
        cfg['train']['drop_lag_in_feature_dropout'] = True
    if args.warmup_seconds is not None:
        if not np.isfinite(args.warmup_seconds) or args.warmup_seconds < 0.0:
            ap.error('--warmup-seconds must be a finite number >= 0')
        cfg['warmup_seconds'] = float(args.warmup_seconds)
    for key in ('output_dir', 'data_dir', 'onset_dir'):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = str(value.expanduser().resolve())
    needed = [f'F{fault}{mode}' for mode in ('L', 'M') for fault in cfg['recordings'] if fault != 0]
    onset_table = read_onsets(cfg['onset_dir'])
    missing = [name for name in needed if name not in onset_table]
    if missing:
        ap.error(f'Missing confirmed onsets for {", ".join(missing)} in {cfg["onset_dir"]}. '
                 'Run python -m mmd_onset.run or select --onset-dir.')
    print(f'Output: {cfg["output_dir"]}', flush=True)
    device = resolve_device(cfg['train'].get('device', 'auto'))
    for source in args.directions:
        direction = f'{source}_to_{other(source)}'
        print(f'{direction}: preparing data and MMD/Energy features (CPU)...', flush=True)
        t0 = time.time()
        data = prepare_direction(cfg, source)
        print(f'{direction}: train {data[0].shape} test {data[2].shape} ({time.time() - t0:.0f}s, {device})', flush=True)
        for seed in args.seeds or cfg['seeds']:
            train_seed(cfg, data, direction, seed, device)
    summarize(cfg)


if __name__ == '__main__':
    main()
