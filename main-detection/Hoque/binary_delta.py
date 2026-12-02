"""Binary CNN adapted from Hoque's E3b, with raw or delta input.

Delta subtracts the per-channel reference from the first 3 s of each piece.
With --raw-from-start, Raw uses every complete window. The original Raw
comparison uses the same start time as Delta. Training excludes F4 and
windows whose centres are within 0.5 s of the onset.

Run: python binary_delta.py [--input {delta,raw}] [--raw-from-start] [--evaluate-only]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from repo_cnn import CNN, SIGNALS, WIN, fit, predict_proba

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / 'data' / 'CSV_Files'
RUN_DIR = HERE.parent / 'outputs' / 'mmd_no_warmup'
ONSETS = HERE.parents[1] / 'outputs/mmd_onset/gpvs_13ch_no_warmup/onsets'
SCENARIOS = RUN_DIR / 'scenarios.csv'
OUT = RUN_DIR / 'Hoque/binary_delta'
WARMUP, BASE_LEN, GUARD, COHORT_START = 0.0, 3.0, 0.5, 0.0
RECORDINGS, SEEDS = [0, 1, 2, 3, 5, 6, 7], [0, 1, 2, 3, 4]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def read_onsets(folder):
    """Recording -> estimated boundary (original file time, column Time); F0/F4 files are empty."""
    out = {}
    for path in sorted(Path(folder).glob('*.csv')):
        time = pd.read_csv(path).Time
        if len(time):
            out[path.stem] = float(time.iloc[0])
    return out


def read(name, raw_dir=RAW):
    d = pd.read_csv(raw_dir / f'{name}.csv')
    return d.Time.to_numpy(), d[SIGNALS].to_numpy(np.float32)


def waveform_windows(times, values, crop_start=0.0, *, crop_end=None):
    """Return raw non-overlapping windows and their positions relative to the crop."""
    keep = times >= crop_start
    if crop_end is not None:
        keep &= times < crop_end
    t, v = times[keep] - times[keep][0], values[keep]
    starts = np.arange(0, len(t) - WIN + 1, WIN)
    center = t[starts + WIN // 2]
    sel = center >= COHORT_START
    starts, center = starts[sel], center[sel]
    x = v[starts[:, None] + np.arange(WIN)].transpose(0, 2, 1)       # [n, 13, 200]
    return x, starts, center


def reference_rows(center):
    return (center >= WARMUP) & (center < WARMUP + BASE_LEN)


def windows(times, values, crop_start=0.0, onset=None, *, crop_end=None,
            input_kind='delta', raw_from_start=False):
    """Return waveform inputs and shared window labels."""
    x, starts, center = waveform_windows(times, values, crop_start, crop_end=crop_end)
    if input_kind == 'delta':
        base_rows = reference_rows(center)
        x = x - x[base_rows].mean(axis=(0, 2), keepdims=True)
    label = np.zeros(len(center), dtype=int) if onset is None else (center >= onset).astype(int)
    near = np.zeros(len(center), dtype=bool) if onset is None else np.abs(center - onset) < GUARD
    start = COHORT_START if input_kind == 'raw' and raw_from_start else WARMUP + BASE_LEN
    meta = pd.DataFrame(dict(right_sample_index=starts + WIN - 1, center_time=center, label=label, near_onset=near,
                             decided=center >= start))
    return x.astype(np.float32), meta


def metrics(y, p, prob):
    from sklearn.metrics import roc_auc_score
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    f1, f1n = 2 * tp / max(2 * tp + fp + fn, 1), 2 * tn / max(2 * tn + fp + fn, 1)
    return dict(f1=f1, macro_f1=(f1 + f1n) / 2, recall=tp / max(tp + fn, 1), false_alarm_rate=fp / max(fp + tn, 1),
                auroc=float(roc_auc_score(y, prob)), tp=tp, fp=fp, fn=fn, tn=tn)


def source_training_data(mode, onset, raw_dir=RAW, *, input_kind='delta', raw_from_start=False):
    xs, metadata = [], []
    for fault in RECORDINGS:
        name = f'F{fault}{mode}'
        times, values = read(name, raw_dir)
        fault_onset = None if fault == 0 else float(onset[name]) - times[0]
        x, meta = windows(times, values, onset=fault_onset,
                          input_kind=input_kind, raw_from_start=raw_from_start)
        keep = meta.decided.to_numpy() & ~meta.near_onset.to_numpy()
        xs.append(x[keep])
        metadata.append(meta.loc[keep].assign(recording=name))
    return np.concatenate(xs), pd.concat(metadata, ignore_index=True)


def train_direction(output, direction, source_data, target_data, options):
    xs, ms = source_data
    xt, mt = target_data
    models, rows = [], []
    for seed in SEEDS:
        model, mu, sd, classes = fit(xs, ms.label.to_numpy(), seed, DEVICE)
        assert list(classes) == [0, 1]
        prob = predict_proba(model, mu, sd, xt, DEVICE)[:, 1]
        out = output / direction / f'seed_{seed}'
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model_state={k: v.cpu() for k, v in model.state_dict().items()},
                        mean=torch.from_numpy(mu), std=torch.from_numpy(sd), classes=classes.tolist(),
                        direction=direction, seed=seed, **options), out / 'checkpoint.pt')
        mt.assign(p_fault=prob, predicted=(prob >= .5).astype(int)).to_csv(out / 'predictions.csv', index=False)
        r = dict(direction=direction, seed=seed, n_train=len(xs), n_test=len(xt),
                 **metrics(mt.label.to_numpy(), (prob >= .5).astype(int), prob))
        (out / 'metrics.json').write_text(json.dumps(r, indent=1))
        rows.append(r)
        models.append((seed, model, mu, sd))
        print(f'{direction} seed={seed} F1={r["f1"]:.4f} recall={r["recall"]:.4f} false_alarm={r["false_alarm_rate"]:.4f}',
              flush=True)
    return models, rows


def load_models(output, direction, options):
    paths = sorted((output / direction).glob('seed_*/checkpoint.pt'))
    if not paths:
        raise FileNotFoundError(f'No checkpoints in {output / direction}. Train this variant first.')
    models = []
    for path in paths:
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        if bundle['direction'] != direction or any(bundle[k] != v for k, v in options.items()):
            raise ValueError(f'Checkpoint settings do not match the evaluation in {path}')
        model = CNN(len(SIGNALS), len(bundle['classes'])).to(DEVICE)
        model.load_state_dict(bundle['model_state'])
        model.eval()
        models.append((bundle['seed'], model, bundle['mean'].numpy(), bundle['std'].numpy()))
    return models


def score_scenarios(output, direction, pieces, models, options):
    frames = {seed: [] for seed, *_ in models}
    cache = {}
    for row in pieces.itertuples():
        if row.recording not in cache:
            cache[row.recording] = read(row.recording)
        onset = None if np.isnan(row.onset_in_crop) else row.onset_in_crop
        end = getattr(row, 'crop_end', np.nan)
        x, meta = windows(*cache[row.recording], crop_start=row.crop_start, onset=onset,
                          crop_end=None if np.isnan(end) else end, **options)
        for seed, model, mu, sd in models:
            prob = predict_proba(model, mu, sd, x, DEVICE)[:, 1]
            frames[seed].append(meta.assign(
                recording=row.recording, piece=row.piece, scenario=row.scenario,
                p_fault=np.where(meta.decided, prob, np.nan),
                time_since_start=meta.center_time - WARMUP,
                onset_since_start=np.nan if onset is None else onset - WARMUP))
    sc = output / 'scenarios' / direction
    sc.mkdir(parents=True, exist_ok=True)
    for seed, parts in frames.items():
        pd.concat(parts, ignore_index=True).to_csv(sc / f'seed_{seed}.csv.gz', index=False)
    print(f'{direction}: {len(models)} seeds, {len(pieces)} pieces', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', choices=('delta', 'raw'), default='delta')
    parser.add_argument('--raw-from-start', action='store_true', help='train and score Raw from the first complete window')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--scenario-file', type=Path, default=SCENARIOS)
    parser.add_argument('--evaluate-only', action='store_true', help='Score the scenarios with saved checkpoints')
    args = parser.parse_args()
    input_kind = args.input
    if args.raw_from_start and input_kind != 'raw':
        parser.error('--raw-from-start requires --input raw')
    default_output = OUT.with_name(f'binary_{input_kind}' + ('_from_start' if args.raw_from_start else ''))
    output = args.output_dir or default_output
    options = dict(input_kind=input_kind, raw_from_start=args.raw_from_start)
    print(f'Hoque ({input_kind.title()}), {DEVICE}, {torch.get_num_threads()} PyTorch threads', flush=True)
    pieces = pd.read_csv(args.scenario_file)
    if not args.evaluate_only:
        onset = read_onsets(ONSETS)
        data = {mode: source_training_data(mode, onset, **options) for mode in 'LM'}
    rows = []
    for source, target in (('L', 'M'), ('M', 'L')):
        direction = f'{source}_to_{target}'
        if args.evaluate_only:
            models = load_models(output, direction, options)
        else:
            models, metrics_rows = train_direction(output, direction, data[source], data[target], options)
            rows.extend(metrics_rows)
        score_scenarios(output, direction, pieces[pieces['mode'] == target], models, options)
    if args.evaluate_only:
        return
    frame = pd.DataFrame(rows)
    summary = frame.groupby('direction')[['f1', 'macro_f1', 'recall', 'false_alarm_rate', 'auroc']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.round(4).to_csv(output / 'summary.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
