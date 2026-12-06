"""Compare MELD-CNN, Hoque (Delta), and Hoque (Raw) on the shared scenarios.

Window metrics exclude windows whose centres are within 0.5 s of the onset and
are evaluated strictly over decided windows (never treating undecided windows
as normal predictions), while exporting `decision_coverage` explicitly.
Event metrics require runs of three contiguous fault predictions (reset across
sample-index gaps), ignore confirmations belonging to a pre-onset false alarm
that stays latched across onset while accepting a new post-onset confirmation
after reset, report `clean_detected` alongside `detected`, and measure
confirmation delay to the third confirming window (plus `first_flag_delay_s`
to the first window in the confirming run) from the later of onset and crop start.
Run: python compare.py [--run-dir DIR]  ->  <run_dir>/comparison/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from make_scenarios import FAULT_CROPS

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parent / 'outputs'
MODELS = {
    'MELD-CNN': RUN_DIR / 'MELD-CNN/scenarios',
    'Hoque (Delta)': RUN_DIR / 'Hoque-Delta/scenarios',
    'Hoque (Raw)': RUN_DIR / 'Hoque-Raw/scenarios',
}
OUTPUT = RUN_DIR / 'comparison'
K = 3
WINDOW_STRIDE = 200
EARLY = tuple(FAULT_CROPS)
WINDOW_METRIC_COLS = [
    'f1',
    'macro_f1',
    'precision',
    'precision_normal',
    'recall',
    'false_alarm',
    'decision_coverage',
    'auroc',
    'auprc',
]


def model_paths(run_dir):
    run_dir = Path(run_dir)
    paths = {name: run_dir / path.relative_to(RUN_DIR) for name, path in MODELS.items()}
    # Keep explicit comparisons of previously saved experiment folders working.
    legacy = {'MELD-CNN': ['MELD-CNN/scenarios', 'E1/scenarios'],
              'Hoque (Delta)': ['Hoque/binary_delta/scenarios'],
              'Hoque (Raw)': ['Hoque/binary_raw/scenarios']}
    for model, candidates in legacy.items():
        if not paths[model].is_dir():
            for candidate in candidates:
                if (run_dir / candidate).is_dir():
                    paths[model] = run_dir / candidate
                    break
    return paths


def load(models=None):
    models = model_paths(RUN_DIR) if models is None else models
    frames = []
    for model, root in models.items():
        paths = sorted(root.glob('*/seed_*.csv.gz'))
        if not paths:
            raise FileNotFoundError(f'{model}: no scenario predictions in {root}. See main-detection/README.md.')
        for path in paths:
            f = pd.read_csv(path, usecols=['piece', 'scenario', 'recording', 'right_sample_index', 'time_since_start',
                                           'onset_since_start', 'label', 'near_onset', 'decided', 'p_fault'])
            frames.append(f.assign(model=model, direction=path.parent.name, seed=int(path.stem.split('_')[1].split('.')[0])))
    w = pd.concat(frames, ignore_index=True)
    w['pred'] = (w.decided & (w.p_fault >= .5)).astype(int)
    runs = w[['model', 'direction', 'seed']].drop_duplicates()
    coverage = runs.groupby(['direction', 'seed']).model.nunique()
    if not coverage.eq(len(models)).all():
        raise ValueError('Scenario predictions must cover the same directions and seeds for all models.')
    # Compare the same windows, labels, and onset exclusions for every model.
    keys = ['direction', 'piece', 'right_sample_index']
    ref = None
    for (model, seed), g in w.groupby(['model', 'seed']):
        cohort = g[keys + ['label', 'near_onset']].sort_values(keys).reset_index(drop=True)
        if ref is None:
            ref = cohort
        pd.testing.assert_frame_equal(cohort, ref, check_dtype=False)
    return w.sort_values(['model', 'direction', 'seed', 'piece', 'right_sample_index']).reset_index(drop=True)


def confirmations(mask, right_indices, k=K, stride=WINDOW_STRIDE):
    """Indices of the k-th confirming windows, resetting runs across sample-index gaps."""
    mask = np.asarray(mask, dtype=bool)
    right = np.asarray(right_indices, dtype=np.int64)
    if k <= 0:
        raise ValueError('k must be positive.')
    if len(mask) < k:
        return np.empty(0, dtype=np.intp)
    confirmed = mask.copy()
    for lag in range(1, k):
        confirmed[lag:] &= mask[:-lag] & (right[lag:] - right[:-lag] == lag * stride)
    confirmed[:k - 1] = False
    return np.flatnonzero(confirmed)


def straddles_pre_onset_alarm(confirm_idx, normal_mask, pred_mask, right_indices, k=K, stride=WINDOW_STRIDE):
    """Return True iff the contiguous pred==True run ending at confirm_idx continues a >=k pre-onset false alarm."""
    normal = np.asarray(normal_mask, dtype=bool)
    pred = np.asarray(pred_mask, dtype=bool)
    right = np.asarray(right_indices, dtype=np.int64)
    idx = int(confirm_idx)
    if idx <= 0 or idx >= len(pred) or not pred[idx]:
        return False
    run_start = idx
    while run_start > 0 and right[run_start] - right[run_start - 1] == stride and pred[run_start - 1]:
        run_start -= 1
    return bool(confirmations(normal[run_start:idx + 1], right[run_start:idx + 1], k=k, stride=stride).size > 0)


def first_valid_fault_alarm(fault_alarms, normal_mask, pred_mask, right_indices, k=K, stride=WINDOW_STRIDE):
    """Return (valid_idx_or_None, first_alarm_straddled), scanning past onset-latched false alarms."""
    if not len(fault_alarms):
        return None, False
    first_idx = int(fault_alarms[0])
    first_straddled = straddles_pre_onset_alarm(first_idx, normal_mask, pred_mask, right_indices, k=k, stride=stride)
    if not first_straddled:
        return first_idx, False
    for idx in fault_alarms[1:]:
        idx_int = int(idx)
        if not straddles_pre_onset_alarm(idx_int, normal_mask, pred_mask, right_indices, k=k, stride=stride):
            return idx_int, True
    return None, True


def events(w):
    rows = []
    for (model, direction, seed, piece), g in w.groupby(['model', 'direction', 'seed', 'piece'], sort=False):
        if not g.right_sample_index.is_monotonic_increasing:
            g = g.sort_values('right_sample_index')
        time = g.time_since_start.to_numpy(dtype=float)
        right = g.right_sample_index.to_numpy(dtype=np.int64)
        decided = g.decided.to_numpy(dtype=bool) & g.p_fault.notna().to_numpy(dtype=bool)
        pred = g.pred.to_numpy(dtype=bool) & decided
        onset = g.onset_since_start.iloc[0]
        healthy = bool(np.isnan(onset))
        ref = 0.0 if healthy else max(float(onset), 0.0)
        normal = np.ones(len(time), dtype=bool) if healthy else (time < ref)
        fault = ~normal
        has_before = bool(confirmations(normal & decided, right).size > 0)
        normal_alarms = confirmations(normal & pred, right)
        false_alarm = bool(normal_alarms.size)
        row = dict(
            model=model,
            direction=direction,
            seed=seed,
            piece=piece,
            scenario=g.scenario.iloc[0],
            recording=g.recording.iloc[0],
            false_alarm=false_alarm,
            has_before=has_before,
        )
        if not healthy:
            fault_alarms = confirmations(fault & pred, right)
            valid_alarm, straddled = first_valid_fault_alarm(fault_alarms, normal, pred, right)
            detected = valid_alarm is not None
            confirm_delay = float(time[valid_alarm] - ref) if detected else np.nan
            first_flag_delay = float(time[valid_alarm - (K - 1)] - ref) if detected else np.nan
            row.update(
                detected=detected,
                straddled_false_alarm=straddled,
                clean_detected=bool(detected and not false_alarm),
                confirmation_delay_s=confirm_delay,
                first_flag_delay_s=first_flag_delay,
            )
        else:
            row.update(
                detected=None,
                straddled_false_alarm=None,
                clean_detected=None,
                confirmation_delay_s=np.nan,
                first_flag_delay_s=np.nan,
            )
        rows.append(row)
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    return ev.astype({
        'detected': 'boolean',
        'straddled_false_alarm': 'boolean',
        'clean_detected': 'boolean',
    })


def window_metrics(w):
    v = w[~w.near_onset]
    rows = []
    for (model, direction, seed, scenario), g in v.groupby(['model', 'direction', 'seed', 'scenario']):
        y = g.label.to_numpy(dtype=np.int64)
        dec = g.decided.to_numpy(dtype=bool) & g.p_fault.notna().to_numpy(dtype=bool)
        prob = g.p_fault.to_numpy(dtype=float)
        p = (dec & (prob >= 0.5)).astype(np.int64)
        y_d, p_d, prob_d = y[dec], p[dec], prob[dec]
        tp = int(((y_d == 1) & (p_d == 1)).sum())
        fp = int(((y_d == 0) & (p_d == 1)).sum())
        fn = int(((y_d == 1) & (p_d == 0)).sum())
        tn = int(((y_d == 0) & (p_d == 0)).sum())
        has_fault = (tp + fn) > 0
        has_normal = (tn + fp) > 0
        both_classes = has_fault and has_normal
        f1 = 2 * tp / max(2 * tp + fp + fn, 1) if has_fault else np.nan
        f1n = 2 * tn / max(2 * tn + fp + fn, 1) if has_normal else np.nan
        rows.append(dict(
            model=model,
            direction=direction,
            seed=seed,
            scenario=scenario,
            f1=f1,
            macro_f1=(f1 + f1n) / 2 if both_classes else np.nan,
            precision=tp / max(tp + fp, 1) if has_fault else np.nan,
            precision_normal=tn / max(tn + fn, 1) if has_normal else np.nan,
            recall=tp / (tp + fn) if has_fault else np.nan,
            false_alarm=fp / (fp + tn) if has_normal else np.nan,
            decision_coverage=float(dec.mean()) if len(dec) else np.nan,
            auroc=float(roc_auc_score(y_d, prob_d)) if both_classes else np.nan,
            auprc=float(average_precision_score(y_d, prob_d)) if both_classes else np.nan,
        ))
    return pd.DataFrame(rows)


def summarize_windows(win, keys=('direction', 'scenario', 'model')):
    """Aggregate per-seed window metrics as mean and std across seeds."""
    summary = win.groupby(list(keys))[WINDOW_METRIC_COLS].agg(['mean', 'std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    return summary


def write_healthy_window_metrics(w, out):
    normal = w.loc[w.scenario.eq('original') & w.label.eq(0)].copy()
    dec = normal.decided.astype(bool) & normal.p_fault.notna()
    normal['decided_valid'] = dec
    normal['decided_fp'] = dec & normal.pred.astype(bool)
    normal = pd.concat([
        normal.assign(scope='all_pre_onset'),
        normal.loc[~normal.near_onset].assign(scope='guard_0.5s'),
    ], ignore_index=True)
    normal['cohort'] = np.where(normal.recording.str.startswith('F0'), 'F0', 'prefault_F1_F2_F3_F5_F6_F7')
    by_seed = normal.groupby(['scope', 'direction', 'model', 'seed', 'cohort', 'recording'], as_index=False).agg(
        healthy_windows=('label', 'size'),
        decided_windows=('decided_valid', 'sum'),
        false_positives=('decided_fp', 'sum'),
    )
    dec_denom = by_seed.decided_windows.where(by_seed.decided_windows > 0)
    by_seed['false_alarm'] = by_seed.false_positives / dec_denom
    by_seed['false_positive_rate'] = by_seed['false_alarm']
    by_seed['decision_coverage'] = by_seed.decided_windows / by_seed.healthy_windows
    by_seed.to_csv(out / 'healthy_fp_by_recording_and_seed.csv', index=False, float_format='%.8f')

    combined = pd.concat([by_seed, by_seed.assign(cohort='all_healthy')], ignore_index=True)
    combined = pd.concat([combined, combined.assign(direction='both')], ignore_index=True)
    keys = ['scope', 'direction', 'model', 'cohort']
    count_columns = ['healthy_windows', 'decided_windows', 'false_positives']
    for file, groups in (
        ('healthy_fp_by_recording.csv', by_seed.groupby([*keys, 'recording'])),
        ('healthy_fp_summary.csv', combined.groupby(keys)),
    ):
        counts = groups[count_columns].sum()
        fpr = counts.false_positives / counts.decided_windows.where(counts.decided_windows > 0)
        counts.assign(
            false_alarm=fpr,
            false_positive_rate=fpr,
            decision_coverage=counts.decided_windows / counts.healthy_windows,
            false_positives_per_seed=counts.false_positives / groups.seed.nunique(),
        ).to_csv(out / file, float_format='%.8f')


def main(run_dir=None):
    if run_dir is None:
        w = load()
        out = OUTPUT
    else:
        run_dir = Path(run_dir).expanduser().resolve()
        w = load(model_paths(run_dir))
        out = run_dir / 'comparison'
    ev = events(w)
    win = window_metrics(w)
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / 'events.csv', index=False)
    win.to_csv(out / 'windows_per_seed.csv', index=False)
    write_healthy_window_metrics(w, out)

    faults = ev[ev.detected.notna()]
    det = faults.groupby(['direction', 'scenario', 'model']).agg(
        detected=('detected', 'mean'),
        clean_detected=('clean_detected', 'mean'),
        straddled_false_alarm=('straddled_false_alarm', 'mean'),
        median_confirmation_delay_s=('confirmation_delay_s', 'median'),
        mean_confirmation_delay_s=('confirmation_delay_s', 'mean'),
        median_first_flag_delay_s=('first_flag_delay_s', 'median'),
    )
    fa = ev[ev.has_before].groupby(['direction', 'scenario', 'model']).false_alarm.mean().rename('false_alarm_events')
    event_summary = det.join(fa, how='outer').round(3)
    event_summary.to_csv(out / 'event_summary.csv')

    early_faults = faults[faults.scenario.isin(EARLY)]
    early_summary = early_faults.groupby(['direction', 'model']).agg(
        piece_seed_runs=('detected', 'size'),
        missed_fraction=('detected', lambda x: 1 - x.mean()),
        clean_detected_fraction=('clean_detected', 'mean'),
        straddled_false_alarm_fraction=('straddled_false_alarm', 'mean'),
        median_confirmation_delay_s=('confirmation_delay_s', 'median'),
        median_first_flag_delay_s=('first_flag_delay_s', 'median'),
    )
    early_fa = (
        early_faults[early_faults.has_before]
        .groupby(['direction', 'model'])
        .false_alarm.mean()
        .rename('false_alarm_fraction')
    )
    early_summary = early_summary.join(early_fa, how='left')
    early_summary.round(6).to_csv(out / 'early_summary.csv')

    window_summary = summarize_windows(win).round(4)
    window_summary.to_csv(out / 'window_summary.csv')

    pd.set_option('display.width', 250)
    print('cohort check: all models scored on identical windows and labels\n')
    print(event_summary.to_string(), '\n')
    print(window_summary.to_string(), '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=None, help='override outputs directory')
    main(parser.parse_args().run_dir)
