"""Disjoint F0 fit/calibration/test audit using the existing MMD decision rule.

Exceeding a branch threshold is not the same as the final onset decision. Both
are exported. Blocks are from one recording, not independent laboratory runs.
"""
from copy import deepcopy
import json

import numpy as np
import pandas as pd

from mmd_onset.data import subset
from mmd_onset.detector import extract, fit
from mmd_onset.selection import select
from mmd_onset.workflow import model_snapshot
from mmd_onset.configuration import save_config

BRANCHES = {'long_gaussian': '', 'short_energy': 'short_', 'joint_rbf': 'joint_'}


def split_f0(recording, embargo_seconds):
    """Three contiguous time blocks, with a discarded gap at each boundary."""
    edges = np.linspace(recording.elapsed[0], recording.elapsed[-1] + recording.dt, 4)
    blocks = []
    for index in range(3):
        lo = edges[index] + (embargo_seconds / 2 if index else 0)
        hi = edges[index + 1] - (embargo_seconds / 2 if index < 2 else 0)
        keep = (recording.elapsed >= lo) & (recording.elapsed < hi)
        if keep.sum() < 2:
            raise ValueError(f'{recording.name}: F0 block {index} has insufficient rows')
        blocks.append(subset(recording, keep))
    return blocks


def score_all(model, recording):
    """Force all branches for threshold comparisons, preserving selection gates."""
    extracted = extract(recording, model.config)
    frames, windows, values, _ = extracted
    columns = model.local_scores(recording, extracted)
    columns.update(model.ensure_joint().score(recording, frames, windows, values))
    columns['joint_evaluated'] = np.ones(len(frames), np.uint8)
    return pd.concat([frames, pd.DataFrame(columns, index=frames.index)], axis=1)


def peak(table, prefix):
    valid = table[f'{prefix}valid'].to_numpy(bool)
    if not valid.any():
        raise ValueError(f'F0 block has no valid {prefix or "long_"} context; do not shorten contexts silently')
    return float(table.loc[valid, f'{prefix}score'].max())


def thresholds(train, calibration, config):
    """No test argument: transforms and context maxima remain trained on fit only."""
    return {branch: config['threshold_multiplier'] * max(
        config['min_threshold'], peak(train, prefix),
        peak(calibration, prefix) if calibration is not None else 0.)
        for branch, prefix in BRANCHES.items()}


def apply_thresholds(table, values):
    result = table.copy()
    for branch, prefix in BRANCHES.items():
        result[f'{prefix}threshold'] = values[branch]
        result[f'{prefix}ratio'] = result[f'{prefix}score'] / values[branch]
    return result


def evidence_rows(table, recording, config, meta):
    chosen = select(table, recording, config)
    rows = []
    for branch, prefix in BRANCHES.items():
        valid = table[f'{prefix}valid'].to_numpy(bool)
        ratio = table[f'{prefix}ratio'].to_numpy(float)
        n_valid = int(valid.sum())
        rows.append(dict(**meta, branch=branch, n_valid_splits=n_valid,
                         n_exceeding_splits=int(np.sum(valid & (ratio > 1))),
                         exceedance_fraction=float(np.mean(ratio[valid] > 1)) if n_valid else np.nan,
                         peak_ratio=float(ratio[valid].max()) if n_valid else np.nan,
                         threshold=float(table[f'{prefix}threshold'].iloc[0]),
                         any_false_onset=chosen is not None,
                         selected_branch=chosen[0] if chosen else '',
                         selected_elapsed=float(table.split_elapsed.iloc[chosen[1]]) if chosen else np.nan))
    return rows


def block_description(block):
    return dict(sample_start=int(block.sample_index[0]), sample_stop=int(block.sample_index[-1]) + 1,
                elapsed_start=float(block.elapsed[0]), elapsed_last=float(block.elapsed[-1]), n_samples=len(block.time))


def calibration(references, config, args, output):
    rows, block_rows = [], []
    folder = output / 'f0_evidence'; folder.mkdir()
    for name, reference in references.items():
        blocks = split_f0(reference, args.f0_embargo_seconds)
        roles = [(0, 1, 2)]
        if args.rotate_f0_blocks:
            roles += [(1, 2, 0), (2, 0, 1)]
        # Resubstitution reproduces the current same-F0 calibration, including
        # its internal half-holdouts. It is explicitly NOT an independent test.
        full_model = fit(reference, config)
        full_model.ensure_joint()
        frames = full_model.reference_extract[0]
        full_table = pd.concat([frames, pd.DataFrame(full_model.reference_columns, index=frames.index)], axis=1)
        full_table.to_csv(folder / f'{name}_resubstitution.csv', index=False)
        meta = dict(recording=name, mode=name[-1], fold='full', protocol='full_f0_resubstitution',
                    evaluation_block='full', independent_test=False, uses_test_for_threshold=True,
                    uses_test_for_transform=True)
        rows.extend(evidence_rows(full_table, reference, config, meta))
        save_config(folder / f'{name}_full_model.yaml', model_snapshot(full_model, None))
        del full_model, full_table
        for fold, (train_id, cal_id, test_id) in enumerate(roles):
            train, cal, test = (blocks[i] for i in (train_id, cal_id, test_id))
            for role, block_id, block in [('fit', train_id, train), ('calibration', cal_id, cal), ('test', test_id, test)]:
                block_rows.append(dict(recording=name, fold=fold, role=role, block=block_id,
                                       chronological=(fold == 0), **block_description(block)))
            local = deepcopy(config)
            local['calibration']['holdout_halves'] = False
            # Explicit calibration replaces the internal two-half procedure.
            model = fit(train, local)
            train_table = score_all(model, train)
            cal_table = score_all(model, cal)
            # Lock all legitimate thresholds BEFORE reading test scores.
            train_thresholds = thresholds(train_table, None, local)
            cal_thresholds = thresholds(train_table, cal_table, local)
            test_table = score_all(model, test)
            protocols = [('fit_only', train_thresholds, False),
                         ('heldout_calibration', cal_thresholds, False),
                         # Deliberately invalid negative control: expose how tuning
                         # on the evaluation block forces its score ratios down.
                         ('test_tuned_negative_control', thresholds(train_table, test_table, local), True)]
            save_config(folder / f'{name}_fold{fold}_fit_model.yaml', model_snapshot(model, None))
            train_table.to_csv(folder / f'{name}_fold{fold}_fit.csv', index=False)
            cal_table.to_csv(folder / f'{name}_fold{fold}_calibration.csv', index=False)
            for protocol, values, test_tuned in protocols:
                view = apply_thresholds(test_table, values)
                view.to_csv(folder / f'{name}_fold{fold}_{protocol}_test.csv', index=False)
                meta = dict(recording=name, mode=name[-1], fold=str(fold), protocol=protocol,
                            evaluation_block=str(test_id), independent_test=not test_tuned,
                            uses_test_for_threshold=test_tuned, uses_test_for_transform=False)
                rows.extend(evidence_rows(view, test, local, meta))
            (folder / f'{name}_fold{fold}_thresholds.json').write_text(
                json.dumps({p: t for p, t, _ in protocols}, indent=2) + '\n', encoding='utf-8')
            print(f'[G calibration] {name}/fold{fold}: fit={train_id}, cal={cal_id}, test={test_id}', flush=True)
    pd.DataFrame(rows).to_csv(output / 'G_f0_calibration.csv', index=False)
    pd.DataFrame(block_rows).to_csv(output / 'G_f0_blocks.csv', index=False)
