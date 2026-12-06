"""Run one-parameter-at-a-time onset selection checks on GPVS-Faults."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import pandas as pd

from . import joint
from .configuration import load_config, save_config, validate
from .data import subset
from .detector import extract, fit, split_recording
from .refinement import CycleResidualRefiner
from .selection import select_local
from .workflow import _unique_run, read_source, run_path, select_onset, validate_saved_onset


SWEEPS = (
    ('onset', 'strong_peak_ratio', (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0)),
    ('joint_confirmation', 'max_local_ratio', (1.5, 1.75, 2.0, 2.25, 2.5)),
    ('onset', 'early_fraction', (0.90, 0.925, 0.95, 0.975, 0.99)),
)


def variants(config):
    yield 'default', config
    for group, key, values in SWEEPS:
        for value in values:
            if value == config[group][key]:
                continue
            variant = deepcopy(config)
            variant[group][key] = value
            yield f'{key}={value:g}', validate(variant)


def score_case(recording, model, settings, *, refiner=None, case_type='full', case=None):
    """Reuse evidence because the sweep changes selection rules alone."""
    extracted = model.reference_extract if recording is model.reference else extract(recording, model.config)
    frames, windows, values, _ = extracted
    local = model.reference_columns if recording is model.reference else model.local_scores(recording, extracted)
    table = pd.concat([frames, pd.DataFrame(local, index=frames.index)], axis=1)
    needs_joint = [
        joint.needs_score(table, config, select_local(table, recording, config))
        for _, config in settings
    ]
    if any(needs_joint) and 'joint_score' not in table:
        joint_model = model.ensure_joint()
        columns = (joint_model.reference_columns if recording is model.reference else
                   joint_model.score(recording, frames, windows, values))
        table = pd.concat([table, pd.DataFrame(columns, index=frames.index)], axis=1)
    rows = []
    for (variant, config), joined in zip(settings, needs_joint, strict=True):
        onset, curve = select_onset(recording, table, config, refiner)
        if case_type == 'full' and not recording.name.startswith('F0'):
            validate_saved_onset(recording, table, onset, curve)
        event = {} if onset.empty else onset.iloc[0].to_dict()
        rows.append({
            'variant': variant, 'case': case or recording.name, 'case_type': case_type,
            'recording': recording.name, 'mode': model.mode,
            'start_s': recording.elapsed[0], 'end_s': recording.elapsed[-1],
            'reference_start_s': model.reference.elapsed[0],
            'reference_end_s': model.reference.elapsed[-1],
            'joint_needed': joined, 'onset': not onset.empty,
            **{key: event.get(key) for key in ('branch', 'sample_index', 'elapsed',
                                             'coarse_sample_index', 'coarse_elapsed',
                                             'peak_ratio', 'refinement_status')},
        })
    return rows


def compare_to_default(outcomes):
    reference = (outcomes.loc[outcomes.variant == 'default', ['case', 'onset', 'branch', 'sample_index', 'elapsed']]
                 .set_index('case').add_prefix('default_'))
    result = outcomes.join(reference, on='case', validate='many_to_one')
    both = result.onset & result.default_onset
    result['new_onset'] = result.onset & ~result.default_onset
    result['lost_onset'] = ~result.onset & result.default_onset
    result['changed_branch'] = both & result.branch.ne(result.default_branch)
    result['changed_sample_index'] = both & result.sample_index.ne(result.default_sample_index).fillna(False)
    result['shift_ms'] = ((result.elapsed - result.default_elapsed) * 1000).where(both)
    return result


def summarize(full, healthy, settings):
    rows = []
    for variant, config in settings:
        selected = full.loc[full.variant == variant]
        controls = healthy.loc[healthy.variant == variant]
        shifts = selected.shift_ms.abs().dropna()
        branches = selected.branch.value_counts()
        rows.append({
            'variant': variant, 'ed_gate': config['onset']['strong_peak_ratio'],
            'gaussian_gate': config['joint_confirmation']['max_local_ratio'],
            'gaussian_peak_retention': config['onset']['early_fraction'],
            'full_recordings': len(selected), 'full_onsets': int(selected.onset.sum()),
            'ed_onsets': int(branches.get('short_energy', 0)),
            'gaussian_onsets': int(branches.get('long_gaussian', 0)),
            'joint_onsets': int(branches.get('joint_rbf', 0)),
            'f4_onsets': int(selected.loc[selected.recording.str.startswith('F4'), 'onset'].sum()),
            'new_onsets': int(selected.new_onset.sum()), 'lost_onsets': int(selected.lost_onset.sum()),
            'changed_branches': int(selected.changed_branch.sum()),
            'changed_sample_indices': int(selected.changed_sample_index.sum()),
            'max_absolute_shift_ms': None if shifts.empty else float(shifts.max()),
            'healthy_controls': len(controls), 'healthy_control_onsets': int(controls.onset.sum()),
        })
    return pd.DataFrame(rows)


def verify_default(full, baseline_run):
    checked = []
    for row in full[full.variant == 'default'].itertuples(index=False):
        expected = pd.read_csv(baseline_run / 'onsets' / f'{row.recording}.csv', float_precision='round_trip')
        if len(expected) != int(row.onset):
            raise ValueError(f'{row.recording}: changed onset status vs the saved default run')
        if row.onset:
            old = expected.iloc[0]
            if ((row.branch, row.sample_index, row.coarse_sample_index) !=
                    (old.branch, old.sample_index, old.coarse_sample_index)):
                raise ValueError(f'{row.recording}: changed branch or sample coordinates vs the saved default run')
        checked.append(row.recording)
    return {'run': str(baseline_run), 'matching_recordings': checked}


def run_sensitivity(config, baseline_run=None):
    config = _unique_run(config, overwrite=False)
    target = run_path(config)
    settings = tuple(variants(config))
    full_rows, healthy_rows = [], []
    source_files = set()
    for mode in sorted({name[-1] for name in config['recordings']}):
        reference = read_source(config, f'F0{mode}')
        model = fit(reference, config)
        refiner = (CycleResidualRefiner.fit(reference, config) if config['refinement']['enabled'] else None)
        names = dict.fromkeys([reference.name, *(name for name in config['recordings'] if name[-1] == mode)])
        for name in names:
            recording = reference if name == reference.name else read_source(config, name)
            source_files.add(name)
            full_rows.extend(score_case(recording, model, settings, refiner=refiner))
            if name in {f'F6{mode}', f'F7{mode}'}:
                prefix = subset(recording, recording.elapsed <= 7.0)
                healthy_rows.extend(score_case(prefix, model, settings, case_type='pre_fault_prefix',
                                               case=f'{name}_prefix_7s'))
            print(f'[sensitivity] scored {name} across {len(settings)} configurations', flush=True)
        first, second = split_recording(reference)
        for label, training, evaluation in (('A_to_B', first, second), ('B_to_A', second, first)):
            # Match the previous development controls: use the full calibration configuration.
            half_model = fit(training, config)
            healthy_rows.extend(score_case(evaluation, half_model, settings, case_type='cross_half_f0',
                                           case=f'{reference.name}_{label}'))
        print(f'[sensitivity] completed healthy controls for {mode}', flush=True)

    full = compare_to_default(pd.DataFrame(full_rows).astype({'sample_index': 'Int64', 'coarse_sample_index': 'Int64'}))
    healthy = compare_to_default(pd.DataFrame(healthy_rows).astype({'sample_index': 'Int64',
                                                                   'coarse_sample_index': 'Int64'}))
    baseline = verify_default(full, baseline_run) if baseline_run is not None else None
    summary = summarize(full, healthy, settings)
    manifest = {
        'design': 'One selection parameter varies at a time; development checks on the same acquisitions.',
        'healthy_controls': ('Cross-half F0 scoring and presumed healthy F6/F7 prefixes through elapsed 7 s. '
                             'The controls measure whether an onset is selected, without sample refinement.'),
        'default_verification': baseline,
        'csv_sha256': {f'{name}.csv': hashlib.sha256((Path(config['data_dir']) / f'{name}.csv').read_bytes()).hexdigest()
                       for name in sorted(source_files)},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sensitivity-', dir=target.parent) as temporary:
        stage = Path(temporary) / 'run'
        snapshot = stage / 'source_snapshot'
        snapshot.mkdir(parents=True)
        for path in Path(__file__).parent.iterdir():
            if path.is_file() and path.suffix in {'.py', '.yaml'}:
                shutil.copyfile(path, snapshot / path.name)
        save_config(stage / 'config_used.yaml', config)
        full.to_csv(stage / 'per_recording.csv', index=False)
        healthy.to_csv(stage / 'healthy_controls.csv', index=False)
        summary.to_csv(stage / 'summary.csv', index=False)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        stage.rename(target)
    print(f'Output: {target}', flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--run-name', default='onset_parameter_sensitivity')
    parser.add_argument('--baseline-run', type=Path, help='compare the default to the onsets/ CSVs in this saved run')
    args = parser.parse_args()
    config = load_config(args.config)
    config['run_name'] = args.run_name
    run_sensitivity(validate(config), args.baseline_run.resolve() if args.baseline_run else None)


if __name__ == '__main__':
    main()
