"""Generate evaluation pieces independently of model training.

crop_start and the optional exclusive crop_end use the original file time.
onset_in_crop is the fault onset relative to the first retained sample.
Healthy pieces have no onset label. A piece needs at least one second of data.
Primary suite (default, 68 pieces): original recordings, early fault crops at
1, 1.5, or 2 s, F0 crops at 2, 5, 8 s, and pre-onset healthy segments.
Supplementary suite (78 pieces): original recordings, early fault crops at
1, 1.5, 2, or 3 s, pre-existing fault crops starting 1 s after onset, and F0 crops.
Run: python make_scenarios.py [--suite primary|supplementary] [--output-dir DIR] [--onset-dir DIR] [--data-dir DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'CSV_Files'
RUN_DIR = HERE.parent / 'outputs' / 'scenarios'
ONSETS = HERE.parent / 'outputs/mmd_onset/gpvs_13ch_no_warmup/onsets'
OUTPUT = RUN_DIR / 'scenarios.csv'
RECORDINGS = [f'F{f}{m}' for m in 'LM' for f in (0, 1, 2, 3, 5, 6, 7)]  # F4 has no onset
FAULT_CROPS = {f'onset_after_{delay:g}': delay for delay in (1.0, 1.5, 2.0)}
SUPPLEMENTARY_FAULT_CROPS = {f'onset_after_{delay:g}': delay for delay in (1.0, 1.5, 2.0, 3.0)}
PRE_EXISTING_OFFSET = 1.0
SUITES = ('primary', 'supplementary')
ONSET_GUARD = 0.5


def read_onsets(folder):
    """Recording -> estimated boundary (original file time, column Time); F0/F4 files are empty."""
    out = {}
    for path in sorted(Path(folder).glob('*.csv')):
        time = pd.read_csv(path).Time
        if len(time):
            out[path.stem] = float(time.iloc[0])
    return out


def main(output=None, *, data_dir=DATA, onset_dir=ONSETS, suite='primary'):
    if suite not in SUITES:
        raise ValueError(f'Unknown scenario suite {suite!r}; choose from {SUITES}.')
    output = OUTPUT if output is None else Path(output)
    data_dir, onset_dir = Path(data_dir), Path(onset_dir)
    onset = read_onsets(onset_dir)
    missing_onsets = [n for n in RECORDINGS if not n.startswith('F0') and n not in onset]
    if missing_onsets:
        raise ValueError(f'Missing confirmed onsets for {", ".join(missing_onsets)} in {onset_dir}. '
                         'Run python -m mmd_onset.run first, or select its onsets/ folder with --onset-dir.')
    missing_data = [str(data_dir / f'{n}.csv') for n in RECORDINGS if not (data_dir / f'{n}.csv').is_file()]
    if missing_data:
        raise FileNotFoundError(f'Missing source CSVs: {", ".join(missing_data)}')
    fault_crops = FAULT_CROPS if suite == 'primary' else SUPPLEMENTARY_FAULT_CROPS
    rows = []
    for name in RECORDINGS:
        times = pd.read_csv(data_dir / f'{name}.csv', usecols=['Time']).Time.to_numpy()
        if not len(times):
            continue
        healthy = name.startswith('F0')
        pieces = [('original', 0.0, None)]
        if healthy:
            pieces.extend(('healthy_start', s, None) for s in (2.0, 5.0, 8.0))
        else:
            t = float(onset[name])
            pieces.extend((scenario, t - delay, None) for scenario, delay in fault_crops.items())
            if suite == 'primary':
                pieces.append(('healthy_start', 0.0, t - ONSET_GUARD))
            else:
                pieces.append(('pre_existing', t + PRE_EXISTING_OFFSET, None))
        for scenario, start, crop_end in pieces:
            end = times[-1] if crop_end is None else crop_end
            if start < 0.0 or end - start < 1.0:
                continue
            crop_start = round(start, 6)
            first_time = times[np.searchsorted(times, crop_start)]
            rows.append(dict(scenario=scenario, recording=name, mode=name[2], crop_start=crop_start,
                             crop_end=crop_end,
                             onset_in_crop=np.nan if healthy or scenario == 'healthy_start'
                             else float(onset[name]) - first_time))
    table = pd.DataFrame(rows, columns=['scenario', 'recording', 'mode', 'crop_start', 'crop_end', 'onset_in_crop'])
    table.insert(0, 'piece', range(len(table)))
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    if len(table):
        print(table.groupby(['mode', 'scenario']).size().unstack(0).to_string())
    print(f'Scenarios ({suite}, {len(table)} pieces): {output.resolve()}', flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument('--output', type=Path, help='write to an exact CSV path')
    destination.add_argument('--output-dir', type=Path, help='write scenarios.csv in this folder')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--onset-dir', type=Path, default=ONSETS)
    parser.add_argument('--suite', choices=SUITES, default='primary',
                        help='scenario suite: primary (68 pieces) or supplementary (78 pieces)')
    args = parser.parse_args()
    output = args.output_dir / 'scenarios.csv' if args.output_dir is not None else args.output
    try:
        main(output, data_dir=args.data_dir, onset_dir=args.onset_dir, suite=args.suite)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
