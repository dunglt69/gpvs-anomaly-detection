"""Generate the shared target-side test pieces for the no-warm-up run.

crop_start is the start of the piece in original file time.
onset_in_crop is the fault onset relative to the first retained sample (NaN for F0).
A piece needs at least one second of data after crop_start.
Run: python make_scenarios.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'CSV_Files'
RUN_DIR = HERE / 'outputs' / 'mmd_no_warmup'
ONSETS = HERE.parent / 'outputs/mmd_onset/gpvs_13ch_no_warmup/onsets'
OUTPUT = RUN_DIR / 'scenarios.csv'
RECORDINGS = [f'F{f}{m}' for m in 'LM' for f in (0, 1, 2, 3, 5, 6, 7)]  # F4 has no onset


def read_onsets(folder):
    """Recording -> estimated boundary (original file time, column Time); F0/F4 files are empty."""
    out = {}
    for path in sorted(Path(folder).glob('*.csv')):
        time = pd.read_csv(path).Time
        if len(time):
            out[path.stem] = float(time.iloc[0])
    return out


def main(output=None):
    output = OUTPUT if output is None else output
    onset = read_onsets(ONSETS)
    rows = []
    for name in RECORDINGS:
        times = pd.read_csv(DATA / f'{name}.csv', usecols=['Time']).Time.to_numpy()
        end = times[-1]
        healthy = name.startswith('F0')
        if healthy:
            pieces = [('original', 0.0), *[('healthy_start', s) for s in (2.0, 5.0, 8.0)]]
        else:
            t = float(onset[name])
            pieces = [('original', 0.0), ('faulty_start', t + 1.0)]
            pieces.extend((f'onset_after_{x:g}', t - x) for x in (0.5, 1.0, 1.5, 2.0, 3.0))
        for scenario, start in pieces:
            if end - start < 1.0:
                continue
            crop_start = round(start, 6)
            first_time = times[np.searchsorted(times, crop_start)]
            rows.append(dict(scenario=scenario, recording=name, mode=name[2], crop_start=crop_start,
                             onset_in_crop=np.nan if healthy else float(onset[name]) - first_time))
    table = pd.DataFrame(rows)
    table.insert(0, 'piece', range(len(table)))
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(table.groupby(['mode', 'scenario']).size().unstack(0).to_string())


if __name__ == '__main__':
    main()
