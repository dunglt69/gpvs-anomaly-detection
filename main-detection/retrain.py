"""Optionally run all three independent detectors using prepared onsets and scenarios."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys

from compare_starts import write_comparison
import make_scenarios

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE.parent / 'outputs'


def run_script(script, args, output, log_name, env):
    log_path = output / 'logs' / f'{log_name}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Running {script}: {log_path}', flush=True)
    with log_path.open('w') as log:
        with subprocess.Popen([sys.executable, '-u', str(HERE / script), *map(str, args)],
                              cwd=HERE.parent, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f'[{log_name}] {line}', end='', flush=True)
            returncode = process.wait()
            if returncode:
                raise subprocess.CalledProcessError(returncode, process.args)
    print(f'Finished {log_name}', flush=True)


def train_meld(output, scenarios, env, data_dir, onset_dir, device='auto'):
    model_output = output / 'MELD-CNN'
    args = ['--output-dir', model_output, '--data-dir', data_dir, '--device', device]
    run_script('MELD-CNN/train.py', [*args, '--onset-dir', onset_dir], model_output, 'meld_train', env)
    run_script('MELD-CNN/scenarios.py', [*args, '--scenario-file', scenarios], model_output, 'meld_test', env)


def train_hoque(kind, output, scenarios, env, data_dir, onset_dir, device='auto'):
    model_output = output / f'Hoque-{kind.title()}'
    args = ['--input', kind, '--output-dir', model_output, '--data-dir', data_dir, '--device', device]
    if kind == 'raw':
        args.append('--raw-from-start')
    run_script('Hoque/binary_delta.py', [*args, '--onset-dir', onset_dir], model_output,
               f'hoque_{kind}_train', env)
    run_script('Hoque/binary_delta.py', [*args, '--evaluate-only', '--scenario-file', scenarios],
               model_output, f'hoque_{kind}_test', env)


def run(output, scenarios=make_scenarios.OUTPUT, data_dir=make_scenarios.DATA, onset_dir=make_scenarios.ONSETS,
        device='auto', max_workers=None):
    env = dict(os.environ)
    env.setdefault('OMP_NUM_THREADS', '4')
    env.setdefault('MKL_NUM_THREADS', '4')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    jobs = [
        (train_meld, (output, scenarios, env, data_dir, onset_dir, device)),
        (train_hoque, ('delta', output, scenarios, env, data_dir, onset_dir, device)),
        (train_hoque, ('raw', output, scenarios, env, data_dir, onset_dir, device)),
    ]
    if max_workers is None:
        max_workers = 3 if device == 'cpu' else 1
    if max_workers < 1:
        raise ValueError(f'max_workers must be >= 1, got {max_workers}')
    if max_workers == 1:
        for fn, fn_args in jobs:
            fn(*fn_args)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as workers:
            tasks = [workers.submit(fn, *fn_args) for fn, fn_args in jobs]
            for task in as_completed(tasks):
                task.result()
    write_comparison(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--scenario-file', type=Path, default=make_scenarios.OUTPUT)
    parser.add_argument('--data-dir', type=Path, default=make_scenarios.DATA)
    parser.add_argument('--onset-dir', type=Path, default=make_scenarios.ONSETS)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='torch device passed to all detectors')
    parser.add_argument('--max-workers', type=int, default=None,
                        help='parallel detector jobs (default: 1 on GPU/auto for sequential execution, 3 on cpu)')
    args = parser.parse_args()
    if not args.onset_dir.is_dir():
        parser.error('Prepare onset CSVs first with python -m mmd_onset.run, or select --onset-dir.')
    if not args.scenario_file.is_file():
        parser.error('Prepare scenarios first with python main-detection/make_scenarios.py, '
                     'or select --scenario-file.')
    if args.max_workers is not None and args.max_workers < 1:
        parser.error('--max-workers must be >= 1')
    output = args.output_dir.expanduser().resolve() if args.output_dir is not None else DEFAULT_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    run(output, args.scenario_file, args.data_dir, args.onset_dir, device=args.device, max_workers=args.max_workers)


if __name__ == '__main__':
    main()
