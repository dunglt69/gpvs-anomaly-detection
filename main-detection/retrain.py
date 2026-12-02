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


def train_meld(output, scenarios, env, data_dir, onset_dir):
    model_output = output / 'MELD-CNN'
    args = ['--output-dir', model_output, '--data-dir', data_dir]
    run_script('MELD-CNN/train.py', [*args, '--onset-dir', onset_dir], model_output, 'meld_train', env)
    run_script('MELD-CNN/scenarios.py', [*args, '--scenario-file', scenarios], model_output, 'meld_test', env)


def train_hoque(kind, output, scenarios, env, data_dir, onset_dir):
    model_output = output / f'Hoque-{kind.title()}'
    args = ['--input', kind, '--output-dir', model_output, '--data-dir', data_dir]
    if kind == 'raw':
        args.append('--raw-from-start')
    run_script('Hoque/binary_delta.py', [*args, '--onset-dir', onset_dir], model_output,
               f'hoque_{kind}_train', env)
    run_script('Hoque/binary_delta.py', [*args, '--evaluate-only', '--scenario-file', scenarios],
               model_output, f'hoque_{kind}_test', env)


def run(output, scenarios=make_scenarios.OUTPUT, data_dir=make_scenarios.DATA, onset_dir=make_scenarios.ONSETS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1')
    with ThreadPoolExecutor(max_workers=3) as workers:
        tasks = [workers.submit(train_meld, output, scenarios, env, data_dir, onset_dir)]
        for kind in ('delta', 'raw'):
            tasks.append(workers.submit(train_hoque, kind, output, scenarios, env, data_dir, onset_dir))
        for task in as_completed(tasks):
            task.result()
    write_comparison(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--scenario-file', type=Path, default=make_scenarios.OUTPUT)
    parser.add_argument('--data-dir', type=Path, default=make_scenarios.DATA)
    parser.add_argument('--onset-dir', type=Path, default=make_scenarios.ONSETS)
    args = parser.parse_args()
    if not args.onset_dir.is_dir():
        parser.error('Prepare onset CSVs first with python -m mmd_onset.run, or select --onset-dir.')
    if not args.scenario_file.is_file():
        parser.error('Prepare scenarios first with python main-detection/make_scenarios.py, '
                     'or select --scenario-file.')
    output = args.output_dir.expanduser().resolve() if args.output_dir is not None else DEFAULT_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    run(output, args.scenario_file, args.data_dir, args.onset_dir)


if __name__ == '__main__':
    main()
