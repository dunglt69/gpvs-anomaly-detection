"""Train and compare the three binary detectors using MMD onset labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys

from compare_starts import write_comparison
import make_scenarios

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / 'outputs' / 'mmd_model_start'


def run_script(script, args, output, log_name, env):
    log_path = output / 'logs' / f'{log_name}.log'
    print(f'Running {script}: {log_path}', flush=True)
    with log_path.open('w') as log:
        subprocess.run([sys.executable, '-u', str(HERE / script), *map(str, args)],
                       cwd=HERE.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'Finished {log_name}', flush=True)


def train_meld(output, scenarios, env):
    args = ['--output-dir', output / 'MELD-CNN']
    run_script('MELD-CNN/train.py', args, output, 'meld_train', env)
    run_script('MELD-CNN/scenarios.py', [*args, '--scenario-file', scenarios], output, 'meld_test', env)


def run(output):
    scenarios = output / 'scenarios.csv'
    make_scenarios.main(scenarios)
    (output / 'logs').mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1')
    with ThreadPoolExecutor(max_workers=3) as workers:
        tasks = [workers.submit(train_meld, output, scenarios, env)]
        for kind in ('delta', 'raw'):
            args = ['--input', kind, '--output-dir', output / 'Hoque' / f'binary_{kind}',
                    '--scenario-file', scenarios]
            if kind == 'raw':
                args.append('--raw-from-start')
            tasks.append(workers.submit(run_script, 'Hoque/binary_delta.py', args, output, f'hoque_{kind}', env))
        for task in as_completed(tasks):
            task.result()
    write_comparison(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if not make_scenarios.ONSETS.is_dir():
        parser.error('Prepare onset CSVs first with python -m mmd_onset.run.')
    output = args.output_dir.expanduser().resolve() if args.output_dir is not None else DEFAULT_OUTPUT
    if args.output_dir is None:
        version = 2
        while output.exists():
            output = DEFAULT_OUTPUT.with_name(f'{DEFAULT_OUTPUT.name}_v{version}')
            version += 1
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'Output already exists: {output}')
    run(output)


if __name__ == '__main__':
    main()
