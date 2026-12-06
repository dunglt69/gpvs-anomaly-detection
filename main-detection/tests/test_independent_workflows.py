"""Small CPU checks for independently running training, scenarios and comparison."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / 'main-detection', ROOT / 'main-detection/Hoque',
               ROOT / 'main-detection/MELD-CNN'):
    sys.path.insert(0, str(folder))

import binary_delta as hoque
import compare
import make_scenarios
import repo_cnn
import retrain
import scenarios as meld_scenarios
import train as meld
from mmd_onset.configuration import load_config as onset_config
from mmd_onset import workflow as onset_workflow
from mmd_onset.workflow import run_path


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def recordings(tmp_path_factory):
    folder = tmp_path_factory.mktemp('independent-inputs')
    raw, onsets = folder / 'data', folder / 'onsets'
    raw.mkdir()
    onsets.mkdir()
    rng = np.random.default_rng(8)
    times = np.arange(4200) / 1000.
    for name in ('F0L', 'F1L', 'F0M', 'F1M'):
        frame = pd.DataFrame(rng.normal(size=(len(times), len(hoque.SIGNALS))), columns=hoque.SIGNALS)
        frame.insert(0, 'Time', times)
        frame.to_csv(raw / f'{name}.csv', index=False)
        if name.startswith('F1'):
            pd.DataFrame({'Time': [3.4]}).to_csv(onsets / f'{name}.csv', index=False)
    return raw, onsets


def unexpected(*args, **kwargs):
    raise AssertionError('An independent command called another workflow')


def test_defaults_are_separate_and_do_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = meld.load_config()
    onset = onset_config(ROOT / 'mmd_onset/config.yaml')
    outputs = {Path(cfg['output_dir']), hoque.OUT, hoque.RUN_DIR / 'Hoque-Raw',
               make_scenarios.OUTPUT.parent, run_path(onset).parent}
    assert len(outputs) == 5
    assert all(path.parent == ROOT / 'outputs' for path in outputs)
    assert Path(cfg['scenario_file']) == make_scenarios.OUTPUT == hoque.SCENARIOS
    assert Path(cfg['onset_dir']) == hoque.ONSETS == make_scenarios.ONSETS == run_path(onset) / 'onsets'


@pytest.mark.parametrize('kind', ['delta', 'raw'])
def test_hoque_training_needs_no_scenarios_then_evaluates_without_training(
        kind, tmp_path, monkeypatch, recordings):
    raw, onsets = recordings
    output = tmp_path / f'Hoque-{kind.title()}'
    scenario_file = tmp_path / 'scenarios' / 'scenarios.csv'
    args = ['binary_delta.py', '--input', kind, '--output-dir', str(output),
            '--data-dir', str(raw), '--onset-dir', str(onsets), '--scenario-file', str(scenario_file)]
    if kind == 'raw':
        args.append('--raw-from-start')
    monkeypatch.setattr(hoque, 'DEVICE', 'cpu')
    monkeypatch.setattr(hoque, 'SEEDS', [0])
    monkeypatch.setattr(hoque, 'RECORDINGS', [0, 1])
    monkeypatch.setattr(repo_cnn, 'EPOCHS', 1)
    monkeypatch.setattr(sys, 'argv', args)
    with monkeypatch.context() as stage:
        stage.setattr(hoque, 'read_scenarios', unexpected)
        stage.setattr(hoque, 'score_scenarios', unexpected)
        hoque.main()
    assert not scenario_file.exists()
    assert not (output / 'scenarios').exists()
    for direction in ('L_to_M', 'M_to_L'):
        assert (output / direction / 'seed_0/checkpoint.pt').is_file()
        assert (output / direction / 'seed_0/predictions.csv').is_file()
    summary = pd.read_csv(output / 'summary.csv')
    assert {'precision_mean', 'precision_normal_mean'} <= set(summary.columns)

    # Only this separately invoked generator writes the scenario list.
    monkeypatch.setattr(make_scenarios, 'RECORDINGS', ['F0L', 'F1L', 'F0M', 'F1M'])
    make_scenarios.main(scenario_file, data_dir=raw, onset_dir=onsets)
    monkeypatch.setattr(sys, 'argv', [*args, '--evaluate-only'])
    monkeypatch.setattr(hoque, 'fit', unexpected)
    monkeypatch.setattr(hoque, 'source_training_data', unexpected)
    monkeypatch.setattr(hoque, 'read_onsets', unexpected)
    hoque.main()
    for direction in ('L_to_M', 'M_to_L'):
        predictions = pd.read_csv(output / 'scenarios' / direction / 'seed_0.csv.gz')
        assert len(predictions) > 0
        assert {'p_fault', 'scenario', 'decided'} <= set(predictions.columns)


def test_meld_trains_without_a_scenario_file(tmp_path, monkeypatch, recordings):
    raw, onsets = recordings
    cfg = deepcopy(meld.load_config())
    cfg['recordings'], cfg['seeds'] = [0, 1], [0]
    cfg['scenario_file'] = str(tmp_path / 'missing-scenarios.csv')
    cfg['sample_rate_hz'] = 1000
    cfg['train'].update(device='cpu', epochs=1, batch_size=4)
    monkeypatch.setattr(meld, 'load_config', lambda: deepcopy(cfg))
    rng = np.random.default_rng(5)
    x = rng.normal(size=(8, 130, 32)).astype(np.float32)
    meta = pd.DataFrame({'label': [0, 1] * 4})

    def prepared(settings, source):
        assert settings['data_dir'] == str(raw)
        assert settings['onset_dir'] == str(onsets)
        return x, meta, x.copy(), meta.copy(), {}, {}

    monkeypatch.setattr(meld, 'prepare_direction', prepared)
    output = tmp_path / 'MELD-CNN'
    monkeypatch.setattr(sys, 'argv', ['train.py', '--directions', 'L', '--output-dir', str(output),
                                     '--data-dir', str(raw), '--onset-dir', str(onsets)])
    meld.main()
    assert not Path(cfg['scenario_file']).exists()
    assert (output / 'L_to_M/seed_0/checkpoint.pt').is_file()
    assert (output / 'summary.csv').is_file()
    assert not (output / 'scenarios').exists()

    # Evaluate that saved checkpoint in a separate command without running training.
    scenario_file = tmp_path / 'scenarios' / 'scenarios.csv'
    monkeypatch.setattr(make_scenarios, 'RECORDINGS', ['F0L', 'F1L', 'F0M', 'F1M'])
    make_scenarios.main(scenario_file, data_dir=raw, onset_dir=onsets)
    monkeypatch.setattr(meld_scenarios, 'load_config', lambda: deepcopy(cfg))
    monkeypatch.setattr(meld, 'train_seed', unexpected)

    # Feature mathematics are unchanged; keep this workflow check small.
    def sequences(rec, bank, settings):
        metadata = meld_scenarios.F.window_metadata(rec, settings)
        return np.zeros((len(metadata), 1)), None, metadata

    monkeypatch.setattr(meld_scenarios.F, 'raw_sequences', sequences)
    monkeypatch.setattr(meld_scenarios.F, 'assemble',
                        lambda base, lag, scaler, settings: np.zeros((len(base), 130, 32), dtype=np.float32))
    monkeypatch.setattr(sys, 'argv', ['scenarios.py', '--output-dir', str(output),
                                     '--data-dir', str(raw), '--scenario-file', str(scenario_file)])
    meld_scenarios.main()
    assert (output / 'scenarios/L_to_M/seed_0.csv.gz').is_file()


def test_scenario_generation_requires_no_models(tmp_path, monkeypatch, recordings):
    raw, onsets = recordings
    monkeypatch.setattr(make_scenarios, 'RECORDINGS', ['F0L', 'F1L', 'F0M', 'F1M'])
    output = tmp_path / 'scenarios' / 'custom' / 'scenarios.csv'
    make_scenarios.main(output, data_dir=raw, onset_dir=onsets)
    pieces = pd.read_csv(output)
    assert set(pieces['mode']) == {'L', 'M'}
    assert pieces.piece.is_unique
    assert set(pieces.scenario) == {'original', 'healthy_start', 'onset_after_1',
                                   'onset_after_1.5', 'onset_after_2'}
    assert not list(tmp_path.rglob('checkpoint.pt'))


def test_missing_scenarios_gives_a_separate_command_without_creating_a_file(tmp_path):
    missing = tmp_path / 'scenarios.csv'
    with pytest.raises(FileNotFoundError, match='make_scenarios.py'):
        hoque.read_scenarios(missing)
    assert not missing.exists()


def test_onset_cli_uses_its_own_input_and_output_paths(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(onset_workflow, 'run_method', lambda config, overwrite: saved.append(config))
    onset_workflow.main(['--data-dir', str(tmp_path / 'raw'), '--output-dir', str(tmp_path / 'onset-output'),
                         '--run-name', 'custom', '--recordings', 'F1L'])
    assert Path(saved[0]['data_dir']) == tmp_path / 'raw'
    assert run_path(saved[0]) == tmp_path / 'onset-output/mmd_onset/custom'


def test_comparison_can_read_new_and_existing_output_layouts(tmp_path):
    new = tmp_path / 'new'
    legacy = tmp_path / 'old'
    for relative in ('MELD-CNN/scenarios', 'Hoque-Delta/scenarios', 'Hoque-Raw/scenarios'):
        (new / relative).mkdir(parents=True)
    for relative in ('MELD-CNN/scenarios', 'Hoque/binary_delta/scenarios', 'Hoque/binary_raw/scenarios'):
        (legacy / relative).mkdir(parents=True)
    for root in (new, legacy):
        assert all(path.is_dir() for path in compare.model_paths(root).values())
    assert compare.model_paths(new)['Hoque (Delta)'] == new / 'Hoque-Delta/scenarios'
    assert compare.model_paths(legacy)['Hoque (Delta)'] == legacy / 'Hoque/binary_delta/scenarios'


def test_optional_runner_uses_prepared_scenarios_and_separate_model_folders(tmp_path, monkeypatch):
    calls = []
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(retrain, 'run_script', lambda script, args, output, name, env:
                        calls.append((script, args, output, name, env)))
    monkeypatch.setattr(make_scenarios, 'main', unexpected)
    compared = []
    monkeypatch.setattr(retrain, 'write_comparison', compared.append)
    scenario_file = tmp_path / 'prepared-scenarios.csv'
    retrain.run(tmp_path, scenario_file, tmp_path / 'data', tmp_path / 'onsets', device='cuda')
    assert len(calls) == 6
    assert {output.name for _, _, output, _, _ in calls} == {'MELD-CNN', 'Hoque-Delta', 'Hoque-Raw'}
    # Sequential GPU execution preserves deterministic launch order: MELD -> Hoque-Delta -> Hoque-Raw.
    assert [name for _, _, _, name, _ in calls] == [
        'meld_train', 'meld_test', 'hoque_delta_train', 'hoque_delta_test', 'hoque_raw_train', 'hoque_raw_test',
    ]
    for script, args, output, name, env in calls:
        assert args[args.index('--output-dir') + 1] == output
        assert args[args.index('--device') + 1] == 'cuda'
        assert 'CUDA_VISIBLE_DEVICES' not in env
        if '--scenario-file' in args:
            assert args[args.index('--scenario-file') + 1] == scenario_file
    assert sum('--evaluate-only' in args for _, args, _, _, _ in calls) == 2
    assert not scenario_file.exists()
    assert compared == [tmp_path]
