import ast
import json
from pathlib import Path

import pytest

from run import run_faithscore_offline_three_models as driver


CONTROLS = Path(__file__).resolve().parents[1] / 'output/faithscore_offline_3models_20261117/controls'


def control(key):
    path = CONTROLS / driver.MODELS[key]['control']
    if not (path / 'train/plan.json').is_file():
        pytest.skip('Matched control archive is not installed')
    return path


@pytest.mark.parametrize('key', driver.MODELS)
def test_actual_control_cli_preserves_training_and_preprocessing(key, tmp_path):
    from run.train_faithscore_online import build_parser
    c = control(key)
    plan = driver.json_read(c / 'train/plan.json')
    arguments = driver.control_arguments(c, plan)
    directory = tmp_path / key
    directory.mkdir()
    driver.dump(directory / 'experiment_protocol.json', {
        'common_arguments': arguments, 'initial_checkpoint': plan['settings']['initial_checkpoint']})
    collect = driver.phase_command(tmp_path, key, 'pilot_corpus')
    args = build_parser().parse_args(collect[3:])
    assert args.expected_images == 24
    assert args.student_family == driver.MODELS[key]['family']
    assert args.model_name == plan['config']['model_name']
    assert args.verifier_model == '/root/autodl-tmp/cache/llava-v1.5-13b'
    assert args.decomposer_model == 'deepseek-flash'
    assert args.lr == .002 and args.max_update_norm == .01
    assert args.retention_kl_coefficient == .1 and args.retention_objective == 'reference_kl'
    assert args.rollout_batch_size == 4 and args.batch_update_schedule == 'per_sample_routed'
    assert args.canonicalize_uncertainty and args.verifier_batch_size == 4
    assert args.checkpoint_every_attempts == 1000 and args.routing_window_size == 100
    if key == 'qwen25vl7b':
        assert str(args.verifier_python) == driver.PYTHON
        assert args.qwen_max_pixels == 12845056
    train = driver.phase_command(tmp_path, key, 'train')
    index = train.index('--corpus')
    args = build_parser().parse_args(train[3:index] + train[index+2:])
    assert not args.verifier_python
    assert args.max_attempts == 10000 and args.expected_images == 5000
    assert args.init_checkpoint == plan['settings']['initial_checkpoint']['path']


@pytest.mark.parametrize('key', driver.MODELS)
def test_only_evaluator_identity_and_report_changes(key):
    original = driver.read(control(key) / 'evaluate_epochs.py')
    adapted = driver.adapt_evaluator(original, key)
    def methods(text):
        tree = ast.parse(text)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        return {node.name:ast.dump(node) for node in cls.body if isinstance(node, ast.FunctionDef)}
    old, new = methods(original), methods(adapted)
    assert {name for name in old if old[name] != new[name]} == {'identify_checkpoints', 'report'}
    assert 'offline_frozen_faithscore_replay_v1' in adapted
    assert 'fresh_rollouts_during_student_training' in adapted
    assert '固定样本呈现数' in adapted


def test_budget_prevents_three_duplicated_verifiers_but_allows_pipeline():
    gpu = {'total_mib':97887, 'free_mib':97887}
    assert driver.admissible(62*1024, 20*1024, gpu)
    assert not driver.admissible(50*1024, 48*1024, gpu)
    assert driver.admissible(24*1024, (20+34)*1024, gpu)
    assert not driver.admissible(48*1024, 0, {**gpu,'free_mib':50*1024})


def test_pilot_memory_only_raises_reservation_and_keeps_six_gib_margin():
    assert driver.reservation('llava7b','corpus',{}) == 48*1024
    state={'pilot_peak_mib':{'llava7b':{'collection':51*1024}}}
    assert driver.reservation('llava7b','corpus',state) == 57*1024
    assert driver.reservation('llava7b','dataset',state) == 0


def test_phase_failure_is_never_silently_rerun(tmp_path):
    driver.dump(tmp_path/'llava7b/phase_results/pilot_corpus.json',{'status':'failed'})
    with pytest.raises(RuntimeError,match='failed'):
        driver.pending_phase(tmp_path,'llava7b')


def test_completed_phases_advance_without_recollecting(tmp_path):
    for phase in ('pilot_corpus','pilot_train','corpus','dataset'):
        driver.dump(tmp_path/'llava7b/phase_results'/(phase+'.json'),{'status':'completed'})
    assert driver.pending_phase(tmp_path,'llava7b') == 'train'


def test_invalid_evaluator_source_is_rejected():
    with pytest.raises(RuntimeError,match='Control evaluator changed'):
        driver.adapt_evaluator('not the control', 'llava7b')
