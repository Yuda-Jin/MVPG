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


def test_completed_model_evaluates_while_other_models_train(tmp_path):
    for phase in driver.PHASES[:driver.PHASES.index('report')]:
        driver.dump(tmp_path/'llava7b/phase_results'/(phase+'.json'), {'status':'completed'})
    assert driver.pending_phase(tmp_path, 'llava7b') == 'report'
    driver.dump(tmp_path/'llava7b/phase_results/report.json', {'status':'completed'})
    phase = driver.pending_phase(tmp_path, 'llava7b')
    assert phase == 'evaluate'
    active = {'llava13b': {'phase':'train', 'reserved_mib':34*1024},
              'qwen25vl7b': {'phase':'train', 'reserved_mib':24*1024}}
    assert driver.phase_ready('llava7b', phase, active, all_pilots=True)
    reserve = driver.reservation('llava7b', phase, {})
    assert reserve == 24*1024
    used = sum(item['reserved_mib'] for item in active.values())
    assert driver.admissible(reserve, used, {'total_mib':97887, 'free_mib':50*1024})
    # Actual free memory and existing reservations independently constrain launch.
    assert not driver.admissible(reserve, used, {'total_mib':97887, 'free_mib':31*1024})
    assert not driver.admissible(reserve, 67*1024, {'total_mib':97887, 'free_mib':60*1024})


def test_evaluation_does_not_block_other_ready_phases():
    active = {'llava7b': {'phase':'evaluate', 'reserved_mib':24*1024}}
    assert driver.phase_ready('llava13b', 'evaluate', active, all_pilots=True)
    assert driver.phase_ready('qwen25vl7b', 'train', active, all_pilots=True)
    assert not driver.phase_ready('llava7b', 'evaluate', active, all_pilots=True)
    assert not driver.phase_ready('qwen25vl7b', None, active, all_pilots=True)
    assert not driver.phase_ready('qwen25vl7b', 'pilot_corpus', active, all_pilots=False)
    assert not driver.phase_ready('qwen25vl7b', 'train', {}, all_pilots=False)
    assert driver.phase_ready('qwen25vl7b', 'pilot_corpus', {}, all_pilots=False)


@pytest.mark.parametrize('key,floor', [('llava7b',24), ('llava13b',36), ('qwen25vl7b',28)])
def test_explicit_evaluation_reservation_includes_pilot_floor(key, floor):
    assert driver.reservation(key, 'evaluate', {}) == floor*1024
    state = {'pilot_peak_mib': {key: {'training':40*1024}}}
    assert driver.reservation(key, 'evaluate', state) == 46*1024


def test_evaluation_uses_wrapper_without_changing_benchmark_arguments(tmp_path):
    directory = tmp_path/'llava7b'
    driver.dump(directory/'experiment_protocol.json', {'common_arguments':[]})
    command = driver.phase_command(tmp_path, 'llava7b', 'evaluate')
    assert Path(command[2]).name == 'evaluate_faithscore_parallel.py'
    assert command[3:] == ['--training-root',str(directory), '--source',str(directory/'source'),
                          '--queue-root',str(tmp_path), '--model-key','llava7b']


def test_scheduling_amendment_checks_code_and_preserves_sealed_settings(tmp_path, monkeypatch):
    supervisor = tmp_path/'run_faithscore_offline_three_models.py'
    supervisor.write_text('new supervisor')
    wrapper = tmp_path/'evaluate_faithscore_parallel.py'
    wrapper.write_text('wrapper')
    monkeypatch.setattr(driver, '__file__', str(supervisor))
    amendment = {'schema':driver.AMENDMENT_SCHEMA, 'policy':driver.EVALUATION_POLICY,
                 'original_supervisor_sha256':'old', 'updated_supervisor_sha256':driver.sha(supervisor),
                 'wrapper_sha256':driver.sha(wrapper)}
    for key in driver.MODELS:
        driver.dump(tmp_path/key/'experiment_protocol.json',
                    {'supervisor_sha256':'old', 'evaluation_schedule':driver.LEGACY_EVALUATION_POLICY})
    driver.dump(tmp_path/'scheduling_amendment.json', amendment)
    assert driver.scheduling_amendment(tmp_path) == amendment
    expected = {'supervisor_sha256':driver.sha(supervisor), 'lr':.002, 'evaluator_sha256':'eval-old'}
    sealed = dict(expected, supervisor_sha256='old')
    assert driver.seal_matches(expected, sealed, amendment)
    assert not driver.seal_matches(expected, sealed)
    assert not driver.seal_matches(expected, dict(sealed, lr=.003), amendment)
    assert not driver.seal_matches(expected, dict(sealed, evaluator_sha256='eval-new'), amendment)
    driver.dump(tmp_path/'llava13b/experiment_protocol.json',
                {'supervisor_sha256':'unexpected', 'evaluation_schedule':driver.LEGACY_EVALUATION_POLICY})
    with pytest.raises(RuntimeError, match='original sealed protocol'):
        driver.scheduling_amendment(tmp_path)


@pytest.mark.parametrize('changed', ['wrapper', 'supervisor'])
def test_scheduling_amendment_rejects_changed_runtime_files(tmp_path, monkeypatch, changed):
    supervisor = tmp_path/'run_faithscore_offline_three_models.py'
    supervisor.write_text('new supervisor')
    wrapper = tmp_path/'evaluate_faithscore_parallel.py'
    wrapper.write_text('wrapper')
    monkeypatch.setattr(driver, '__file__', str(supervisor))
    amendment = {'schema':driver.AMENDMENT_SCHEMA, 'policy':driver.EVALUATION_POLICY,
                 'original_supervisor_sha256':'old', 'updated_supervisor_sha256':driver.sha(supervisor),
                 'wrapper_sha256':driver.sha(wrapper)}
    driver.dump(tmp_path/'scheduling_amendment.json', amendment)
    (wrapper if changed == 'wrapper' else supervisor).write_text('changed')
    with pytest.raises(RuntimeError, match='does not match'):
        driver.scheduling_amendment(tmp_path)


def test_fresh_protocol_binds_wrapper_without_amending_historical_seals(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, '__file__', str(tmp_path/'run_faithscore_offline_three_models.py'))
    with pytest.raises(RuntimeError, match='wrapper is missing'):
        driver.evaluation_wrapper_metadata()
    wrapper = tmp_path/'evaluate_faithscore_parallel.py'
    wrapper.write_text('wrapper')
    assert driver.evaluation_wrapper_metadata() == {'evaluation_wrapper_sha256':driver.sha(wrapper)}
    assert driver.evaluation_wrapper_metadata({'original_supervisor_sha256':'old'}) == {}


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
