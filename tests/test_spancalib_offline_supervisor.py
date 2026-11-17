"""Offline scheduling keeps frozen data, samplewise updates and evaluation order."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from run import run_spancalib_offline_ablation as driver


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def experiment(tmp_path):
    control = tmp_path / 'online'
    save(control / 'train/plan.json', {'settings': {'initial_checkpoint': {'path': str(tmp_path / 'zero')}}})
    root = tmp_path / 'offline'
    root.mkdir()
    return driver.OfflineExperiment(root, control)


@pytest.mark.parametrize('pilot,count,budget,phase', [(True, 24, 48, 'pilot_train'), (False, 5000, 10000, 'train')])
def test_replay_commands_keep_zero_adapter_and_independent_pure_kl(monkeypatch, experiment, pilot, count, budget, phase):
    from run.train_faithscore_online import build_parser
    captured, gates = [], []

    class Captured(Exception):
        pass

    def child(stage, command, **kwargs):
        captured.append((stage, command, kwargs))
        raise Captured()

    monkeypatch.setattr(experiment, 'child', child)
    monkeypatch.setattr(experiment, 'wait_for_memory', lambda *args: gates.append(args))
    with pytest.raises(Captured):
        experiment.train(pilot)
    stage, command, options = captured[0]
    # The replay-only corpus option belongs to its extension of the online CLI.
    index = command.index('--corpus')
    filtered = command[3:index] + command[index + 2:]
    args = build_parser().parse_args(filtered)
    assert stage == phase and gates == [(phase, 24 * 1024)]
    assert args.init_checkpoint == str(experiment.initial)
    assert args.expected_images == count and args.max_attempts == budget
    assert options['initialized_directory'] == experiment.root / phase
    assert args.spancalib_model_root == Path(driver.SPAN_ROOT)
    assert args.spancalib_python == Path(driver.SPAN_PYTHON)
    assert args.verifier_model is None and args.decomposer_model is None and not args.canonicalize_uncertainty
    assert args.batch_update_schedule == 'per_sample_routed' and args.rollout_batch_size == 4
    assert args.retention_objective == 'reference_kl' and args.retention_kl_coefficient == .1
    assert args.lr == .002 and args.max_update_norm == .01 and args.verifier_batch_size == 1
    assert args.checkpoint_every_attempts == 1000 and args.routing_window_size == 100


def test_memory_gate_allows_online_gpu_processes(monkeypatch, experiment):
    calls = []
    values = iter(['20000\n', '70000\n'])
    monkeypatch.setattr(driver.subprocess, 'check_output', lambda command, **kw: next(values))
    monkeypatch.setattr(driver.time, 'sleep', lambda seconds: calls.append(seconds))
    experiment.wait_for_memory('corpus', 36 * 1024)
    assert calls == [15]
    assert driver.read(experiment.root / 'corpus.memory_gate.json')['online_may_continue'] is True


def test_evaluation_waits_for_online_two_complete_epochs(monkeypatch, experiment):
    states = iter([{'stage': 'train', 'pid': 99}, {'stage': 'completed'}])
    save(experiment.control / 'epoch_evaluation/epoch_results.json', {'status': 'completed', 'epochs': [
        {'image_attempts': step, 'status': 'completed', 'stages_completed': 11} for step in (5000, 10000)]})
    original_read = driver.read
    monkeypatch.setattr(driver, 'read', lambda path: next(states) if Path(path) == experiment.control / 'job_status.json' else original_read(path))
    original_is_dir = Path.is_dir
    monkeypatch.setattr(Path, 'is_dir', lambda path: True if path.as_posix() == '/proc/99' else original_is_dir(path))
    waits = []
    monkeypatch.setattr(driver.time, 'sleep', lambda seconds: waits.append(seconds))
    experiment.wait_for_online_evaluation()
    assert waits == [30]
    assert (experiment.root / 'online_evaluation_completed.json').exists()


@pytest.mark.parametrize('stage', ['failed', 'paused', 'paused_by_user'])
def test_stopped_online_control_blocks_offline_evaluation(monkeypatch, experiment, stage):
    save(experiment.control / 'job_status.json', {'stage': stage, 'pid': 99})
    with pytest.raises(RuntimeError, match='Offline evaluation blocked'):
        experiment.wait_for_online_evaluation()


def test_evaluator_only_changes_identity_and_report_metadata():
    archive = Path(__file__).resolve().parents[1] / 'output/mvpg_routedkl_experiments/spancalib_dual_coco7b_2epoch_20261117/evaluate_epochs.py'
    if not archive.exists():
        pytest.skip('No local online-control evaluator archive')
    original = archive.read_text(encoding='utf-8')
    adapted = driver.adapt_evaluator(original)
    def methods(text):
        cls = next(node for node in ast.parse(text).body if isinstance(node, ast.ClassDef))
        return {node.name: ast.dump(node) for node in cls.body if isinstance(node, ast.FunctionDef)}
    old, new = methods(original), methods(adapted)
    assert {name for name in old if old[name] != new[name]} == {'identify_checkpoints', 'report'}
    assert 'offline_frozen_spancalib_replay_v1' in adapted
    assert 'fresh_rollouts_during_student_training' in adapted


def test_schedule_exports_all_data_and_reports_before_evaluation(monkeypatch, experiment):
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None))
    order = []
    monkeypatch.setattr(experiment, 'seal', lambda: order.append('seal'))
    monkeypatch.setattr(experiment, 'collect', lambda pilot: order.append(('collect', pilot)))
    monkeypatch.setattr(experiment, 'train', lambda pilot: order.append(('train', pilot)))
    monkeypatch.setattr(experiment, 'validate_pilot', lambda result: order.append('pilot_verified'))
    monkeypatch.setattr(experiment, 'export_dataset', lambda: order.append('export'))
    monkeypatch.setattr(experiment, 'training_report', lambda: order.append('report'))
    monkeypatch.setattr(experiment, 'evaluate', lambda: order.append('evaluate'))
    experiment.run()
    assert order == ['seal', ('collect', True), ('train', True), 'pilot_verified',
                     ('collect', False), 'export', ('train', False), 'report', 'evaluate']


def test_pilot_failure_never_starts_full_collection(monkeypatch, experiment):
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None))
    calls = []
    monkeypatch.setattr(experiment, 'seal', lambda: None)
    monkeypatch.setattr(experiment, 'collect', lambda pilot: calls.append(pilot))
    monkeypatch.setattr(experiment, 'train', lambda pilot: {})
    def fail(result):
        raise RuntimeError('pilot failed')
    monkeypatch.setattr(experiment, 'validate_pilot', fail)
    with pytest.raises(RuntimeError, match='pilot failed'):
        experiment.run()
    assert calls == [True]
