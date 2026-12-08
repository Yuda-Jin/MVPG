import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from run import evaluate_faithscore_parallel as wrapper


@pytest.fixture
def context(tmp_path):
    root = tmp_path / 'queue'
    train = root / 'llava7b'
    source = train / 'source'
    source.mkdir(parents=True)
    (root / 'run_faithscore_offline_three_models.py').write_text('supervisor')
    (train / 'evaluate_epochs.py').write_text('sealed evaluator')
    wrapper.dump(train / 'experiment_protocol.json', {
        'supervisor_sha256': 'old-supervisor',
        'evaluator_sha256': wrapper.sha(train / 'evaluate_epochs.py')})
    wrapper.dump(root / 'scheduling_amendment.json', {
        'schema': wrapper.AMENDMENT_SCHEMA, 'policy': wrapper.POLICY,
        'original_supervisor_sha256': 'old-supervisor',
        'updated_supervisor_sha256': wrapper.sha(root / 'run_faithscore_offline_three_models.py'),
        'wrapper_sha256': wrapper.sha(Path(wrapper.__file__))})
    for phase in ('train', 'report'):
        wrapper.dump(train / 'phase_results' / (phase + '.json'), {'status': 'completed'})
    wrapper.dump(train / 'train/manifest.json', {'status': 'completed', 'counts': {'attempted': 10000}})
    state = {'active': {
        'llava7b': {'phase': 'evaluate', 'pid': 123, 'reserved_mib': 24 * 1024},
        'llava13b': {'phase': 'train', 'pid': 456, 'reserved_mib': 34 * 1024},
        'qwen25vl7b': {'phase': 'train', 'pid': 789, 'reserved_mib': 24 * 1024}}}
    wrapper.dump(root / 'queue_state.json', state)
    statuses = []
    evaluator = SimpleNamespace(output=train / 'epoch_evaluation', status=lambda *a, **kw: statuses.append((a, kw)))
    return SimpleNamespace(root=root, train=train, source=source, state=state,
                           evaluator=evaluator, statuses=statuses)


def gate(ctx, **kwargs):
    defaults = {'parent_pid': 123, 'parent_matches': lambda *args: True,
                'read_gpu': lambda: {'total_mib': 97887, 'free_mib': 51000, 'used_mib': 46000}}
    defaults.update(kwargs)
    return wrapper.ReservationGate(ctx.root, ctx.train, 'llava7b', **defaults)


def test_parallel_admission_uses_reserved_memory_not_global_gpu_idle(context):
    g = gate(context)
    g.wait(context.evaluator)
    proof = wrapper.read(context.evaluator.output / 'parallel_scheduling.json')
    assert proof['admissions'][0]['gpu']['used_mib'] > 0
    assert proof['admissions'][0]['all_active_reserved_mib'] == 82 * 1024
    assert proof['sealed_evaluator_sha256'] == wrapper.sha(context.train / 'evaluate_epochs.py')
    assert not context.statuses


def test_waits_for_real_memory_even_when_reservations_fit(context):
    readings = iter([{'total_mib': 97887, 'free_mib': 20000}, {'total_mib': 97887, 'free_mib': 51000}])
    sleeps = []
    gate(context, read_gpu=lambda: next(readings), sleep=sleeps.append).wait(context.evaluator)
    assert sleeps == [5]
    assert context.statuses[0][0] == ('waiting_for_gpu',)


def test_each_epoch_rechecks_memory_and_retains_admission_history(context):
    g = gate(context)
    g.wait(context.evaluator)
    g.wait(context.evaluator)
    assert len(wrapper.read(context.evaluator.output / 'parallel_scheduling.json')['admissions']) == 2


def test_overbooked_queue_is_rejected(context):
    context.state['active']['qwen25vl7b']['reserved_mib'] = 45 * 1024
    wrapper.dump(context.root / 'queue_state.json', context.state)
    with pytest.raises(RuntimeError, match='exceed GPU capacity'):
        gate(context).wait(context.evaluator)


@pytest.mark.parametrize('change', [{'pid': 999}, {'phase': 'train'}, {'reserved_mib': 0}])
def test_wrong_or_empty_reservation_is_rejected(context, change):
    context.state['active']['llava7b'].update(change)
    wrapper.dump(context.root / 'queue_state.json', context.state)
    with pytest.raises(RuntimeError, match='reservation'):
        gate(context).reservation()


def test_dead_or_changed_parent_cannot_admit(context):
    with pytest.raises(RuntimeError, match='identity changed'):
        gate(context, parent_matches=lambda *a: False).reservation()


def test_initial_reservation_registration_race_has_bounded_wait(context):
    original = context.state['active'].pop('llava7b')
    wrapper.dump(context.root / 'queue_state.json', context.state)
    clock = [0.0]
    def register(delay):
        clock[0] += delay
        context.state['active']['llava7b'] = original
        wrapper.dump(context.root / 'queue_state.json', context.state)
    assert gate(context, sleep=register, monotonic=lambda: clock[0]).reservation()[0] == 24 * 1024
    context.state['active'].pop('llava7b')
    wrapper.dump(context.root / 'queue_state.json', context.state)
    def tick(delay):
        clock[0] += delay
    with pytest.raises(RuntimeError, match='not registered'):
        gate(context, sleep=tick, monotonic=lambda: clock[0], registration_timeout=.2).reservation()


def test_lost_registration_fails_immediately(context):
    g = gate(context, sleep=lambda delay: pytest.fail('Lost reservation must not wait'))
    g.reservation()
    context.state['active'].pop('llava7b')
    wrapper.dump(context.root / 'queue_state.json', context.state)
    with pytest.raises(RuntimeError, match='not registered'):
        g.reservation()


def test_parent_identity_checks_full_model_phase_and_root(context):
    proc = context.root / 'proc/123'
    proc.mkdir(parents=True)
    (proc / 'stat').write_text('123 (python) S 1 2 3')
    arguments = ['python', str(context.root / 'run_faithscore_offline_three_models.py'),
                 '--root', str(context.root), '--phase', 'evaluate', '--model-key', 'llava7b']
    (proc / 'cmdline').write_bytes('\0'.join(arguments).encode())
    assert wrapper.phase_parent_matches(123, context.root, 'llava7b', proc_root=proc.parent)
    assert not wrapper.phase_parent_matches(123, context.root, 'llava13b', proc_root=proc.parent)
    (proc / 'stat').write_text('123 (python) Z 1 2 3')
    assert not wrapper.phase_parent_matches(123, context.root, 'llava7b', proc_root=proc.parent)


def test_paths_are_strictly_model_local(context):
    assert wrapper.validate_paths(context.root, context.train, context.source, 'llava7b') == (
        context.root, context.train, context.source)
    with pytest.raises(RuntimeError, match='outside the queue'):
        wrapper.validate_paths(context.root, context.train, context.source, 'llava13b')
    with pytest.raises(RuntimeError, match='sealed model source'):
        wrapper.validate_paths(context.root, context.train, context.root / 'source', 'llava7b')


@pytest.mark.parametrize('target', ['evaluate_epochs.py', '../run_faithscore_offline_three_models.py'])
def test_sealed_hash_changes_are_rejected(context, target):
    wrapper.validate_amendment(context.root, context.train)
    (context.train / target).write_text('tampered')
    with pytest.raises(RuntimeError, match='changed|differs'):
        wrapper.validate_amendment(context.root, context.train)


def test_wrapper_and_original_supervisor_hashes_are_required(context):
    path = context.root / 'scheduling_amendment.json'
    original = wrapper.read(path)
    for field in ['wrapper_sha256', 'original_supervisor_sha256']:
        wrapper.dump(path, dict(original, **{field: 'wrong'}))
        with pytest.raises(RuntimeError, match='differs|does not match'):
            wrapper.validate_amendment(context.root, context.train)


def test_fresh_parallel_protocol_binds_wrapper_without_amendment(context):
    (context.root / 'scheduling_amendment.json').unlink()
    with pytest.raises(RuntimeError, match='explicit scheduling amendment'):
        wrapper.validate_amendment(context.root, context.train)
    path = context.train / 'experiment_protocol.json'
    protocol = wrapper.read(path)
    protocol.update(evaluation_schedule=wrapper.POLICY,
                    supervisor_sha256=wrapper.sha(context.root / 'run_faithscore_offline_three_models.py'),
                    evaluation_wrapper_sha256=wrapper.sha(Path(wrapper.__file__)))
    wrapper.dump(path, protocol)
    assert wrapper.validate_amendment(context.root, context.train)[2] is None
    gate(context).wait(context.evaluator)
    assert wrapper.read(context.evaluator.output / 'parallel_scheduling.json')['amendment_sha256'] is None
    protocol['evaluation_wrapper_sha256'] = 'changed'
    wrapper.dump(path, protocol)
    with pytest.raises(RuntimeError, match='fresh sealed protocol'):
        wrapper.validate_amendment(context.root, context.train)


def test_requires_own_two_epochs_and_report(context):
    wrapper.validate_completed_training(context.train)
    wrapper.dump(context.train / 'train/manifest.json', {'status': 'running', 'counts': {'attempted': 5000}})
    with pytest.raises(RuntimeError, match='both fixed-data training epochs'):
        wrapper.validate_completed_training(context.train)
    wrapper.dump(context.train / 'phase_results/report.json', {'status': 'pending'})
    with pytest.raises(RuntimeError, match='completed training and report'):
        wrapper.validate_completed_training(context.train)


def test_only_instance_wait_method_changes():
    class Evaluation:
        def wait_for_gpu(self): return 'old'
        def command(self): return 'sealed command'
        def collect(self): return 'sealed checkpoint and scoring checks'
        def run(self): return 'sealed model lock and epoch loop'
    instance = Evaluation()
    calls = []
    wrapped = wrapper.bind_reservation_wait(instance, SimpleNamespace(wait=calls.append))
    assert wrapped is instance and set(vars(instance)) == {'wait_for_gpu'}
    wrapped.wait_for_gpu()
    assert calls == [instance]
    assert Evaluation.wait_for_gpu(instance) == 'old'
    for name in ['command', 'collect', 'run']:
        assert getattr(instance, name).__func__ is getattr(Evaluation, name)


def test_wrapper_does_not_construct_benchmark_commands():
    tree = ast.parse(Path(wrapper.__file__).read_text(encoding='utf-8'))
    assigned_attrs = {node.targets[0].attr for node in ast.walk(tree)
                      if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                      and isinstance(node.targets[0].value, ast.Name) and node.targets[0].value.id == 'evaluation'}
    assert assigned_attrs == {'wait_for_gpu'}
