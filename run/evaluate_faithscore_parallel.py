"""Run a sealed epoch evaluator under the three-model queue's GPU reservation.

Only the global-idle waiting policy is replaced. Checkpoint identification,
benchmark commands, scoring, report validation, and per-model locks remain the
methods of the original, hash-verified evaluator.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType


MODELS = ('llava7b', 'llava13b', 'qwen25vl7b')
AMENDMENT_SCHEMA = 'mvpg_faithscore_parallel_evaluation_amendment_v1'
POLICY = 'per_model_training_complete_memory_budgeted_evaluation'
MARGIN_MIB = 8 * 1024


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu_memory():
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.total,memory.free,memory.used',
         '--format=csv,noheader,nounits'], text=True)
    total, free, used = [int(item.strip()) for item in raw.splitlines()[0].split(',')]
    return {'total_mib': total, 'free_mib': free, 'used_mib': used}


def validate_paths(queue_root, training_root, source, key):
    queue_root, training_root, source = (Path(p).resolve() for p in (queue_root, training_root, source))
    require(key in MODELS and training_root == queue_root / key, 'Model directory is outside the queue')
    require(source == training_root / 'source', 'Evaluator source must be the sealed model source')
    return queue_root, training_root, source


def validate_amendment(queue_root, training_root):
    protocol = read(training_root / 'experiment_protocol.json')
    amendment_path = queue_root / 'scheduling_amendment.json'
    supervisor_sha = sha(queue_root / 'run_faithscore_offline_three_models.py')
    wrapper_sha = sha(Path(__file__).resolve())
    amendment = read(amendment_path) if amendment_path.is_file() else None
    if amendment is not None:
        require(amendment.get('schema') == AMENDMENT_SCHEMA and amendment.get('policy') == POLICY,
                'Missing the authorized parallel-evaluation scheduling amendment')
        require(amendment.get('wrapper_sha256') == wrapper_sha,
                'Parallel evaluator wrapper differs from the scheduling amendment')
        require(amendment.get('updated_supervisor_sha256') == supervisor_sha,
                'Queue supervisor differs from the scheduling amendment')
        require(protocol.get('supervisor_sha256') == amendment.get('original_supervisor_sha256'),
                'Scheduling amendment does not match the sealed original supervisor')
    else:
        require(protocol.get('evaluation_schedule') == POLICY,
                'Existing serial protocol needs an explicit scheduling amendment')
        require(protocol.get('supervisor_sha256') == supervisor_sha
                and protocol.get('evaluation_wrapper_sha256') == wrapper_sha,
                'Parallel scheduling code differs from the fresh sealed protocol')
    evaluator = training_root / 'evaluate_epochs.py'
    require(protocol.get('evaluator_sha256') == sha(evaluator), 'Sealed epoch evaluator changed')
    return evaluator, protocol, amendment


def validate_completed_training(training_root):
    for phase in ('train', 'report'):
        result = read(training_root / 'phase_results' / (phase + '.json'))
        require(result.get('status') == 'completed', 'Evaluation requires completed training and report')
    manifest = read(training_root / 'train/manifest.json')
    require(manifest.get('status') == 'completed' and manifest.get('counts', {}).get('attempted') == 10000,
            'Evaluation requires both fixed-data training epochs to be complete')


def phase_parent_matches(pid, queue_root, key, *, proc_root=Path('/proc')):
    try:
        proc = proc_root / str(pid)
        state = (proc / 'stat').read_text().split(') ', 1)[1].split()[0]
        arguments = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        if state == 'Z' or str(queue_root / 'run_faithscore_offline_three_models.py') not in arguments:
            return False
        return all(option in arguments and arguments.index(option) + 1 < len(arguments)
                   and arguments[arguments.index(option) + 1] == expected
                   for option, expected in (('--root', str(queue_root)), ('--phase', 'evaluate'), ('--model-key', key)))
    except (OSError, IndexError):
        return False


class ReservationGate:
    def __init__(self, queue_root, training_root, key, *, parent_pid=None,
                 read_gpu=None, parent_matches=None, sleep=None, monotonic=None,
                 registration_timeout=15.0):
        self.root, self.training_root, self.key = Path(queue_root), Path(training_root), key
        self.parent_pid = os.getppid() if parent_pid is None else parent_pid
        self.read_gpu = gpu_memory if read_gpu is None else read_gpu
        self.parent_matches = phase_parent_matches if parent_matches is None else parent_matches
        self.sleep = time.sleep if sleep is None else sleep
        self.monotonic = time.monotonic if monotonic is None else monotonic
        self.deadline = self.monotonic() + registration_timeout
        self.registered = False
        self.admissions = []

    def reservation(self):
        # The scheduler writes its reservation just after spawning the phase.
        # Only that initial registration race may wait; a lost reservation fails.
        while True:
            require(self.parent_matches(self.parent_pid, self.root, self.key),
                    'Evaluation phase parent exited or its identity changed')
            queue = read(self.root / 'queue_state.json')
            active = queue.get('active', {})
            entry = active.get(self.key)
            if entry is not None:
                require(entry.get('phase') == 'evaluate' and entry.get('pid') == self.parent_pid,
                        'Evaluation has no matching phase reservation')
                required = entry.get('reserved_mib')
                require(type(required) is int and required > 0, 'Evaluation reservation must be positive')
                require(all(type(item.get('reserved_mib')) is int and item['reserved_mib'] >= 0
                            for item in active.values()), 'Queue contains an invalid memory reservation')
                self.registered = True
                return required, sum(item['reserved_mib'] for item in active.values())
            require(not self.registered and self.monotonic() < self.deadline,
                    'Evaluation is not registered in the memory-budgeted queue')
            self.sleep(0.1)

    def wait(self, evaluation):
        while True:
            required, reserved = self.reservation()
            gpu = self.read_gpu()
            require(reserved <= gpu['total_mib'] - MARGIN_MIB,
                    'Queue reservations exceed GPU capacity and safety margin')
            if gpu['free_mib'] >= required + MARGIN_MIB:
                record = {'checked_utc': now(), 'reserved_mib': required,
                          'all_active_reserved_mib': reserved, 'gpu': gpu}
                self.admissions.append(record)
                dump(evaluation.output / 'parallel_scheduling.json', {
                    'schema': 'mvpg_faithscore_parallel_evaluation_admissions_v1', 'policy': POLICY,
                    'queue_root': str(self.root), 'model_key': self.key, 'phase_pid': self.parent_pid,
                    'wrapper_pid': os.getpid(), 'margin_mib': MARGIN_MIB,
                    'sealed_evaluator_sha256': sha(self.training_root / 'evaluate_epochs.py'),
                    'amendment_sha256': (sha(self.root / 'scheduling_amendment.json')
                                         if (self.root / 'scheduling_amendment.json').is_file() else None),
                    'experiment_protocol_sha256': sha(self.training_root / 'experiment_protocol.json'),
                    'admissions': self.admissions,
                    'unchanged': 'checkpoint identity, benchmark commands, generation and scoring protocols, locks'})
                return
            evaluation.status('waiting_for_gpu', required_free_mib=required + MARGIN_MIB,
                              free_mib=gpu['free_mib'], scheduling_policy=POLICY)
            self.sleep(5)


def load_evaluator(path, source):
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location('sealed_faithscore_epoch_evaluation', path)
    require(spec is not None and spec.loader is not None, 'Cannot load sealed epoch evaluator')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind_reservation_wait(evaluation, gate):
    def wait_for_gpu(self):
        gate.wait(self)
    evaluation.wait_for_gpu = MethodType(wait_for_gpu, evaluation)
    return evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--queue-root', type=Path, required=True)
    parser.add_argument('--model-key', choices=MODELS, required=True)
    args = parser.parse_args(argv)
    root, training_root, source = validate_paths(args.queue_root, args.training_root, args.source, args.model_key)
    evaluator_path, _, _ = validate_amendment(root, training_root)
    validate_completed_training(training_root)
    gate = ReservationGate(root, training_root, args.model_key)
    gate.reservation()
    module = load_evaluator(evaluator_path, source)
    evaluation = module.EpochEvaluation(training_root, training_root / 'epoch_evaluation', source)
    bind_reservation_wait(evaluation, gate).run()


if __name__ == '__main__':
    main()
