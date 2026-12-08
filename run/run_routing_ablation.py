"""Three online controls with only the fully-positive retention branch disabled.

Runs two inference epochs, evaluates exactly epoch one, and retains epoch two.
Uses the original batch-four inference and per-answer modulated optimizer path.
GPU jobs overlap only when their reserved peak budgets fit with 8 GiB headroom.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time

CONTROLS = Path('/root/autodl-tmp/output/mvpg_routedkl_experiments')
MODELS = {
    'llava7b': ('per_sample_purekl_coco7b_2epoch_20261111', '/root/miniconda3/envs/mvpg/bin/python', 52, 28),
    'llava13b': ('per_sample_purekl_coco13b_2epoch_20261110', '/root/miniconda3/envs/mvpg/bin/python', 72, 40),
    'qwen25vl7b': ('per_sample_purekl_coco_qwen25vl7b_2epoch_20261111', '/root/autodl-tmp/envs/mvpg-qwen-release/bin/python', 60, 52),
}
CONTROL_TRAIN_SHA = '5e121fceb699d273228e31815d870c1da2e8ee7413885414a2e66d42864e8e7c'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def dump(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)


def replace_args(args, values):
    args = list(args)
    for key, value in values.items():
        if key in args:
            args[args.index(key) + 1] = str(value)
        else:
            args += [key, str(value)]
    return args


def patch_entry(text):
    # Preserve each family's original loader, verifier, processor and runtime.
    lines = text.splitlines()
    expected = ('return parser', 'if args.retention_objective is not None:',
                'retention_objective=args.retention_objective,')
    assert all(sum(line.strip() == target for line in lines) == 1 for target in expected)
    output = []
    for line in lines:
        indent = line[:len(line) - len(line.lstrip())]
        if line.strip() == expected[0]:
            output.append(indent + 'parser.add_argument("--skip-fully-positive", action="store_true")')
        elif line.strip() == expected[1]:
            output += [indent + 'if args.skip_fully_positive:',
                       indent + '    configuration["skip_fully_positive"] = True']
        output.append(line)
        if line.strip() == expected[2]:
            output.append(indent + 'skip_fully_positive=args.skip_fully_positive,')
    return '\n'.join(output) + '\n'


def setup(root, payload):
    for key, (control_name, python, train_gib, eval_gib) in MODELS.items():
        p = root / key
        if (p / 'protocol.json').exists():
            protocol = read(p / 'protocol.json')
            for name, digest in protocol['patched_sources'].items():
                if sha(p / 'source' / name) != digest:
                    raise ValueError('A sealed experiment source changed: ' + str(p / 'source' / name))
            continue
        control = CONTROLS / control_name
        source = p / 'source'
        if source.exists():
            raise ValueError('Incomplete setup directory needs inspection: ' + str(source))
        before = control / 'source/mvpg_run/claim_feedback/online_training.py'
        if sha(before) != CONTROL_TRAIN_SHA:
            raise ValueError('Control training implementation differs from audited main protocol')
        shutil.copytree(control / 'source', source,
                        ignore=shutil.ignore_patterns('__pycache__', '.git', '.env', '*.pyc'))
        shutil.copy2(payload / 'online_training.py', source / 'mvpg_run/claim_feedback/online_training.py')
        entry = source / 'run/train_faithscore_online.py'
        entry.write_text(patch_entry(entry.read_text()), encoding='utf-8')
        shutil.copy2(payload / 'evaluate_checkpoint.py', source / 'run/evaluate_checkpoint.py')
        for test in ('test_routing_ablation.py', 'test_faithscore_batched_online_training.py',
                     'test_faithscore_online_training.py', 'test_answer_routed_training.py'):
            (source / 'tests').mkdir(exist_ok=True)
            shutil.copy2(payload / test, source / 'tests' / test)
        control_protocol = read(control / 'experiment_protocol.json')
        if 'command' in control_protocol:
            cmd = control_protocol['command']
            i = next(i for i, v in enumerate(cmd) if v.endswith('train_faithscore_online.py'))
            args = cmd[i + 1:]
        else:
            args = control_protocol['common_arguments']
        args = replace_args(args, {'--output-dir': p / 'train', '--max-attempts': 10000,
                                   '--budget-unit': 'attempts', '--resume': 'auto',
                                   '--init-checkpoint': control / 'pilot/checkpoint-000000'})
        assert '--continue-from' not in args and '--skip-fully-positive' not in args
        args += ['--skip-fully-positive']
        names = ('mvpg_run/claim_feedback/online_training.py', 'run/train_faithscore_online.py',
                 'run/evaluate_checkpoint.py')
        dump(p / 'protocol.json', {
            'name': 'routing_ablation_skip_fully_positive', 'control': str(control),
            'control_training_sha256': CONTROL_TRAIN_SHA,
            'control_protocol_sha256': sha(control / 'experiment_protocol.json'),
            'patched_sources': {n: sha(source / n) for n in names},
            'command': [python, '-u', 'run/train_faithscore_online.py', *args],
            'only_method_change': 'fully-supported answers skip instead of individual frozen-base KL',
            'correction': 'unchanged positive/negative NLL gradient modulation',
            'epochs': 2, 'target_inferences': 10000, 'evaluation_attempts': [5000],
            'backup_attempts': 10000, 'pilot_attempts': 16,
            'pilot_reused_for_training': False, 'window_denominator': '100 image inferences including skips',
            'train_reserved_gib': train_gib, 'evaluation_reserved_gib': eval_gib,
        })


def child_env(source):
    env = dict(os.environ)
    env.update(PYTHONPATH=str(source), OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return env


def find_checkpoint(p, attempted):
    matches = []
    for checkpoint in (p / 'train').glob('checkpoint-*'):
        state_path = checkpoint / 'online_state.json'
        if state_path.exists() and read(state_path)['counts']['attempted'] == attempted:
            matches.append(checkpoint)
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f'Ambiguous checkpoint at inference {attempted}: {matches}')
    checkpoint = matches[0]
    state = read(checkpoint / 'online_state.json')
    for name, digest in state['files'].items():
        if sha(checkpoint / name) != digest:
            raise ValueError('Checkpoint integrity failed: ' + str(checkpoint / name))
    return checkpoint


def validate_pilot(p):
    rows = [json.loads(s) for s in (p / 'pilot/steps.jsonl').read_text().splitlines() if s.strip()]
    corrected = [r for r in rows if not r['skipped']]
    positives = [r for r in rows if r['reason'] == 'all_positive_ablation']
    if len(rows) != 16 or not corrected or not positives:
        raise ValueError('Pilot must observe both a modulated correction and a skipped full-positive answer')
    assert all(r['update_branch'] == 'correction' and r['mode'] == 'modulated' for r in corrected)
    assert all(r['skipped'] and r['update_branch'] == 'skip' for r in positives)
    assert not any(r['update_branch'] == 'retention' for r in rows)
    manifest = read(p / 'pilot/manifest.json')
    assert manifest['counts']['optimizer_steps'] == len(corrected)
    dump(p / 'pilot_validation.json', {'passed': True, 'attempted': len(rows),
        'correction_updates': len(corrected), 'full_positive_skips': len(positives),
        'retention_updates': 0, 'formal_training_restarts_from_control_zero_adapter': True})


def validate_training(p):
    manifest = read(p / 'train/manifest.json')
    if manifest['status'] != 'completed' or manifest['counts']['attempted'] != 10000:
        raise ValueError('Two inference epochs did not complete')
    assert manifest['routing_counts']['retention_updates'] == 0
    windows = read(p / 'train/routing_windows.json')['complete_windows']
    assert len(windows) == 100 and all(w['counts']['attempted'] == 100 for w in windows)
    checkpoint = find_checkpoint(p, 10000)
    assert checkpoint is not None
    dump(p / 'training_completed.json', {'counts': manifest['counts'],
        'routing_counts': manifest['routing_counts'], 'complete_windows': len(windows),
        'backup_checkpoint': str(checkpoint), 'backup_state_sha256': sha(checkpoint / 'online_state.json')})


def validate_evaluation(p):
    result = read(p / 'epoch_01/results.json')
    if result.get('status') != 'completed':
        raise ValueError('Epoch-one evaluation did not complete')
    selected = read(p / 'evaluation_checkpoint.json')
    checkpoint = find_checkpoint(p, 5000)
    assert str(checkpoint) == selected['checkpoint']
    # Store immutable result and checkpoint identities for later reporting.
    dump(p / 'evaluation_completed.json', {'attempted': 5000, 'checkpoint': str(checkpoint),
        'state_sha256': sha(checkpoint / 'online_state.json'),
        'results_sha256': sha(p / 'epoch_01/results.json'), 'status': 'completed'})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--payload', type=Path, required=True)
    ap.add_argument('--setup-only', action='store_true')
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    lock = (a.root / 'job.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    setup(a.root, a.payload)
    if a.setup_only:
        return
    active = {}
    failed = {}

    def can_start(gib):
        total, free = map(int, subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.total,memory.free', '--format=csv,noheader,nounits'],
            text=True).strip().split(','))
        reserved = sum(job['gib'] for job in active.values())
        return (reserved + gib + 8) * 1024 <= total and (gib + 8) * 1024 <= free

    def launch(key, stage, command, gib):
        p = a.root / key
        log = (p / (stage + '.log')).open('ab')
        process = subprocess.Popen(command, cwd=p / 'source', env=child_env(p / 'source'),
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True)
        active[(key, stage)] = dict(process=process, log=log, gib=gib, started=time.time())
        dump(p / (stage + '_process.json'), {'pid': process.pid, 'stage': stage,
             'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'command': command})

    try:
        while True:
            for (key, stage), job in list(active.items()):
                code = job['process'].poll()
                if code is None:
                    continue
                job['log'].close()
                del active[(key, stage)]
                p = a.root / key
                try:
                    if code != 0:
                        raise RuntimeError(f'{stage} exited with status {code}; inspect {p / (stage + ".log")}')
                    if stage == 'pilot':
                        validate_pilot(p)
                    elif stage == 'train':
                        validate_training(p)
                    else:
                        validate_evaluation(p)
                except Exception as exc:
                    failed[key] = {'stage': stage, 'error': str(exc)}
                    dump(p / 'failure.json', failed[key])

            # One training/pilot actor at a time; same batch-four parallel strategy as controls.
            # Epoch-one evaluation can overlap later training once a sealed 5000-attempt snapshot exists.
            for key, (_, python, train_gib, eval_gib) in MODELS.items():
                if key in failed:
                    continue
                p = a.root / key
                command = read(p / 'protocol.json')['command']
                if not (p / 'pilot_validation.json').exists():
                    if not any(s in ('pilot', 'train') for _, s in active) and can_start(train_gib):
                        launch(key, 'pilot', replace_args(command, {
                            '--output-dir': p / 'pilot', '--max-attempts': 16,
                            '--checkpoint-every-attempts': 4, '--log-every': 1}), train_gib)
                    break
                if not (p / 'training_completed.json').exists():
                    manifest = p / 'train/manifest.json'
                    if manifest.exists() and read(manifest).get('status') == 'completed':
                        validate_training(p)
                    elif not any(s in ('pilot', 'train') for _, s in active) and can_start(train_gib):
                        launch(key, 'train', command, train_gib)
                    break

            for key, (_, python, train_gib, eval_gib) in MODELS.items():
                p = a.root / key
                if key in failed or (key, 'evaluate_epoch_01') in active or (p / 'evaluation_completed.json').exists():
                    continue
                if not can_start(eval_gib):
                    continue
                checkpoint = find_checkpoint(p, 5000)
                if checkpoint is None:
                    continue
                result = p / 'epoch_01/results.json'
                if result.exists() and read(result).get('status') == 'completed':
                    validate_evaluation(p)
                    continue
                dump(p / 'evaluation_checkpoint.json', {'attempted': 5000, 'checkpoint': str(checkpoint),
                     'state_sha256': sha(checkpoint / 'online_state.json')})
                command = [python, '-u', 'run/evaluate_retention.py', '--checkpoint', str(checkpoint),
                           '--single-checkpoint', '--output-dir', str(p / 'epoch_01'),
                           '--data-root', '/root/autodl-tmp/data/eval', '--env-file', '/root/MVPG/.env',
                           '--batch-size', '4', '--object-mode', 'local', '--no-register']
                launch(key, 'evaluate_epoch_01', command, eval_gib)

            completed = [k for k in MODELS if (a.root / k / 'training_completed.json').exists()
                         and (a.root / k / 'evaluation_completed.json').exists()]
            stage = ('completed' if len(completed) == len(MODELS) else
                     'failed' if not active and len(completed) + len(failed) == len(MODELS) else 'running')
            dump(a.root / 'job_status.json', {
                'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'pid': os.getpid(),
                'stage': stage, 'active': [{'model': k, 'stage': s, 'pid': v['process'].pid,
                    'reserved_gib': v['gib']} for (k, s), v in active.items()],
                'completed_models': completed, 'failures': failed, 'headroom_gib': 8,
            })
            if stage in ('completed', 'failed'):
                return
            time.sleep(15)
    finally:
        lock.close()


if __name__ == '__main__':
    main()
