"""Run the sentence-scope experiment after all three routing epoch-two scores are sealed."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_routing_ablation import MODELS, child_env, dump, find_checkpoint, read, replace_args, sha


def add_sentence_option(entry):
    anchors = {
        'return parser': ['parser.add_argument("--sentence-correction", action="store_true")',
                          'return parser'],
        'configuration["source_sha256"] = {': [
            'if args.sentence_correction:',
            '    configuration["sentence_correction"] = True',
            '    source_files.append(REPO / "mvpg_run/claim_feedback/sentence_supervision.py")',
            'configuration["source_sha256"] = {'],
        'skip_fully_positive=args.skip_fully_positive,': ['skip_fully_positive=args.skip_fully_positive,',
                                                         'sentence_correction=args.sentence_correction,'],
    }
    lines = entry.read_text().splitlines()
    for anchor in anchors:
        if sum(line.strip() == anchor for line in lines) != 1:
            raise ValueError(f'Unexpected training entry point {entry}: {anchor}')
    result = []
    for line in lines:
        if line.strip() in anchors:
            indent = line[:len(line) - len(line.lstrip())]
            result.extend(indent + s for s in anchors[line.strip()])
        else:
            result.append(line)
    entry.write_text('\n'.join(result) + '\n')


def setup(root, routing_root):
    payload = root / 'payload'
    for model in MODELS:
        prior = routing_root / model
        directory = root / model
        source = directory / 'source'
        protocol = directory / 'protocol.json'
        if protocol.exists():
            for name, digest in read(protocol)['source_sha256'].items():
                if sha(source / name) != digest:
                    raise ValueError(f'Changed sealed source {model}/{name}')
            continue
        previous = read(prior / 'protocol.json')
        for name, digest in previous['patched_sources'].items():
            if sha(prior / 'source' / name) != digest:
                raise ValueError(f'Changed parent source {model}/{name}')
        shutil.copytree(prior / 'source', source,
                        ignore=shutil.ignore_patterns('__pycache__', '.git', '.env', '*.pyc'))
        files = ['mvpg_run/claim_feedback/online_training.py', 'mvpg_run/claim_feedback/sentence_supervision.py',
                 'tests/test_sentence_supervision.py']
        for name in files:
            shutil.copyfile(payload / Path(name).name, source / name)
        files.append('run/train_faithscore_online.py')
        add_sentence_option(source / files[-1])
        cmd = replace_args(previous['command'], {'--output-dir': directory / 'train'})
        if cmd.count('--skip-fully-positive') != 1 or '--continue-from' in cmd:
            raise ValueError(f'Unexpected parent routing configuration for {model}')
        cmd.remove('--skip-fully-positive')
        cmd.append('--sentence-correction')
        for flag, expected in {'--feedback-routing':'split_nll_kl', '--retention-objective':'reference_kl',
                '--batch-update-schedule':'per_sample_routed', '--rollout-batch-size':'4',
                '--max-attempts':'10000', '--routing-window-size':'100', '--budget-unit':'attempts',
                '--checkpoint-every-attempts':'1000', '--expected-images':'5000'}.items():
            if cmd[cmd.index(flag) + 1] != expected:
                raise ValueError(f'Unexpected {flag} for {model}')
        files += ['mvpg_run/claim_feedback/faithscore_runtime.py', 'run/evaluate_checkpoint.py']
        dump(protocol, dict(control=previous['control'], parent_protocol_sha256=sha(prior / 'protocol.json'),
             command=cmd, epochs=2, evaluation_attempts=[5000], backup_attempts=10000,
             scope='correction labels expanded to exact source sentences; individual all-positive KL',
             source_sha256={name:sha(source/name) for name in files}))


def verify_training(directory):
    manifest = read(directory / 'train/manifest.json')
    if manifest['status'] != 'completed' or manifest['counts']['attempted'] != 10000:
        raise ValueError(f'Incomplete training at {directory}')
    windows = read(directory / 'train/routing_windows.json')['complete_windows']
    if len(windows) != 100 or any(w['counts']['attempted'] != 100 for w in windows):
        raise ValueError('Missing hundred-inference windows')
    counts = dict(correction_answers=0, retention_answers=0, original_negative_tokens=0,
                  sentence_negative_tokens=0, originally_positive_tokens_now_negative=0)
    with (directory / 'train/steps.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['skipped']:
                continue
            alignment = row['alignment']
            if row['update_branch'] == 'correction':
                if alignment.get('supervision_scope') != 'source_sentence':
                    raise ValueError('Correction used non-sentence labels')
                counts['correction_answers'] += 1
                counts['original_negative_tokens'] += alignment['original_negative_tokens']
                counts['sentence_negative_tokens'] += alignment['n_negative_tokens']
                counts['originally_positive_tokens_now_negative'] += alignment['original_positive_tokens_now_negative']
            elif row['update_branch'] == 'retention' and 'supervision_scope' not in alignment:
                counts['retention_answers'] += 1
            else:
                raise ValueError('Unexpected routing or retention alignment')
    if counts['correction_answers'] + counts['retention_answers'] != manifest['counts']['updated']:
        raise ValueError('Update tally does not match training manifest')
    ckpts = {}
    for attempt in (5000, 10000):
        checkpoint = find_checkpoint(directory, attempt)
        if checkpoint is None:
            raise ValueError(f'Missing checkpoint at inference {attempt}')
        ckpts[attempt] = dict(path=str(checkpoint), state_sha256=sha(checkpoint / 'online_state.json'))
    dump(directory / 'training_completed.json',
         dict(checkpoints=ckpts, complete_windows=len(windows), counts=manifest['counts'], diagnostics=counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'routing-root', 'prerequisite'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    root, prerequisite = args.root, args.prerequisite
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = root / 'job_status.json'

        def status(stage, **details):
            dump(status_path, dict(stage=stage, pid=os.getpid(), prerequisite=str(prerequisite),
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **details))

        try:
            status('setup')
            setup(root, args.routing_root)
            for model, (_, python, _, _) in MODELS.items():
                directory = root / model
                with (directory / 'validation.log').open('ab') as log:
                    subprocess.run([python, '-m', 'pytest', '-q', 'tests/test_sentence_supervision.py'],
                        cwd=directory/'source', env=child_env(directory/'source'), stdout=log,
                        stderr=subprocess.STDOUT, check=True)
            status('waiting_for_routing_epoch_02', tested_models=list(MODELS))
            summary = prerequisite / 'summary.json'
            while not summary.exists() or read(summary).get('status') != 'completed':
                # Detect a failed predecessor rather than queueing GPU work against incomplete scores.
                with (prerequisite / 'evaluation.lock').open('r') as previous_lock:
                    try:
                        fcntl.flock(previous_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        if not summary.exists() or read(summary).get('status') != 'completed':
                            raise RuntimeError(f'Routing evaluator stopped before completion: {prerequisite}')
                time.sleep(20)
            completed = read(summary)
            if completed['attempt'] != 10000 or set(completed['models']) != set(MODELS):
                raise ValueError('Incomplete prerequisite model/checkpoint set')
            for model in MODELS:
                directory = root / model
                command = read(directory / 'protocol.json')['command']
                status('training', model=model)
                manifest = directory / 'train/manifest.json'
                if not manifest.exists() or read(manifest).get('status') != 'completed':
                    with (directory / 'train.log').open('ab') as log:
                        subprocess.run(command, cwd=directory/'source', env=child_env(directory/'source'),
                            stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),), check=True)
                verify_training(directory)
            status('evaluating_epoch_01')
            subprocess.run([sys.executable, str(root/'payload/evaluate_ablation_epoch.py'),
                '--root',str(root),'--output',str(root/'epoch_01'),'--attempt','5000'],
                pass_fds=(lock.fileno(),), check=True)
            status('completed', results=str(root/'epoch_01/summary.json'))
        except Exception as exc:
            previous = read(status_path)
            status('failed', failed_stage=previous['stage'], model=previous.get('model'), error=str(exc))
            raise


if __name__ == '__main__':
    main()
