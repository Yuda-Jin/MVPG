"""Evaluate a fixed inference epoch on three model snapshots using their own scorer."""
import argparse
import concurrent.futures
import fcntl
from pathlib import Path
import subprocess

from run_routing_ablation import MODELS, child_env, dump, find_checkpoint, read, sha


def evaluate(root, output, model, attempt):
    experiment = root / model
    checkpoint = find_checkpoint(experiment, attempt)
    if checkpoint is None:
        raise ValueError(f"No sealed checkpoint at {attempt} for {model}")
    destination = output / model
    destination.mkdir(parents=True, exist_ok=True)
    python = MODELS[model][1]
    source = experiment / 'source'
    command = [python, '-u', 'run/evaluate_retention.py', '--checkpoint', str(checkpoint),
               '--single-checkpoint', '--output-dir', str(destination), '--data-root',
               '/root/autodl-tmp/data/eval', '--env-file', '/root/MVPG/.env', '--batch-size',
               '4', '--object-mode', 'local', '--no-register']
    with (output / f'{model}.log').open('ab') as log:
        subprocess.run(command, cwd=source, env=child_env(source), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    result = read(destination / 'results.json')
    row, = result['checkpoints']
    assert result['status'] == 'completed' and row['attempted'] == attempt
    assert Path(row['checkpoint']) == checkpoint
    stages = read(destination / 'details/status.json')['stages']
    expected = {'qa_generate','qa_review','qa_score','mmhal_generate','mmhal_score',
                'pope_generate','pope_score','amber_generate','amber_score','object_generate','object_score_local'}
    assert {key.split('/')[-1] for key in stages} == expected and len(stages) == len(expected)
    for stage in stages.values():
        assert stage['status'] == 'completed' and stage['exit_code'] == 0
        for path, digest in stage.get('outputs_sha256', {}).items():
            assert sha(Path(path)) == digest, path
    assert {k:v['count'] for k,v in row['response_lengths'].items()} == {
        'qa':90, 'mmhal':96, 'pope':3000, 'amber':1004, 'object':300}
    return dict(row, state_sha256=sha(checkpoint/'online_state.json'), stages=len(stages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = args.output / 'summary.json'
        state = read(summary) if summary.exists() else {'attempt':args.attempt,'models':{}}
        assert state['attempt'] == args.attempt
        # LLaVA evaluations reserve 28 + 40 GiB; Qwen can use nearly the entire card.
        for group in [('llava7b','llava13b'), ('qwen25vl7b',)]:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(group)) as executor:
                jobs = {executor.submit(evaluate,args.root,args.output,m,args.attempt):m
                        for m in group if m not in state['models']}
                for done in concurrent.futures.as_completed(jobs):
                    state['models'][jobs[done]] = done.result()
                    dump(summary,state)
        state['status'] = 'completed'
        dump(summary,state)


if __name__ == '__main__':
    main()
