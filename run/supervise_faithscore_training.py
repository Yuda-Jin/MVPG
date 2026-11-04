"""Detached, single-owner COCO preparation and resumable FaithScore training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    value['updated_utc'] = datetime.now(timezone.utc).isoformat()
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-dir', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--repo', default='/root/MVPG')
    parser.add_argument('--max-restarts', type=int, default=3)
    args = parser.parse_args(argv)
    import fcntl
    job, data, repo = map(lambda s: Path(s).resolve(), (args.job_dir, args.data_dir, args.repo))
    job.mkdir(parents=True, exist_ok=True)
    lock = (job/'.supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid())); lock.flush()
    status_path = job/'job_status.json'
    status = {'status':'running', 'supervisor_pid':os.getpid(), 'target_updates':5000,
              'image_count':5000, 'training_dir':str(job/'train'), 'data_dir':str(data),
              'started_utc':datetime.now(timezone.utc).isoformat()}

    def child(command, stage, iteration):
        log_path = job/f'{stage}-{iteration:02d}.log'
        with log_path.open('ab') as log:
            process = subprocess.Popen(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
            status.update(stage=stage, child_pid=process.pid, command=command,
                          restart=iteration, log=str(log_path))
            save(status_path,status)
            while process.poll() is None:
                progress = job/'train/manifest.json' if stage == 'training' else data/'status.json'
                if progress.is_file():
                    try: status['progress'] = json.loads(progress.read_text())
                    except (OSError, ValueError): pass
                save(status_path,status)
                time.sleep(15)
            status['child_exit_code'] = process.returncode
            save(status_path,status)
            return process.returncode

    prepare = [sys.executable,'-u','run/prepare_coco_faithscore_train.py',
        '--captions-json','/root/autodl-tmp/data/eval/coco/annotations/captions_train2014.json',
        '--eval-root','/root/autodl-tmp/data/eval','--output-dir',str(data),
        '--size','5000','--seed','42','--workers','32']
    train = [sys.executable,'-u','run/train_faithscore_online.py',
        '--input',str(data/'images.jsonl'),'--output-dir',str(job/'train'),
        '--model-name','/root/autodl-tmp/cache/llava-v1.5-7b',
        '--verifier-model','/root/autodl-tmp/cache/llava-v1.5-13b',
        '--expected-images','5000','--max-updates','5000','--max-attempts','100000',
        '--checkpoint-every','500','--seed','42','--max-new-tokens','256',
        '--verifier-max-new-tokens','64','--lr','0.001','--max-update-norm','0.001',
        '--env-file',str(repo/'.env'),'--tensorboard','--audit-loss-change','--resume','auto']
    try:
        for iteration in range(args.max_restarts+1):
            if child(prepare,'data_preparation',iteration) == 0: break
            if iteration == args.max_restarts:
                raise RuntimeError('data preparation failed after bounded retries')
            time.sleep(15)
        # The data script verifies all 5000 images even when resuming.
        source_status = json.loads((data/'status.json').read_text())
        if source_status.get('stage') != 'complete' or source_status.get('completed') != 5000:
            raise RuntimeError('training pool is not fully verified')
        for iteration in range(args.max_restarts+1):
            code = child(train,'training',iteration)
            manifest_path = job/'train/manifest.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
            if code == 0 and manifest.get('status') == 'completed' and manifest.get('counts',{}).get('updated') == 5000:
                status.update(status='completed',stage='finished',progress=manifest)
                save(status_path,status)
                return 0
            if manifest.get('status') == 'target_not_reached':
                raise RuntimeError('finite attempt budget exhausted before 5000 updates')
            if iteration == args.max_restarts:
                raise RuntimeError('training failed after bounded retries; inspect the retained logs')
            # Resume only sealed checkpoints; never publish a partial adapter.
            time.sleep(30)
    except BaseException as exc:
        status.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        save(status_path,status)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
