"""Start/resume the public-checkpoint queue; isolate Qwen's dependencies."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from mvpg_run.comparison_reproduction import atomic_json,read_json
from run.evaluate_checkpoint import run_lock


@contextmanager
def supervisor_lock(directory, *, wait=False):
    """An optional recovery pass waits outside the active supervisor's lock."""
    announced = False
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(run_lock(directory))
                break
            except ValueError:
                if not wait:
                    raise
                if not announced:
                    print('Waiting for the active comparison supervisor to finish before resuming unfinished jobs.', flush=True)
                    announced = True
                time.sleep(30)
        yield


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=Path('/root/autodl-tmp/data/eval'))
    p.add_argument('--cache-root',type=Path,default=Path('/root/autodl-tmp/cache/released-baselines'))
    p.add_argument('--qwen-env',type=Path,default=Path('/root/autodl-tmp/envs/mvpg-qwen-release'))
    p.add_argument('--env-file',type=Path,default=REPO/'.env')
    p.add_argument('--endpoint',default='https://hf-mirror.com')
    p.add_argument('--wait',action='store_true',help='Wait for an active supervisor, then resume unfinished jobs once.')
    args=p.parse_args(argv)
    root=args.output_dir.resolve();details=root/'details';details.mkdir(parents=True,exist_ok=True)
    supervisor=details/'supervisor';supervisor.mkdir(exist_ok=True)
    with supervisor_lock(supervisor, wait=args.wait):
        if not (details/'plan.json').is_file():raise ValueError('Prepare the comparison plan first.')
        status=supervisor/'status.json'
        atomic_json(status,{'status':'starting','pid':os.getpid(),'started_at_unix':time.time()})
        env=dict(os.environ)
        env.update(HF_ENDPOINT=args.endpoint,HF_HUB_DOWNLOAD_TIMEOUT='600',HF_HUB_ETAG_TIMEOUT='60',
                   HF_HOME='/root/autodl-tmp/cache/huggingface',XDG_CACHE_HOME='/root/autodl-tmp/cache',
                   PIP_CACHE_DIR='/root/autodl-tmp/cache/pip',TOKENIZERS_PARALLELISM='false')
        qpython=args.qwen_env/'bin/python'
        if not qpython.is_file():
            subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(args.qwen_env)],check=True)
        setup_log=(supervisor/'qwen_environment.log').open('a',encoding='utf-8')
        # These versions expose the native Qwen2.5-VL architecture; only this
        # isolated venv receives the newer packages, leaving mvpg untouched.
        install=subprocess.Popen([str(qpython),'-m','pip','install','--disable-pip-version-check',
            'transformers==4.51.3','peft==0.15.2','accelerate==1.6.0'],
            env=env,stdout=setup_log,stderr=subprocess.STDOUT,cwd=REPO)
        plan=read_json(details/'plan.json')
        llava=[j['id'] for j in plan['jobs'] if j['spec']['backend']=='llava15']
        qwen=[j['id'] for j in plan['jobs'] if j['spec']['backend']=='qwen25vl']
        common=[sys.executable,'-u',str(REPO/'run/reproduce_comparison.py'),'run',
                '--output-dir',str(root),'--data-root',str(args.data_root),'--cache-root',str(args.cache_root),
                '--env-file',str(args.env_file),'--endpoint',args.endpoint,
                '--llava-python',sys.executable,'--qwen-python',str(qpython)]
        with (supervisor/'queue.log').open('a',encoding='utf-8') as log:
            atomic_json(status,{'status':'running_llava','pid':os.getpid(),'qwen_install_pid':install.pid,
                                'llava_jobs':llava,'qwen_jobs':qwen})
            left=subprocess.run([*common,'--jobs',','.join(llava)],env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            code=install.wait();setup_log.close()
            if code==0:
                atomic_json(status,{'status':'running_qwen','pid':os.getpid(),'llava_exit_code':left.returncode})
                right=subprocess.run([*common,'--jobs',','.join(qwen)],env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                right_code=right.returncode
            else:
                right_code=code
                log.write('Qwen isolated environment setup failed; Qwen jobs remain pending.\n')
        final=read_json(details/'plan.json')
        ok=all(j['status']=='completed' for j in final['jobs'])
        atomic_json(status,{'status':'completed' if ok else 'incomplete','pid':os.getpid(),
                            'finished_at_unix':time.time(),'llava_exit_code':left.returncode,
                            'qwen_exit_code':right_code})
        return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
