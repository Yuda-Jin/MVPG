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
from urllib.parse import urlsplit

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from mvpg_run.comparison_reproduction import atomic_json,read_json,TERMINAL_JOB_STATUSES
from run.evaluate_checkpoint import run_lock
from run.evaluate_retention import load_environment


def academic_turbo_environment(environment, judge_host, *, source_path=Path('/etc/network_turbo')):
    """Import only proxy/CA settings; never log or persist the sourced environment."""
    if not source_path.is_file():
        raise ValueError('AutoDL academic acceleration script is missing')
    result = subprocess.run(['bash', '-c', 'source "$1" >/dev/null 2>&1 && env -0',
                             'mvpg-network-turbo', str(source_path)], env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError('Could not enable AutoDL academic acceleration')
    sourced = dict(os.fsdecode(item).split('=', 1) for item in result.stdout.split(b'\0') if b'=' in item)
    keys = ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY',
            'no_proxy', 'NO_PROXY', 'REQUESTS_CA_BUNDLE', 'SSL_CERT_FILE')
    updated = dict(environment)
    updated.update({key: sourced[key] for key in keys if key in sourced})
    if not (updated.get('https_proxy') or updated.get('HTTPS_PROXY')):
        raise ValueError('Academic acceleration did not configure an HTTPS proxy')
    bypass = [part.strip() for key in ('no_proxy', 'NO_PROXY')
              for part in updated.get(key, '').split(',') if part.strip()]
    if judge_host:
        bypass.append(judge_host)
    updated['no_proxy'] = updated['NO_PROXY'] = ','.join(dict.fromkeys(bypass))
    return updated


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
    p.add_argument('--batch-size',type=int,default=16,help='Maximum generation batch size passed to each model.')
    p.add_argument('--endpoint',default=None)
    p.add_argument('--network-turbo',action='store_true',help='Enable AutoDL academic acceleration and bypass the judge API host.')
    p.add_argument('--wait',action='store_true',help='Wait for an active supervisor, then resume unfinished jobs once.')
    args=p.parse_args(argv)
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    args.endpoint = args.endpoint or ('https://huggingface.co' if args.network_turbo else 'https://hf-mirror.com')
    root=args.output_dir.resolve();details=root/'details';details.mkdir(parents=True,exist_ok=True)
    supervisor=details/'supervisor';supervisor.mkdir(exist_ok=True)
    with supervisor_lock(supervisor, wait=args.wait):
        if not (details/'plan.json').is_file():raise ValueError('Prepare the comparison plan first.')
        status=supervisor/'status.json'
        atomic_json(status,{'status':'starting','pid':os.getpid(),'started_at_unix':time.time()})
        env=dict(os.environ)
        network={'academic_turbo':args.network_turbo,'endpoint':args.endpoint}
        if args.network_turbo:
            settings=load_environment(args.env_file)
            judge_host=urlsplit(settings.get('OPENAI_ENDPOINT') or settings.get('OPENAI_BASE_URL') or 'https://api.openai.com').hostname
            env=academic_turbo_environment(env,judge_host)
            network['judge_proxy_bypass']=judge_host
            print('Academic acceleration enabled for public model downloads; judge API host bypasses the proxy.',flush=True)
        atomic_json(supervisor/'network.json',network)
        env.update(HF_ENDPOINT=args.endpoint,HF_HUB_DOWNLOAD_TIMEOUT='600',HF_HUB_ETAG_TIMEOUT='60',
                   HF_HOME='/root/autodl-tmp/cache/huggingface',XDG_CACHE_HOME='/root/autodl-tmp/cache',
                   PIP_CACHE_DIR='/root/autodl-tmp/cache/pip',TOKENIZERS_PARALLELISM='false')
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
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
                '--batch-size',str(args.batch_size),
                '--llava-python',sys.executable,'--qwen-python',str(qpython)]
        with (supervisor/'queue.log').open('a',encoding='utf-8') as log:
            atomic_json(status,{'status':'running_llava','pid':os.getpid(),'qwen_install_pid':install.pid,
                                'llava_jobs':llava,'qwen_jobs':qwen,'batch_size':args.batch_size,
                                'object_mode':plan.get('object_mode','gpt')})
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
        ok=all(j['status'] in TERMINAL_JOB_STATUSES for j in final['jobs'])
        skipped=[j['id'] for j in final['jobs'] if j['status']=='skipped_user']
        outcome=('completed_with_skips' if skipped else 'completed') if ok else 'incomplete'
        atomic_json(status,{'status':outcome,'pid':os.getpid(),'skipped_by_user':skipped,
                            'finished_at_unix':time.time(),'llava_exit_code':left.returncode,
                            'qwen_exit_code':right_code})
        return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
