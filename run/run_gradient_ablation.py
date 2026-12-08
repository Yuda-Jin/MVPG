"""Online three-model signed-loss ablation; two training epochs, epoch-one evaluation.

Copies each online control's source and exact arguments. Only correction geometry
changes; retention still uses the original pure-KL path. Never edits a control.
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
import sys
import time

CONTROLS = Path('/root/autodl-tmp/output/mvpg_routedkl_experiments')
MODELS = {
 'llava7b': ('per_sample_purekl_coco7b_2epoch_20261111', '/root/miniconda3/envs/mvpg/bin/python', 48),
 'llava13b': ('per_sample_purekl_coco13b_2epoch_20261110', '/root/miniconda3/envs/mvpg/bin/python', 70),
 'qwen25vl7b': ('per_sample_purekl_coco_qwen25vl7b_2epoch_20261111', '/root/autodl-tmp/envs/mvpg-qwen-release/bin/python', 60),
}

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, d):
 p.parent.mkdir(parents=True, exist_ok=True)
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False));tmp.replace(p)

def patch_training(text):
 replacements={
  'settings = dict(mode="modulated",':'settings = dict(mode="fixed_correction_pure_kl",',
  'correction_objective="positive_nll_and_negative_nll_ascent_with_modulation"':'correction_objective="positive_nll_minus_negative_nll_without_modulation"',
  'response_direction(backend.model, pos, neg, mode="modulated",':'response_direction(backend.model, pos, neg, mode="fixed" if branch == "correction" else "modulated",',
  'response_step(backend.model, pos, neg, mode="modulated",':'response_step(backend.model, pos, neg, mode="fixed" if branch == "correction" else "modulated",',
 }
 for old,new in replacements.items():
  if text.count(old)!=1: raise ValueError('Unexpected control source: '+old)
  text=text.replace(old,new)
 return text

def replace_args(args, replacements):
 args=list(args)
 for k,v in replacements.items():
  if k in args:
   i=args.index(k);args[i+1]=str(v)
  else:args += [k,str(v)]
 return args

def setup(root, payload):
 for key,(name,python,gib) in MODELS.items():
  p=root/key;control=CONTROLS/name;p.mkdir(parents=True,exist_ok=True)
  if (p/'protocol.json').exists():continue
  source=p/'source'
  shutil.copytree(control/'source',source,ignore=shutil.ignore_patterns('__pycache__','.git','.env','*.pyc'))
  training=source/'mvpg_run/claim_feedback/online_training.py'
  before=sha(training);training.write_text(patch_training(training.read_text()))
  # Native-family metadata discovery fix already used in the current project.
  # This affects evaluation dispatch only, never training or scoring prompts.
  checkpoint=source/'run/evaluate_checkpoint.py'
  checkpoint_before=sha(checkpoint)
  shutil.copy2(payload/'evaluate_checkpoint.py',checkpoint)
  protocol=read(control/'experiment_protocol.json')
  if 'command' in protocol:
   cmd=protocol['command'];i=next(i for i,x in enumerate(cmd) if x.endswith('train_faithscore_online.py'));args=cmd[i+1:]
  else:args=protocol['common_arguments']
  args=replace_args(args,{'--output-dir':p/'train','--max-attempts':10000,'--budget-unit':'attempts',
   '--init-checkpoint':control/'pilot/checkpoint-000000','--resume':'auto'})
  assert '--continue-from' not in args
  command=[python,'-u','run/train_faithscore_online.py',*args]
  dump(p/'protocol.json',{'name':'gradient_ablation','control':str(control),'command':command,
   'epochs':2,'evaluation_attempts':[5000],'source_before':before,'source_after':sha(training),
   'evaluation_metadata_before':checkpoint_before,'evaluation_metadata_after':sha(checkpoint),
   'objective':'beta * positive_NLL - alpha * negative_NLL',
   'disabled':['correction gradient projection','coefficient backoff','correction/positive direction guards'],
   'unchanged':['per-sample pure KL','AdamW','actual update norm cap','online rollout and feedback','input images','initial weights'],
   'control_protocol_sha256':sha(control/'experiment_protocol.json'),'gpu_required_gib':gib})

def env(source):
 e=dict(os.environ);e.update(PYTHONPATH=str(source),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
  TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
 return e

def status(root,**kw):
 dump(root/'job_status.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),**kw})

def wait_memory(root,key,gib):
 while True:
  free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
  if free>=(gib+8)*1024:return
  status(root,stage='waiting_for_memory',model=key,free_mib=free,required_mib=(gib+8)*1024)
  time.sleep(30)

def execute(root,key,stage,command):
 p=root/key;status(root,stage=stage,model=key)
 with (p/(stage+'.log')).open('ab') as log:
  child=subprocess.Popen(command,cwd=p/'source',env=env(p/'source'),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
  status(root,stage=stage,model=key,child_pid=child.pid)
  code=child.wait()
 if code:raise RuntimeError(f'{key}/{stage} failed ({code}); inspect {p}/{stage}.log')

def validate_pilot(p):
 rows=[json.loads(s) for s in (p/'pilot/steps.jsonl').read_text().splitlines() if s.strip()]
 updates=[r for r in rows if r.get('reason')=='updated' and not r.get('skipped')]
 corrections=[r for r in updates if r.get('update_branch')=='correction']
 if not corrections:raise ValueError('Pilot has no correction updates; cannot validate ablation')
 for r in updates:
  if r['update_branch']=='correction':
   assert r['mode']=='fixed' and not r['projection_applied'] and r['backoffs']==0
   assert not r.get('optimizer_proposal_projected') and not r.get('optimizer_correction_fallback')
  else:assert r['mode']=='modulated'
 dump(p/'pilot_validation.json',{'updates':len(updates),'corrections':len(corrections),'passed':True})

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--payload',type=Path,required=True);ap.add_argument('--setup-only',action='store_true');a=ap.parse_args()
 a.root.mkdir(parents=True,exist_ok=True)
 with (a.root/'job.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   setup(a.root,a.payload)
   if a.setup_only:return
   for key,(_,python,gib) in MODELS.items():
    p=a.root/key;command=read(p/'protocol.json')['command']
    if not (p/'pilot_validation.json').exists():
     wait_memory(a.root,key,gib)
     pilot=replace_args(command,{'--output-dir':p/'pilot','--max-attempts':8})
     execute(a.root,key,'pilot',pilot);validate_pilot(p)
    manifest=p/'train/manifest.json'
    if not manifest.exists() or read(manifest).get('status')!='completed':
     wait_memory(a.root,key,gib);execute(a.root,key,'train',command)
    assert read(manifest)['counts']['attempted']==10000
    matches=[]
    for c in (p/'train').glob('checkpoint-*'):
     s=c/'online_state.json'
     if s.exists() and read(s)['counts']['attempted']==5000:matches.append(c)
    assert len(matches)==1
    checkpoint=matches[0];state=read(checkpoint/'online_state.json')
    for name,h in state['files'].items():
     assert sha(checkpoint/name)==h
    dump(p/'evaluation_checkpoint.json',{'attempted':5000,'checkpoint':str(checkpoint),'state_sha256':sha(checkpoint/'online_state.json')})
    result=p/'epoch_01/results.json'
    if not result.exists() or read(result).get('status')!='completed':
     wait_memory(a.root,key,36 if key=='llava13b' else 28)
     cmd=[python,'-u','run/evaluate_retention.py','--checkpoint',str(checkpoint),'--single-checkpoint',
      '--output-dir',str(p/'epoch_01'),'--data-root','/root/autodl-tmp/data/eval','--env-file','/root/MVPG/.env',
      '--batch-size','4','--object-mode','local','--no-register']
     execute(a.root,key,'evaluate_epoch_01',cmd)
    dump(p/'completed.json',{'training_presentations':10000,'evaluated_presentations':[5000]})
   status(a.root,stage='completed')
  except BaseException as e:
   status(a.root,stage='failed',error=str(e));raise

if __name__=='__main__':main()
