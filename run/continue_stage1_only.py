"""Continue the archived Stage I only runs from 5K to 10K and evaluate."""
from pathlib import Path
import sys, os, fcntl, shutil, time, traceback, json, csv
base=Path('/root/autodl-tmp/output/ablation')
control=base/'gradient_ablation_online_3models_20261119'
sys.path.insert(0,str(control/'payload'))
from run_gradient_ablation import MODELS,read,sha,dump,replace_args,execute,wait_memory,status

roots=[base/'wo_stage2_online_3models_20261216']  # Stage I only
def setup(root,key):
 p=root/key
 a=read(p/'protocol.json')['command']
 ck=Path(read(p/'evaluation_checkpoint.json')['checkpoint'])
 st=read(ck/'online_state.json')
 assert st['counts']['attempted']==5000 and read(p/'train/manifest.json')['status']=='completed'
 assert all(sha(ck/k)==v for k,v in st['files'].items())
 i=a.index('--init-checkpoint')
 del a[i:i+2]
 a=replace_args(a,{'--continue-from':ck,'--output-dir':p/'train_epoch_02','--max-attempts':10000})
 dump(p/'protocol_epoch_02.json',dict(command=a,parent=str(ck),start=st['counts'],target=10000))
 print(key,ck.name,st['counts'],flush=True)

def run(root,key):
 p=root/key
 _,python,gib=MODELS[key]
 args=read(p/'protocol_epoch_02.json')['command']
 manifest=p/'train_epoch_02/manifest.json'
 if not manifest.exists() or read(manifest)['status']!='completed':
  wait_memory(root,key,gib)
  execute(root,key,'train_epoch_02',args)
 assert read(manifest)['continuation']['parent_checkpoint']==read(p/'protocol_epoch_02.json')['parent']
 assert read(manifest)['counts']['attempted']==10000
 ck=p/'train_epoch_02'/Path(read(manifest)['final_checkpoint']).name
 st=read(ck/'online_state.json')
 assert st['counts']['attempted']==10000
 for name,h in st['files'].items():assert sha(ck/name)==h
 dump(p/'evaluation_checkpoint_epoch_02.json',dict(checkpoint=str(ck),attempted=10000,state_sha256=sha(ck/'online_state.json')))
 result=p/'epoch_02/results.json'
 for retry in range(3):
  if result.exists() and read(result)['status']=='completed':break
  wait_memory(root,key,36 if key=='llava13b' else 28)
  try:
   execute(root,key,'evaluate_epoch_02',[python,'-u','run/evaluate_retention.py','--checkpoint',str(ck),'--single-checkpoint','--output-dir',str(p/'epoch_02'),'--data-root','/root/autodl-tmp/data/eval','--env-file','/root/MVPG/.env','--batch-size','4','--object-mode','local','--no-register'])
  except RuntimeError:
   if retry==2:raise
   time.sleep(20)
 d=read(result)
 assert d['status']=='completed' and Path(d['checkpoints'][0]['checkpoint'])==ck
 dump(p/'completed_epoch_02.json',dict(training_presentations=10000,evaluated_presentations=[10000],metrics=d['checkpoints'][0]['metrics']))

if __name__=='__main__':
 lock=open(base/'stage_ablation_20261216.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for root in roots:
  root.mkdir(exist_ok=True)
  (root/'payload').mkdir(exist_ok=True)
  for key in MODELS:setup(root,key)
  shutil.copy2(root/'job_status.json',root/'job_status_epoch_01.json') if not (root/'job_status_epoch_01.json').exists() else None
  status(root,stage='queued')
 errors={root:[] for root in roots}
 for key in ['llava7b','qwen25vl7b','llava13b']:
  for root in roots:
   try:run(root,key)
   except Exception:
    traceback.print_exc()
    errors[root].append(key)
   rows={k:read(root/k/'completed_epoch_02.json')['metrics'] for k in MODELS if (root/k/'completed_epoch_02.json').exists()}
   dump(root/'evaluation_summary_epoch_02.json',rows)
   status(root,stage='completed' if len(rows)==3 else 'queued' if key!='llava13b' else 'incomplete',failed=errors[root],completed=list(rows))
