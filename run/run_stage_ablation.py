"""Run the first epoch of the Stage I only ablation from the signed-loss controls."""
from pathlib import Path
import sys, os, fcntl, shutil, time, traceback, json, csv
base=Path('/root/autodl-tmp/output/ablation')
control=base/'gradient_ablation_online_3models_20261119'
sys.path.insert(0,str(control/'payload'))
from run_gradient_ablation import MODELS,read,sha,dump,replace_args,execute,wait_memory,status

roots=[base/'wo_stage2_online_3models_20261216']  # Stage I only
def setup(root,key):
 p=root/key
 if (p/'protocol.json').exists():return
 p.mkdir(exist_ok=True)
 old=control/key
 src=p/'source'
 shutil.copytree(old/'source',src,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
 one=root.name.startswith('wo_stage1_')
 tag='wo_stage1' if one else 'wo_stage2'
 folder=src/'mvpg_run/claim_feedback'
 t=folder/'online_training.py'
 o=folder/'optimization.py'
 s=t.read_text().replace('fixed_correction_pure_kl',tag).replace('positive_nll_minus_negative_nll_without_modulation',tag).replace('per_sample_correction_or_reference_kl_v1',tag+'_reference_kl')
 assert s.count('mode="fixed" if branch')==2
 if not one:s=s.replace('mode="fixed" if branch','mode="modulated" if branch')
 t.write_text(s)
 s=o.read_text()
 assert s.count('protected_mode=protected_mode,')==1
 if one:
  # Raw sum is not certified. Never use it as fallback if it fails either sign.
  before='candidate = [d * (candidate_norm / direction_norm) for d in direction]'
  assert s.count(before)==1
  s=s.replace(before,'''if stats["mode"]=="fixed" and ((_dot(g_neg,direction)<=0) or (use_positive and _dot(g_pos,direction)>0)):
                return None
            '''+before)
  s=s.replace('protected_mode=protected_mode,','protected_mode=True,')
 else:
  s=s.replace('protected_mode=protected_mode,','protected_mode=not use_negative,')
 o.write_text(s)
 for f in [o,t]:compile(f.read_text(),str(f),'exec')
 args=replace_args(read(old/'protocol.json')['command'],{'--output-dir':p/'train','--max-attempts':5000})
 for flag in ['--input','--init-checkpoint','--model-name','--verifier-model','--env-file']:
  assert Path(args[args.index(flag)+1]).exists(),(key,flag)
 dump(p/'protocol.json',dict(name=tag,epochs=1,evaluation_attempts=[5000],command=args,control=str(old),source_sha256={str(f.relative_to(src)):sha(f) for f in [o,t]}))

def run(root,key):
 p=root/key
 _,python,gib=MODELS[key]
 args=read(p/'protocol.json')['command']
 manifest=p/'train/manifest.json'
 if not manifest.exists() or read(manifest)['status']!='completed':
  wait_memory(root,key,gib)
  execute(root,key,'train',args)
 assert read(manifest)['counts']['attempted']==5000
 ck=p/'train'/Path(read(manifest)['final_checkpoint']).name
 st=read(ck/'online_state.json')
 assert st['counts']['attempted']==5000
 for name,h in st['files'].items():assert sha(ck/name)==h
 dump(p/'evaluation_checkpoint.json',dict(checkpoint=str(ck),attempted=5000,state_sha256=sha(ck/'online_state.json')))
 result=p/'epoch_01/results.json'
 for retry in range(3):
  if result.exists() and read(result)['status']=='completed':break
  wait_memory(root,key,36 if key=='llava13b' else 28)
  try:
   execute(root,key,'evaluate_epoch_01',[python,'-u','run/evaluate_retention.py','--checkpoint',str(ck),'--single-checkpoint','--output-dir',str(p/'epoch_01'),'--data-root','/root/autodl-tmp/data/eval','--env-file','/root/MVPG/.env','--batch-size','4','--object-mode','local','--no-register'])
  except RuntimeError:
   if retry==2:raise
   time.sleep(20)
 d=read(result)
 assert d['status']=='completed' and Path(d['checkpoints'][0]['checkpoint'])==ck
 dump(p/'completed.json',dict(training_presentations=5000,evaluated_presentations=[5000],metrics=d['checkpoints'][0]['metrics']))

if __name__=='__main__':
 lock=open(base/'stage_ablation_20261216.lock','a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for root in roots:
  root.mkdir(exist_ok=True)
  (root/'payload').mkdir(exist_ok=True)
  shutil.copyfile(__file__,root/'payload/run_stage_ablation.py') if Path(__file__).parent!=root/'payload' else None
  for key in MODELS:setup(root,key)
  status(root,stage='queued')
 errors={root:[] for root in roots}
 for key in ['llava7b','qwen25vl7b','llava13b']:
  for root in roots:
   try:run(root,key)
   except Exception:
    traceback.print_exc()
    errors[root].append(key)
   rows={k:read(root/k/'completed.json')['metrics'] for k in MODELS if (root/k/'completed.json').exists()}
   dump(root/'evaluation_summary.json',rows)
   status(root,stage='completed' if len(rows)==3 else 'queued' if key!='llava13b' else 'incomplete',failed=errors[root],completed=list(rows))
