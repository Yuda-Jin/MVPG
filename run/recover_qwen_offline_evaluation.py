"""Resume the two sealed offline Qwen epochs with verified native-family dispatch."""
from pathlib import Path
from types import MethodType
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/output/faithscore_offline_3models_20261117/qwen25vl7b')
SOURCE = ROOT / 'evaluation_repair_20261119/source'
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('original_epoch_evaluator', ROOT/'evaluate_epochs.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def completed_training(self):
    manifest = module.read(self.train/'manifest.json')
    module.require(manifest['status']=='completed' and manifest['counts']['attempted']==10000,
                   'Expected the completed original two-epoch training')
    return manifest

def memory_gate(self):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                     '--format=csv,noheader,nounits'],text=True).strip())
        if free >= 36*1024:return
        self.status('waiting_for_gpu',free_mib=free,required_free_mib=36*1024)
        time.sleep(30)

def main():
    from run.evaluate_retention import make_protocol, parse_args, load_environment, generation_command, sources
    evaluation=module.EpochEvaluation(ROOT, ROOT/'epoch_evaluation',SOURCE)
    evaluation.wait_for_training=MethodType(completed_training,evaluation)
    evaluation.wait_for_gpu=MethodType(memory_gate,evaluation)
    evaluation.identify_checkpoints(completed_training(evaluation))
    env=load_environment(module.ENV_FILE)
    evidence=[]
    for row in evaluation.rows:
        args=parse_args(evaluation.command(row,evaluation.output/f"epoch_{row['epoch']:02d}")[3:])
        protocol=make_protocol(args,env)
        info,=protocol['checkpoints']
        assert info['student_family']=='qwen25_vl'
        assert protocol['generation']['conv_mode']=='native_qwen25vl'
        assert protocol['judge']['model']=='deepseek-flash' and protocol['object_mode']=='local'
        commands={b:generation_command(b,info,Path('/tmp/unused.jsonl'),s,args.data_root,4)
                  for b,s in sources(args.data_root).items()}
        assert all(c[2]=='run/generate_qwen_benchmarks.py' for c in commands.values())
        evidence.append({'epoch':row['epoch'],'checkpoint':row['checkpoint'],
                         'adapter_sha256':row['adapter_sha256'],'commands':commands,'protocol':protocol})
    module.dump(ROOT/'evaluation_repair_20261119/preflight.json',{'passed':True,'epochs':evidence})
    if '--preflight' in sys.argv:
        print('Both checkpoints and all ten native-Qwen generation commands validated');return
    module.dump(ROOT/'job_status.json',{'stage':'evaluation','phase':'evaluate','pid':os.getpid(),
                                      'repair':'evaluation_repair_20261119','updated_utc':module.now()})
    try:
        evaluation.run()
        module.dump(ROOT/'phase_results/evaluate.json',{'status':'completed','phase':'evaluate',
                    'completed_utc':module.now(),'repair':'evaluation_repair_20261119'})
        module.dump(ROOT/'job_status.json',{'stage':'completed','phase':'evaluate','pid':os.getpid(),
                                          'updated_utc':module.now()})
    except Exception as exc:
        module.dump(ROOT/'job_status.json',{'stage':'failed','phase':'evaluate','pid':os.getpid(),
                     'error':str(exc),'updated_utc':module.now()});raise

if __name__=='__main__':main()
