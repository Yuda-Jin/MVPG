"""Prepare or resume the verified official-checkpoint comparison queue."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from mvpg_run.comparison_reproduction import make_plan,publish,read_json,run_queue,skip_jobs
from run.evaluate_checkpoint import run_lock


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','export','skip'])
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--source-csv',type=Path)
    parser.add_argument('--manifest',type=Path,default=REPO/'run/released_baselines.json')
    parser.add_argument('--existing-ours',type=Path)
    parser.add_argument('--object-mode',choices=['gpt','local'],help='ObjectHal scoring mode for a new plan. Existing plans retain their mode.')
    parser.add_argument('--table-mirror',type=Path)
    parser.add_argument('--data-root',type=Path,default=Path('/root/autodl-tmp/data/eval'))
    parser.add_argument('--cache-root',type=Path,default=Path('/root/autodl-tmp/cache/released-baselines'))
    parser.add_argument('--env-file',type=Path,default=REPO/'.env')
    parser.add_argument('--llava-python')
    parser.add_argument('--qwen-python')
    parser.add_argument('--endpoint',default=None,help='Public Hugging Face download endpoint; never an API judge credential.')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--jobs',help='Optional comma-separated exact model job IDs.')
    parser.add_argument('--stop-on-error',action='store_true')
    parser.add_argument('--reason',default='用户要求暂时跳过',help='Recorded reason for the explicit skip action.')
    args=parser.parse_args(argv)
    root=args.output_dir.resolve();(root/'details').mkdir(parents=True,exist_ok=True)
    with run_lock(root/'details'):
        if args.action=='prepare':
            if not args.source_csv:parser.error('prepare requires --source-csv')
            plan=make_plan(args.source_csv,read_json(args.manifest),root,existing_ours=args.existing_ours,
                           object_mode=args.object_mode or 'gpt')
        else:plan=read_json(root/'details/plan.json')
        if args.object_mode and args.object_mode != plan.get('object_mode','gpt'):
            parser.error('Requested ObjectHal mode differs from the saved plan')
        selected_ids = set(args.jobs.split(',')) if args.jobs else None
        if selected_ids and selected_ids - {j['id'] for j in plan['jobs']}:
            parser.error('Unknown model job IDs: ' + ', '.join(sorted(selected_ids - {j['id'] for j in plan['jobs']})))
        if args.action=='skip':
            if not selected_ids:parser.error('skip requires --jobs')
            skip_jobs(plan,selected_ids,args.reason)
        publish(plan,root,table_mirror=args.table_mirror)
        if args.action=='run':
            ok=run_queue(plan,root,data_root=args.data_root,cache_root=args.cache_root,env_file=args.env_file,
                         project_root=REPO,python_by_backend={k:v for k,v in {'llava15':args.llava_python,'qwen25vl':args.qwen_python}.items() if v},
                         batch_size=args.batch_size,endpoint=args.endpoint,table_mirror=args.table_mirror,
                         selected_ids=selected_ids,continue_on_error=not args.stop_on_error)
            return 0 if ok else 1
    print(json.dumps({'jobs':len(plan['jobs']),'rows':len(plan['rows']),'table':str(root/'results.csv')},ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
