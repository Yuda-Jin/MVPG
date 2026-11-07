"""A resumable queue of official-checkpoint re-evaluations, never retraining.

Paper-only rows retain their original evaluator and numbers. A failure to
download/evaluate a published checkpoint never becomes a paper fallback.
"""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlencode

SCOPE = {'qa': 90, 'mmhal': 96, 'pope_adversarial': 3000,
         'amber_generative': 1004, 'object': 300}
METRICS = {
    'AMBER(1004) CHAIR down (%)': ('amber_chair', 1),
    'AMBER(1004) Cover up (%)': ('amber_cover', 1),
    'AMBER(1004) HalRate down (%)': ('amber_hal', 1),
    'AMBER(1004) Cog down (%)': ('amber_cog', 1),
    'MMHal(96) Score up': ('mmhal_avg_score', 1),
    'MMHal(96) HalRate down (0-1)': ('mmhal_hallucination_rate', 1),
    'ObjectHal(300) CHAIRs down (%)': ('object_hal_gpt_chairs', 1),
    'ObjectHal(300) CHAIRi down (%)': ('object_hal_gpt_chairi', 1),
    'POPE-Adversarial(3000) Acc up (%)': ('pope_adv_accuracy', 100),
    'POPE-Adversarial(3000) Pre up (%)': ('pope_adv_precision', 100),
    'LLaVA-Bench QA90 Relative Score up (%)': ('llava_bench_gpt_score', 1),
}
EXTRA_COLUMNS = ['Reproduction Status', 'Official Weights', 'Weights Revision',
                 'Evaluation ID', 'Protocol SHA256']
TERMINAL_JOB_STATUSES = {'completed', 'skipped_user'}
OBJECT_COLUMNS = ('ObjectHal(300) CHAIRs down (%)', 'ObjectHal(300) CHAIRi down (%)')
MMHAL_COLUMNS = ('MMHal(96) Score up', 'MMHal(96) HalRate down (0-1)')
MODEL_ARTIFACT_ROLES = ('base_model', 'release', 'vision_model', 'pre_adapter', 'sft_model')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def export_csv(path, headers, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator='\r\n')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def row_key(row):
    return row['Base Model'], row['Algorithm'], row.get('Variant', '')


def release_url(component):
    if component.get('provider') == 'modelscope':
        return 'https://modelscope.cn/models/' + component['repo_id']
    return 'https://huggingface.co/' + component['repo_id']


def make_plan(source_csv, manifest, output_dir, *, existing_ours=None, object_mode='gpt'):
    if object_mode not in ('gpt', 'local'):
        raise ValueError('Unknown ObjectHal scoring mode.')
    source_csv, output_dir = Path(source_csv).resolve(), Path(output_dir).resolve()
    details = output_dir / 'details'
    details.mkdir(parents=True, exist_ok=True)
    plan_path = details / 'plan.json'
    if plan_path.exists():
        prior = read_json(plan_path)
        if prior['source_sha256'] != sha256(source_csv):
            raise ValueError('Original comparison CSV changed; create a new output directory.')
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        if prior['manifest_sha256'] != digest:
            raise ValueError('Pinned model manifest changed; create a new output directory.')
        if prior.get('object_mode', 'gpt') != object_mode:
            raise ValueError('ObjectHal scoring mode changed; create a new output directory.')
        return prior
    with source_csv.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        headers, rows = list(reader.fieldnames or []), list(reader)
    if not set(METRICS) <= set(headers):
        raise ValueError('Comparison CSV lacks the eleven expected metric columns.')
    if len({row_key(row) for row in rows}) != len(rows):
        raise ValueError('Comparison rows must have unique model/method/variant identities.')
    specs = {s['id']: copy.deepcopy(s) for s in manifest['jobs']}
    lookup = {(s['base_model']['repo_id'], s['algorithm']): s['id'] for s in specs.values()}
    jobs = []
    extra_columns = EXTRA_COLUMNS + (['ObjectHal Mode'] if object_mode == 'local' else [])
    for index, row in enumerate(rows):
        for column in extra_columns:
            row[column] = ''
        job_id = lookup.get((row['Base Model'], row['Algorithm']))
        if row['Algorithm'].upper() == 'OURS':
            for column in METRICS:
                row[column] = ''
            row['Result Source'] = 'ours_not_evaluated'
            row['Reproduction Status'] = 'not_evaluated'
            row['Evaluation Judge'] = ''
            row['Source URL'] = row['Source Table'] = row['Source Path'] = ''
            row['Notes'] = '本方法占位；未将论文或其他底模的成绩代填。'
            continue
        if job_id:
            spec = specs[job_id]
            release = spec.get('release') or spec['base_model']
            for column in METRICS:
                row[column] = ''
            row['Result Source'] = 'officialweights_retest_pending'
            row['Reproduction Status'] = 'pending'
            row['Official Weights'] = release_url(release)
            row['Weights Revision'] = release['revision']
            row['Evaluation ID'] = job_id
            row['Evaluation Judge'] = '待统一评测'
            if object_mode == 'local':
                row['ObjectHal Mode'] = 'local_lexical'
            row['Source URL'] = row['Official Weights']
            row['Source Table'] = row['Source Path'] = ''
            row['Notes'] = '官方参数统一重评；完成前指标留空，下载或评测失败不回填论文分数。'
            jobs.append({'id': job_id, 'row_index': index, 'spec': spec,
                         'status': 'pending', 'attempts': 0})
        else:
            row['Result Source'] = 'paper_reported_fallback'
            row['Reproduction Status'] = 'paper_only'
            reason = ('作者适配器存在，但论文最终参数身份未核实' if row['Algorithm'] == 'LVLM-OnPolicy'
                      else '未核实可下载的官方训练后参数')
            row['Notes'] = (row.get('Notes', '') + '；' if row.get('Notes') else '') + reason + '，保留原论文值；不是本项目统一裁判复现成绩。'
            if object_mode == 'local':
                for column in (*OBJECT_COLUMNS, *MMHAL_COLUMNS):
                    row[column] = ''
                row['Notes'] += ' 本表的MMHal和ObjectHal列仅登记当前评估口径下的成绩。'
    snapshot = details / 'source.csv'
    snapshot.write_bytes(source_csv.read_bytes())
    plan = {'schema': 'comparison_reproduction_plan_v1', 'created_at': datetime.now(timezone.utc).isoformat(),
            'source_sha256': sha256(source_csv), 'source_name': source_csv.name,
            'manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
            'scope': SCOPE, 'object_mode': object_mode,
            'headers': headers + [c for c in extra_columns if c not in headers],
            'rows': rows, 'jobs': jobs, 'result_table': 'results.csv', 'existing_ours': None}
    if existing_ours:
        ours = read_json(existing_ours)
        if ours.get('status') != 'completed' or ours.get('scope') != SCOPE:
            raise ValueError('Existing OURS result is incomplete or uses another benchmark scope.')
        checkpoint = ours['checkpoints'][0]
        matches = [row for row in rows if row['Algorithm'].upper() == 'OURS'
                   and row['Base Model'] == 'liuhaotian/llava-v1.5-7b']
        if len(matches) != 1:
            raise ValueError('Existing 7B OURS result needs exactly one matching CSV row.')
        row = matches[0]
        fill_metrics(row, checkpoint['metrics'], object_mode=object_mode)
        row.update({'Result Source': 'existing_completed_ours', 'Reproduction Status': 'completed_existing',
                    'Evaluation Judge': ours['judge']['model'], 'Evaluation ID': 'ours_existing_llava15_7b',
                    'Source Path': str(existing_ours), 'Notes': '已有完整5000次推理终点评测；非本轮新训练或新基线复现。'})
        if object_mode == 'local':
            row['ObjectHal Mode'] = 'local_lexical'
            row['Notes'] += ' ObjectHal取该次终点评测的本地词法分支。'
        plan['existing_ours'] = {'source_sha256': sha256(existing_ours), 'checkpoint': checkpoint['checkpoint'],
                                 'judge': ours['judge'], 'scope': ours['scope']}
    atomic_json(plan_path, plan)
    return plan


def fill_metrics(row, metrics, *, object_mode='gpt'):
    for column, (name, multiplier) in METRICS.items():
        if object_mode == 'local' and column in OBJECT_COLUMNS:
            name = name.replace('object_hal_gpt_', 'object_hal_local_')
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Missing or invalid completed metric: ' + name)
        value = value * multiplier
        maximum = 6 if name == 'mmhal_avg_score' else 1 if name == 'mmhal_hallucination_rate' else None
        if value < 0 or (maximum is not None and value > maximum):
            raise ValueError('Out-of-range completed metric: ' + name)
        row[column] = str(round(value, 6))


def skip_jobs(plan, job_ids, reason):
    """An explicit user skip is persistent and never becomes a paper fallback."""
    selected = [j for j in plan['jobs'] if j['id'] in job_ids]
    if not job_ids or {j['id'] for j in selected} != set(job_ids):
        raise ValueError('Skip requires known nonempty model job IDs')
    if any(j['status'] == 'completed' for j in selected):
        raise ValueError('Cannot erase a completed result through skip')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Skip requires a reason')
    for job in selected:
        row = plan['rows'][job['row_index']]
        if job['status'] != 'skipped_user':
            job['status_before_skip'] = job['status']
        job.update(status='skipped_user', skipped_at=datetime.now(timezone.utc).isoformat(), skip_reason=reason)
        job.pop('error', None)
        for column in METRICS:
            row[column] = ''
        row.update({'Result Source': 'officialweights_retest_skipped', 'Reproduction Status': 'skipped_user',
                    'Evaluation Judge': '', 'Protocol SHA256': '', 'Source Path': '',
                    'Notes': reason + '；用户要求暂时跳过，不参与自动恢复；指标留空，未回填论文值。'})


def verify_file(path, expected):
    path = Path(path)
    if not path.is_file() or (expected.get('size') is not None and path.stat().st_size != expected['size']):
        return False
    if expected.get('sha256'):
        return sha256(path) == expected['sha256']
    oid = expected.get('git_blob_sha1')
    if not oid:
        return False
    content = path.read_bytes()
    return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest() == oid


def retryable_download_error(error):
    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout
    # Hub metadata failures can wrap the underlying transport error.
    for _ in range(4):
        status = getattr(getattr(error, 'response', None), 'status_code', None)
        if status is not None:
            return status == 429 or 500 <= status < 600
        if isinstance(error, (ChunkedEncodingError, ConnectionError, Timeout)):
            return True
        error = error.__cause__
        if error is None:
            return False
    return False


def download_with_retry(download, *, max_attempts=5, sleep_fn=time.sleep, **kwargs):
    """Resume the same pinned Hub file after transient transport failures only."""
    for attempt in range(1, max_attempts + 1):
        try:
            return download(**kwargs)
        except Exception as exc:
            if attempt == max_attempts or not retryable_download_error(exc):
                raise
            delay = min(2 ** attempt, 30)
            print(f"Retry download {kwargs['repo_id']}/{kwargs['filename']}: "
                  f"{type(exc).__name__}, attempt {attempt + 1}/{max_attempts} "
                  f"after {delay}s; keeping partial bytes", flush=True)
            sleep_fn(delay)


def prepare_component(component, cache_root, *, endpoint=None):
    """Verify adopted cache files and all downloads against pinned Hub metadata."""
    component = copy.deepcopy(component)
    revision = component['revision']
    if len(revision) != 40 or not component.get('files'):
        raise ValueError('Components require pinned revision and inference file metadata.')
    repo_root = Path(cache_root) / component['repo_id'].replace('/', '--') / revision
    subfolder = component.get('subfolder', '')
    subpath = Path(subfolder)
    if subpath.is_absolute() or subpath.drive or '..' in subpath.parts or '\\' in subfolder:
        raise ValueError('Unsafe model subfolder.')
    destination = repo_root / subpath
    reserve_gib = int(os.getenv('MVPG_RELEASE_CACHE_RESERVE_GIB', '5'))
    if reserve_gib < 1:
        raise ValueError('The released-model cache must reserve at least 1 GiB.')
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / 'verified_files.json'
    records = []
    for item in component['files']:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in item['path']:
            raise ValueError('Unsafe model file path.')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not verify_file(target, item):
            reused = False
            for candidate in component.get('local_candidates', []):
                cached = Path(candidate) / relative
                if verify_file(cached, item):
                    if target.exists():
                        target.unlink()  # only this failed exact-file cache entry
                    try:
                        os.link(cached, target)
                    except OSError:
                        shutil.copyfile(cached, target)
                    reused = True
                    break
            if not reused:
                needed = int(item.get('size') or 0)
                if shutil.disk_usage(destination).free < needed + reserve_gib * 1024**3:
                    raise OSError('Insufficient data-disk space; no existing model cache was deleted.')
                if component.get('provider') == 'modelscope':
                    downloaded = download_modelscope(component, item, target)
                else:
                    from huggingface_hub import hf_hub_download
                    folder = {'subfolder': subfolder} if subfolder else {}
                    downloaded = download_with_retry(hf_hub_download,
                        repo_id=component['repo_id'], filename=item['path'], revision=revision,
                        local_dir=str(repo_root), local_dir_use_symlinks=False, token=False,
                        endpoint=endpoint or os.getenv('HF_ENDPOINT') or 'https://huggingface.co',
                        resume_download=True, **folder)
                if Path(downloaded).resolve() != target.resolve():
                    raise ValueError('Hub returned a file outside the pinned model directory.')
            if not verify_file(target, item):
                raise ValueError('Downloaded/adopted model file failed integrity: ' + item['path'])
        records.append({'path': item['path'], 'size': target.stat().st_size,
                        'sha256': sha256(target)})
    atomic_json(receipt, {'repo_id': component['repo_id'], 'revision': revision, 'files': records})
    component['local_path'] = str(destination.resolve())
    component['receipt'] = str(receipt.resolve())
    # Small Hub files have Git blob IDs rather than LFS SHA256 metadata. The
    # downloaded bytes were checked against that ID; carry a SHA256 of those
    # exact bytes into the loader's uniform artifact manifest.
    by_name = {r['path']: r for r in records}
    component['files'] = [dict(item, sha256=by_name[item['path']]['sha256'])
                          for item in component['files']]
    return component


def download_modelscope(component, item, target):
    path = '/'.join(p for p in (component.get('subfolder'), item['path']) if p)
    query = urlencode({'Revision': component['revision'], 'FilePath': path})
    url = f"https://modelscope.cn/api/v1/models/{component['repo_id']}/repo?{query}"
    partial = target.with_name('.' + target.name + '.incomplete')
    if not verify_file(partial, item):
        if partial.is_file() and partial.stat().st_size >= item['size']:
            partial.unlink()  # Invalid complete-sized partial cannot be resumed.
        subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                        '--connect-timeout', '30', '--speed-limit', '4096', '--speed-time', '120',
                        '--retry', '4', '--continue-at', '-',
                        '--output', str(partial), url], check=True)
    if not verify_file(partial, item):
        raise ValueError('ModelScope file failed pinned size/SHA256 validation: ' + item['path'])
    os.replace(partial, target)
    return target


def validate_complete_result(result, spec, *, object_mode='gpt'):
    if result.get('schema') != 'released_model_evaluation_v1' or result.get('status') != 'completed':
        raise ValueError('Release evaluation is not fully completed.')
    if result.get('training_step') is not None or result.get('model', {}).get('id') != spec['id']:
        raise ValueError('Evaluation model identity or training-step semantics differ.')
    if result.get('scope') != SCOPE:
        raise ValueError('Evaluation benchmark counts differ.')
    if result.get('object_mode', 'gpt') != object_mode:
        raise ValueError('ObjectHal scoring mode differs.')
    stages = result.get('stages', {})
    expected = {'qa_generate','qa_review','qa_score','mmhal_generate','mmhal_score',
                'pope_generate','pope_score','amber_generate','amber_score',
                'object_generate','object_score_local','object_score_gpt'}
    if object_mode == 'local':
        expected.remove('object_score_gpt')
    normalized = {name.split('/')[-1]: record for name, record in stages.items()}
    if set(normalized) != expected or not all(r.get('status') == 'completed' for r in normalized.values()):
        raise ValueError(f'Exactly {len(expected)} completed benchmark stages are required.')
    model = result['model']
    for key in ('base_model','release','pre_adapter','sft_model'):
        actual, requested = model.get(key), spec.get(key)
        if bool(actual) != bool(requested):
            raise ValueError('Evaluation release/base identity mismatch.')
        if requested and any(actual.get(k) != requested.get(k) for k in ('repo_id','revision','subfolder','provider')):
            raise ValueError('Evaluation belongs to different model bytes/revision.')
    probe = {}
    fill_metrics(probe, result.get('metrics', {}), object_mode=object_mode)
    return result


def publish(plan, output_dir, *, table_mirror=None):
    output_dir = Path(output_dir)
    export_csv(output_dir / 'results.csv', plan['headers'], plan['rows'])
    if table_mirror:
        export_csv(table_mirror, plan['headers'], plan['rows'])
    counts = {}
    for job in plan['jobs']:
        counts[job['status']] = counts.get(job['status'], 0) + 1
    atomic_json(output_dir / 'details/job_status.json', {
        'schema': 'comparison_reproduction_status_v1', 'updated_at': datetime.now(timezone.utc).isoformat(),
        'object_mode': plan.get('object_mode', 'gpt'),
        'counts': counts, 'jobs': [{k:v for k,v in j.items() if k != 'spec'} for j in plan['jobs']],
        'paper_fallback_rows': sum(r.get('Reproduction Status') == 'paper_only' for r in plan['rows'])})
    atomic_json(output_dir / 'details/plan.json', plan)
    text = ['# 官方参数统一重评', '', '完整表格：results.csv。原文回填行均标为paper_only，不代表统一裁判成绩。', '',
            '| 模型任务 | 状态 |', '|---|---|']
    text.extend(f"| {j['id']} | {j['status']} |" for j in plan['jobs'])
    (output_dir/'results.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def run_queue(plan, output_dir, *, data_root, cache_root, env_file, project_root,
              python_by_backend=None, batch_size=16, endpoint=None, table_mirror=None,
              selected_ids=None, continue_on_error=True):
    output_dir, project_root = Path(output_dir).resolve(), Path(project_root).resolve()
    backend_pythons = python_by_backend or {}
    object_mode = plan.get('object_mode', 'gpt')
    for job in plan['jobs']:
        if selected_ids and job['id'] not in selected_ids:
            continue
        if job['status'] == 'skipped_user':
            continue
        if job['status'] == 'completed':
            validate_complete_result(read_json(job['results_path']), job['spec'], object_mode=object_mode)
            continue
        row = plan['rows'][job['row_index']]
        job['attempts'] += 1
        spec = copy.deepcopy(job['spec'])
        try:
            job['status'] = row['Reproduction Status'] = 'downloading'
            job['started_at'] = datetime.now(timezone.utc).isoformat()
            publish(plan, output_dir, table_mirror=table_mirror)
            for key in MODEL_ARTIFACT_ROLES:
                if spec.get(key):
                    spec[key] = prepare_component(spec[key], cache_root, endpoint=endpoint)
            spec_path = output_dir / 'details/specs' / (job['id']+'.json')
            atomic_json(spec_path, spec)
            job['resolved_spec'] = str(spec_path)
            evaluation = output_dir / 'details/evaluations' / job['id']
            job['status'] = row['Reproduction Status'] = 'evaluating'
            publish(plan, output_dir, table_mirror=table_mirror)
            executable = backend_pythons.get(spec['backend']) or sys.executable
            command = [executable, '-u', str(project_root/'run/evaluate_released_model.py'),
                       '--model-spec',str(spec_path),'--output-dir',str(evaluation),
                       '--data-root',str(data_root),'--env-file',str(env_file),
                       '--batch-size',str(batch_size),'--object-mode',object_mode]
            log_path = output_dir/'details/logs'/(job['id']+'.log')
            log_path.parent.mkdir(parents=True,exist_ok=True)
            with log_path.open('a',encoding='utf-8') as stream:
                result = subprocess.run(command,cwd=project_root,stdout=stream,stderr=subprocess.STDOUT)
            job['log'] = str(log_path)
            if result.returncode:
                raise RuntimeError(f'Evaluation exited {result.returncode}; see {log_path}')
            result_path = evaluation/'results.json'
            result = validate_complete_result(read_json(result_path),spec,object_mode=object_mode)
            comparable = {k: result[k] for k in ('judge', 'scope', 'sources_sha256',
                                                'images_sha256', 'scoring_implementation_sha256')}
            if plan.get('shared_evaluation_protocol') is not None and plan['shared_evaluation_protocol'] != comparable:
                raise ValueError('Benchmark inputs, scoring code or judge differ from the completed comparison cohort.')
            plan.setdefault('shared_evaluation_protocol', comparable)
            fill_metrics(row,result['metrics'],object_mode=object_mode)
            row.update({'Result Source':'officialweights_retest','Reproduction Status':'completed',
                        'Evaluation Judge':result['judge']['model'], 'Source Path':str(result_path),
                        'Protocol SHA256':result.get('protocol_sha256',''),
                        'Notes':'官方发布参数在当前统一五套benchmark/DeepSeek裁判流程下重评；非重新训练复现。'})
            if object_mode == 'local':
                row['Notes'] = '官方权重重评。ObjectHal使用本地词法，MMHal与QA90使用DeepSeek。'
            job.update(status='completed',results_path=str(result_path),results_sha256=sha256(result_path),
                       finished_at=datetime.now(timezone.utc).isoformat())
            job.pop('error',None)
        except Exception as exc:
            job['status'] = row['Reproduction Status'] = 'failed'
            job['error'] = f'{type(exc).__name__}: {exc}'
            row['Notes'] = '公开权重评测未完成；指标保持空白，未退回论文分数。'+job['error']
            for column in METRICS:
                row[column]=''
            if not continue_on_error:
                publish(plan,output_dir,table_mirror=table_mirror)
                raise
        publish(plan,output_dir,table_mirror=table_mirror)
    return all(j['status'] in TERMINAL_JOB_STATUSES for j in plan['jobs'] if not selected_ids or j['id'] in selected_ids)
