"""Serially finish SpanCalib training/evaluation for three existing base models."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CONTROL_BASE = Path('/root/autodl-tmp/output/mvpg_routedkl_experiments')
MODELS = (
    ('llava7b', 'LLaVA-1.5-7B', 'per_sample_purekl_coco7b_2epoch_20261111', '/root/miniconda3/envs/mvpg/bin/python'),
    ('llava13b', 'LLaVA-1.5-13B', 'per_sample_purekl_coco13b_2epoch_20261110', '/root/miniconda3/envs/mvpg/bin/python'),
    ('qwen25vl7b', 'Qwen2.5-VL-7B', 'per_sample_purekl_coco_qwen25vl7b_2epoch_20261111', '/root/autodl-tmp/envs/mvpg-qwen-release/bin/python'),
)
METRICS = ('amber_chair', 'amber_cover', 'amber_hal', 'amber_cog', 'mmhal_avg_score',
           'mmhal_hallucination_rate', 'object_hal_local_chairs', 'object_hal_local_chairi',
           'pope_adv_accuracy', 'pope_adv_precision', 'llava_bench_gpt_score')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def dump(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def selected_models(root):
    path = root / 'active_models.json'
    keys = read(path)['models'] if path.exists() else [model[0] for model in MODELS]
    known = {model[0] for model in MODELS}
    if not isinstance(keys, list) or not keys or any(not isinstance(key, str) or key not in known for key in keys):
        raise ValueError('Invalid active model selection')
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate active model selection')
    return tuple(model for model in MODELS if model[0] in keys)


def aggregate(root, models=None):
    models = selected_models(root) if models is None else models
    rows = []
    for key, label, _, _ in models:
        path = root / key / 'epoch_evaluation/epoch_results.json'
        if path.exists():
            data = read(path)
            for row in data.get('epochs', []):
                if row.get('status') == 'completed':
                    if row.get('stages_completed') != 11:
                        raise RuntimeError(f'{key}: incomplete benchmark stage count')
                    rows.append(dict(model=label, **row))
    dump(root / 'results.json', {'epochs': rows, 'expected_completed_epochs': 2 * len(models)})
    target = root / 'results.csv'
    temporary = target.with_suffix('.csv.tmp')
    columns = ('model', 'epoch', 'image_attempts', 'optimizer_steps', 'checkpoint', *METRICS)
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            flat = {key: row.get(key, '') for key in columns}
            flat.update({key: row.get('metrics', {}).get(key, '') for key in METRICS})
            writer.writerow(flat)
    temporary.replace(target)
    lines = ['# SpanCalib 当前实验', '', '每个启用模型 5000 张 COCO 图、2 epoch；先训练后逐轮评估。',
             'MMHal/QA90 使用 DeepSeek-flash，ObjectHal 使用本地词表。CSV 保留原始指标单位。', '',
             '| 模型 | 训练/评估状态 | 训练推理数 | 评估完成轮数 |', '| --- | --- | ---: | ---: |']
    for key, label, _, _ in models:
        path = root / key
        status = read(path / 'job_status.json') if (path / 'job_status.json').exists() else {}
        train = read(path / 'train/manifest.json') if (path / 'train/manifest.json').exists() else {}
        lines.append(f"| {label} | {status.get('stage', 'queued')} | {train.get('counts', {}).get('attempted', 0)} | {sum(r['model'] == label for r in rows)} |")
    excluded = [label for key, label, _, _ in MODELS if key not in {model[0] for model in models}]
    if excluded:
        lines += ['', '本次未启用、不派发训练或评估：' + '、'.join(excluded) + '。已准备文件保留。']
    lines += ['', '每个模型的 `training_reports/` 包含每百次推理窗口及每百次实际更新窗口。',
              '纠错/KL/跳过的统一占比以处理图片数为分母；每百次实际更新另报纠错/KL更新占比，并单独注明跳过率的图片分母。',
              '', '正在运行的 LLaVA-7B 通过目录链接纳入本总目录，原有进程与检查点绝对路径保持有效。', '']
    atomic(root / 'README.md', '\n'.join(lines))
    return rows


def training_report(root, key):
    train = root / key / 'train'
    if not (train / 'steps.jsonl').exists():
        return
    script = root / 'summarize_spancalib_training.py'
    with (root / 'report.log').open('ab') as log:
        subprocess.run([sys.executable, str(script), '--train-dir', str(train),
                        '--output-dir', str(root / key / 'training_reports')],
                       env=dict(os.environ, PYTHONPATH=str(root / key / 'source')),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)


def run(root):
    import fcntl
    root = root.resolve()
    with (root / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models = selected_models(root)
        expected_epochs = 2 * len(models)
        current = None
        try:
            for key, label, control, python in models:
                current = key
                directory = root / key
                status_path = directory / 'job_status.json'
                if not status_path.exists():
                    if key == 'llava7b':
                        raise RuntimeError('The existing LLaVA-7B run is missing; refusing to duplicate it')
                    command = [python, '-u', str(directory / 'source/run/run_spancalib_model_ablation.py'),
                               '--root', str(directory), '--control', str(CONTROL_BASE / control), '--model-key', key]
                    with (directory / 'supervisor.log').open('ab') as log:
                        child = subprocess.Popen(command, cwd=directory / 'source', stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=subprocess.STDOUT)
                    dump(directory / 'dispatch.json', {'pid': child.pid, 'command': command})
                    for _ in range(30):
                        if status_path.exists():
                            break
                        if child.poll() is not None:
                            raise RuntimeError(f'{key} supervisor failed at startup; inspect supervisor.log')
                        time.sleep(1)
                    if not status_path.exists():
                        raise RuntimeError(f'{key} supervisor did not initialize its status')
                while True:
                    status = read(status_path)
                    training_report(root, key)
                    rows = aggregate(root, models)
                    dump(root / 'queue_status.json', {'stage': 'running', 'current_model': key,
                         'active_models': [model[0] for model in models],
                         'model_stage': status['stage'], 'pid': os.getpid(),
                         'updated_utc': datetime.now(timezone.utc).isoformat(),
                         'completed_epoch_evaluations': len(rows)})
                    if status['stage'] == 'completed':
                        results = read(directory / 'epoch_evaluation/epoch_results.json')
                        if results['status'] != 'completed' or [r['image_attempts'] for r in results['epochs']] != [5000, 10000]:
                            raise RuntimeError(f'{key} final epoch evidence does not match the requested budget')
                        break
                    if status['stage'] in {'failed', 'paused', 'paused_by_user'} or not alive(status.get('pid')):
                        raise RuntimeError(f"{key} stopped at {status['stage']}; inspect its job_status.json and log")
                    time.sleep(30)
            rows = aggregate(root, models)
            if len(rows) != expected_epochs:
                raise RuntimeError(f'Expected {expected_epochs} completed epoch evaluations')
            dump(root / 'queue_status.json', {'stage': 'completed', 'pid': os.getpid(),
                 'active_models': [model[0] for model in models],
                 'completed_epoch_evaluations': expected_epochs, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        except BaseException as exc:
            dump(root / 'queue_status.json', {'stage': 'failed', 'current_model': current,
                 'pid': os.getpid(), 'error': str(exc), 'updated_utc': datetime.now(timezone.utc).isoformat()})
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    run(parser.parse_args().root)
