"""Export compact frozen responses and token marks without copying image files."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvpg_run.claim_feedback.offline_feedback import CORPUS_SCHEMA, FrozenCorpus, file_sha256


def atomic(path, text):
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def export_record(row):
    from mvpg_run.claim_feedback.online_training import _answer_route
    generated, feedback, cached = row['generated'], row['feedback'], row['token_alignment']
    ids = generated['response_ids']
    route, reason = ('skip', 'feedback_failed') if feedback is None else _answer_route(feedback)
    partition = {'correction': 'correction', 'retention': 'no_correction', 'skip': 'uncertain'}[route]
    usable = cached is not None and cached.get('error') is None
    units = cached['units'] if usable else []
    labels = [set() for _ in ids]
    for unit in units:
        if unit['label'] in ('+', '-') and unit['weight'] > 0:
            for index in unit['token_indices']:
                if not 0 <= index < len(ids):
                    raise ValueError('Frozen token index outside the original generated sequence')
                labels[index].add(unit['label'])
    marks = ['+-' if x == {'+', '-'} else next(iter(x)) if x else '?' for x in labels]
    eligible = route != 'skip' and usable
    if route != 'skip' and not usable:
        reason = 'unalignable_response'
    if eligible and route == 'retention' and any(cached['alignment'][key] for key in (
            'n_boundary_crossing_claims', 'n_truncated_claims', 'n_unresolved_claims')):
        eligible, reason = False, 'unresolved_retention_alignment'
    polarity = '+' if route == 'retention' else '-'
    if eligible and not any(polarity in labels_at_token for labels_at_token in labels):
        eligible, reason = False, 'no_aligned_' + ('positive' if route == 'retention' else 'negative') + '_tokens'
    return dict(id=generated['id'], source_index=row['source_index'], image=generated['image'],
        question=generated['question'], response=generated['response'], response_ids=ids,
        token_labels=marks, token_units=units, partition=partition, feedback_route=route,
        eligible_before_optimizer=eligible, skip_reason=reason,
        alignment=cached['alignment'] if usable else None,
        alignment_error=cached.get('error') if cached else 'feedback_unavailable')


def export(corpus_path, destination):
    from mvpg_run.claim_feedback.grounded_judge import output_lock
    corpus_path, destination = Path(corpus_path).resolve(), Path(destination).resolve()
    manifest = json.loads((corpus_path / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['schema'] != CORPUS_SCHEMA:
        raise ValueError('This dataset must use frozen FaithScore feedback')
    if destination == corpus_path or corpus_path.is_relative_to(destination):
        raise ValueError('Dataset export must be separate from its sealed corpus')
    corpus = FrozenCorpus(corpus_path, manifest['input'], expected_images=manifest['image_count'])
    destination.mkdir(parents=True, exist_ok=True)
    with output_lock(destination.with_name(destination.name + '.export.lock')):
        partitions = {key: [] for key in ('all', 'correction', 'no_correction', 'uncertain')}
        counts, eligible = Counter(), Counter()
        for line in corpus.records_path.read_text(encoding='utf-8').splitlines():
            record = export_record(json.loads(line))
            text = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
            partitions['all'].append(text)
            partitions[record['partition']].append(text)
            counts[record['partition']] += 1
            eligible[record['feedback_route'] if record['eligible_before_optimizer'] else 'skip'] += 1
        corpus.assert_integrity()
        if len(partitions['all']) != manifest['image_count']:
            raise ValueError('Export lost source records')
        for name, rows in partitions.items():
            atomic(destination / (name + '.jsonl'), ''.join(rows))
        result = dict(schema='mvpg_faithscore_text_token_dataset_v1', status='completed',
            image_count=manifest['image_count'], model_name=manifest['model_name'],
            student_family=manifest.get('student_family', 'llava15'), images_copied=0,
            source_corpus=corpus.provenance, partition_counts=dict(counts),
            eligible_before_optimizer_counts=dict(eligible),
            token_label_semantics={'+': 'positive loss unit', '-': 'negative loss unit',
                '+-': 'belongs to both positive and negative loss units; preserve both',
                '?': 'not assigned to an aligned positive/negative loss unit; not necessarily a verified uncertain claim'},
            files_sha256={name + '.jsonl': file_sha256(destination / (name + '.jsonl')) for name in partitions})
        atomic(destination / 'manifest.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        atomic(destination / 'README.md', '\n'.join([
            '# FaithScore 固定文本与 token 标记', '',
            f"底模：{manifest['model_name']}；全部 {manifest['image_count']} 条，图片只保留原始路径，不复制。", '',
            '`all.jsonl` 保存全部回答及原始生成 token IDs；其余三份文件按检出错误、未检出错误、不确定分组。',
            '`token_labels` 与 `response_ids` 等长。`+`、`-` 表示参加相应损失的 token；`+-` 保留双重归属；',
            '`?` 表示没有可用的正负对齐单位，不意味着判别器已经证明该 token 不确定。',
            '`token_units` 保留原训练单位及权重，不将单位平均损失擅自改为 token 平均。',
            '`eligible_before_optimizer` 仅表示固定反馈与对齐可用，实际更新还需通过优化器检查。',
            '训练读取同源封存 corpus；这份紧凑导出便于检查和共享。图像仍从原数据路径读取。', '']))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = export(args.corpus, args.output_dir)
    print(json.dumps({k: result[k] for k in ('status', 'image_count', 'images_copied', 'partition_counts')}))
