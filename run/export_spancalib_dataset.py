"""Export a sealed feedback corpus with preserved images and readable partitions."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, text):
    tmp = path.with_name(path.name + '.pending')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def eligibility(row):
    """Describe fixed feedback/alignment routing, before optimizer-dependent checks."""
    from mvpg_run.claim_feedback.online_training import _answer_route
    feedback = row['feedback']
    if feedback is None:
        return 'uncertain', 'skip', False, 'feedback_failed'
    route, reason = _answer_route(feedback)
    partition = {'correction': 'correction', 'retention': 'no_correction', 'skip': 'uncertain'}[route]
    if route == 'skip':
        return partition, route, False, reason
    cached = row['token_alignment']
    if cached is None or cached.get('error') is not None:
        return partition, route, False, 'unalignable_response'
    stats, units = cached['alignment'], cached['units']
    if route == 'retention' and any(stats[k] for k in (
            'n_boundary_crossing_claims', 'n_truncated_claims', 'n_unresolved_claims')):
        return partition, route, False, 'unresolved_retention_alignment'
    polarity = '+' if route == 'retention' else '-'
    if not any(u['label'] == polarity and u['weight'] > 0 and u['token_indices'] for u in units):
        return partition, route, False, ('no_aligned_positive_tokens' if route == 'retention' else 'no_aligned_negative_tokens')
    return partition, route, True, None


def export(corpus_path, destination):
    from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus
    from mvpg_run.claim_feedback.grounded_judge import output_lock
    corpus_path, destination = Path(corpus_path).resolve(), Path(destination).resolve()
    manifest = json.loads((corpus_path / 'manifest.json').read_text(encoding='utf-8'))
    corpus = FrozenCorpus(corpus_path, manifest['input'], expected_images=manifest['image_count'])
    protocol = manifest['feedback_protocol']
    if protocol.get('detector', {}).get('name') != 'released_spancalib_union_calibrated_strict_v1':
        raise ValueError('Dataset export requires the sealed SpanCalib dual feedback protocol')
    if destination == corpus_path or corpus_path.is_relative_to(destination):
        raise ValueError('Dataset export must be separate from its sealed corpus')
    destination.mkdir(parents=True, exist_ok=True)
    with output_lock(destination.with_name(destination.name + '.export.lock')):
        images = destination / 'images'
        images.mkdir(exist_ok=True)
        rows = [json.loads(line) for line in corpus.records_path.read_text(encoding='utf-8').splitlines()]
        partitioned = {key: [] for key in ('all', 'correction', 'no_correction', 'uncertain')}
        counts, eligible_counts, methods, image_hashes = Counter(), Counter(), Counter(), {}
        for row in rows:
            generated, feedback = row['generated'], row['feedback']
            source_image = Path(generated['image'])
            if not source_image.is_absolute():
                source_image = Path(manifest['preparation_settings']['image_root']) / source_image
            source_image = source_image.resolve(strict=True)
            extension = source_image.suffix.lower()
            if extension not in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
                raise ValueError('Unexpected training image extension')
            relative = f"images/{row['source_index']:06d}{extension}"
            target = destination / relative
            checksum = sha(source_image)
            if target.exists():
                if sha(target) != checksum:
                    raise ValueError('An exported image differs from its original source')
                methods['reused'] += 1
            else:
                try:
                    os.link(source_image, target)
                    methods['hardlinked'] += 1
                except OSError:
                    pending = target.with_name(target.name + '.pending')
                    shutil.copy2(source_image, pending)
                    if sha(pending) != checksum:
                        raise ValueError('Image copy checksum differs')
                    pending.replace(target)
                    methods['copied'] += 1
            image_hashes[relative] = checksum
            partition, route, eligible, reason = eligibility(row)
            record = dict(id=generated['id'], source_index=row['source_index'], image=relative,
                source_image=str(source_image), image_sha256=checksum, question=generated['question'],
                response=generated['response'], response_ids=generated['response_ids'],
                partition=partition, feedback_route=route, eligible_before_optimizer=eligible,
                skip_reason=reason, claims=feedback['claims'] if feedback is not None else [],
                feedback_metadata=feedback.get('metadata', {}) if feedback is not None else {},
                token_alignment=row['token_alignment'])
            text = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
            partitioned['all'].append(text)
            partitioned[partition].append(text)
            counts[partition] += 1
            eligible_counts[route if eligible else 'skip'] += 1
        corpus.assert_integrity()
        for partition, texts in partitioned.items():
            atomic(destination / (partition + '.jsonl'), ''.join(texts))
        atomic(destination / 'image_checksums.json', json.dumps(image_hashes, indent=2) + '\n')
        result = {'schema': 'mvpg_spancalib_portable_dataset_v1', 'status': 'completed',
            'image_count': len(rows), 'partition_counts': dict(counts),
            'eligible_before_optimizer_counts': dict(eligible_counts), 'image_materialization': dict(methods),
            'image_hashes_file': 'image_checksums.json', 'source_corpus': corpus.provenance,
            'feedback_protocol': protocol, 'files_sha256': {name: sha(destination / name) for name in
                ('all.jsonl', 'correction.jsonl', 'no_correction.jsonl', 'uncertain.jsonl', 'image_checksums.json')}}
        atomic(destination / 'manifest.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        atomic(destination / 'README.md', '\n'.join([
            '# SpanCalib 固定离线数据集', '',
            '原始冻结 LLaVA-1.5-7B 每图生成一次，SpanCalib 双路核验一次；学生训练期间不重新生成或标注。',
            f"共 {len(rows)} 张图片。反馈分组：{dict(counts)}。对齐后可用分流：{dict(eligible_counts)}。", '',
            '- `images/`：保留图片，优先硬链接原文件，跨文件系统则复制；请按只读数据使用。',
            '- `all.jsonl`：全部图片、输出文本、生成 token IDs、正负/不确定片段、原始反馈与 token 对齐。',
            '- `correction.jsonl`：检出负片段的回答；部分可能因 token 对齐失败而不能更新。',
            '- `no_correction.jsonl`：双路均未标出问题的回答；并不等同人工证明无幻觉。',
            '- `uncertain.jsonl`：不能确定分流的回答，保留不删除，训练按既定规则跳过。',
            '- `eligible_before_optimizer` 只描述固定反馈/对齐是否可用；不能保证优化器一定执行更新。', '',
            '三类互斥且覆盖所有记录；图片使用相对路径。实际训练读取同源封存 `corpus/`，而非可读导出的副本。', '']))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = export(args.corpus, args.output_dir)
    print(json.dumps({k: result[k] for k in ('status', 'image_count', 'partition_counts', 'eligible_before_optimizer_counts')}, ensure_ascii=False))
