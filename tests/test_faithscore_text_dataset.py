import json

from run.export_faithscore_offline_dataset import export_record, export
from test_offline_faithscore_training import build_corpus


def test_compact_export_keeps_tokens_unknowns_and_no_image_copies(tmp_path):
    corpus, _ = build_corpus(tmp_path / 'source')
    target = tmp_path / 'dataset'
    result = export(corpus, target)
    assert result['image_count'] == 4 and result['images_copied'] == 0
    assert result['partition_counts'] == {'no_correction': 1, 'correction': 1, 'uncertain': 2}
    rows = [json.loads(x) for x in (target / 'all.jsonl').read_text().splitlines()]
    assert rows[0]['token_labels'] == ['+', '+']
    assert rows[1]['token_labels'] == ['+', '-']
    assert rows[3]['token_labels'] == ['?', '?']
    assert rows[3]['skip_reason'] == 'feedback_failed'
    assert not (target / 'images').exists()
    assert all(len(r['token_labels']) == len(r['response_ids']) for r in rows)


def test_export_preserves_overlapping_loss_units_without_invented_label(tmp_path):
    corpus, _ = build_corpus(tmp_path / 'source')
    row = json.loads((corpus / 'records.jsonl').read_text().splitlines()[1])
    row['token_alignment']['units'][0]['token_indices'] = [0, 1]
    record = export_record(row)
    assert record['token_labels'] == ['+', '+-']
    assert record['token_units'] == row['token_alignment']['units']
    row['token_alignment']['units'] = []
    record = export_record(row)
    assert record['partition'] == 'correction'
    assert not record['eligible_before_optimizer']
    assert record['skip_reason'] == 'no_aligned_negative_tokens'
