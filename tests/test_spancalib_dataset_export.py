import json

import pytest

from run.export_spancalib_dataset import eligibility, export, sha


def row(label, index=0):
    generated = dict(id=str(index), image=f'{index}.jpg', question='Describe.',
                     response='dog', response_ids=[100, 111, 103], claims=[])
    claim = dict(id='c', text='dog', source_spans=[[0, 3]], label=label,
                 kind='span', weight=0 if label == '?' else 1)
    return dict(id=str(index), source_index=index, generated=generated,
        feedback=dict(generated, claims=[claim]), token_alignment=dict(error=None, ids=[100, 111, 103],
        units=[dict(label=label, token_indices=[0, 1, 2], weight=claim['weight'])],
        alignment=dict(n_boundary_crossing_claims=0, n_truncated_claims=0, n_unresolved_claims=0)))


def test_alignment_failure_does_not_relabel_a_detected_error_as_clean():
    sample = row('-')
    sample['token_alignment']['units'] = []
    assert eligibility(sample) == ('correction', 'correction', False, 'no_aligned_negative_tokens')
    assert eligibility(row('+')) == ('no_correction', 'retention', True, None)
    assert eligibility(row('?')) == ('uncertain', 'skip', False, 'unresolved_without_negative')


def test_export_keeps_all_images_and_three_disjoint_partitions(tmp_path, monkeypatch):
    from mvpg_run.claim_feedback import offline_feedback
    corpus, output = tmp_path/'corpus', tmp_path/'dataset'
    corpus.mkdir()
    samples = [row(label, i) for i, label in enumerate(('-', '+', '?'))]
    for sample in samples:
        image = tmp_path / sample['generated']['image']
        image.write_bytes(b'image-' + sample['id'].encode())
        sample['generated']['image'] = str(image)
        sample['feedback']['image'] = str(image)
    records = corpus/'records.jsonl'
    records.write_text(''.join(json.dumps(sample)+'\n' for sample in samples))
    manifest = dict(input=str(tmp_path/'input.jsonl'), image_count=3,
        feedback_protocol={'detector': {'name': 'released_spancalib_union_calibrated_strict_v1'}},
        preparation_settings={'image_root': str(tmp_path)})
    (corpus/'manifest.json').write_text(json.dumps(manifest))
    class FakeCorpus:
        provenance = {'records_sha256': sha(records)}
        def __init__(self, *args, **kwargs):
            self.records_path = records
        def assert_integrity(self):
            assert sha(records) == self.provenance['records_sha256']
    monkeypatch.setattr(offline_feedback, 'FrozenCorpus', FakeCorpus)
    result = export(corpus, output)
    assert result['partition_counts'] == {'correction': 1, 'no_correction': 1, 'uncertain': 1}
    assert result['eligible_before_optimizer_counts'] == {'correction': 1, 'retention': 1, 'skip': 1}
    all_rows = [json.loads(line) for line in (output/'all.jsonl').read_text().splitlines()]
    assert len(all_rows) == len(list((output/'images').iterdir())) == 3
    for sample in all_rows:
        assert sha(output/sample['image']) == sample['image_sha256']
        assert sample['response'] == 'dog' and sample['response_ids'] == [100,111,103]
    second = export(corpus, output)
    assert second['image_materialization'] == {'reused': 3}
    (output/'images/000000.jpg').unlink()
    (output/'images/000000.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        export(corpus, output)
