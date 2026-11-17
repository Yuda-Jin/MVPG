import json

import pytest

from run.run_spancalib_three_models import aggregate, selected_models


def test_single_model_scope_excludes_other_completed_artifacts(tmp_path):
    (tmp_path / 'active_models.json').write_text(json.dumps({'models': ['llava7b']}))
    for key in ('llava7b', 'llava13b', 'qwen25vl7b'):
        path = tmp_path / key / 'epoch_evaluation'
        path.mkdir(parents=True)
        (path / 'epoch_results.json').write_text(json.dumps({'epochs': [
            {'epoch': epoch, 'image_attempts': epoch * 5000, 'status': 'completed',
             'stages_completed': 11, 'metrics': {}} for epoch in (1, 2)]}))
    assert [m[0] for m in selected_models(tmp_path)] == ['llava7b']
    assert len(aggregate(tmp_path)) == 2
    report = json.loads((tmp_path / 'results.json').read_text())
    assert report['expected_completed_epochs'] == 2
    assert {row['model'] for row in report['epochs']} == {'LLaVA-1.5-7B'}
    assert '本次未启用、不派发训练或评估' in (tmp_path / 'README.md').read_text(encoding='utf-8')


@pytest.mark.parametrize('keys', [[], ['llava7b', 'llava7b'], ['unknown'], 'llava7b', [None]])
def test_invalid_scope_never_falls_back_to_all_models(tmp_path, keys):
    (tmp_path / 'active_models.json').write_text(json.dumps({'models': keys}))
    with pytest.raises(ValueError):
        selected_models(tmp_path)
