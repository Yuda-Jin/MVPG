from pathlib import Path
from types import SimpleNamespace

import pytest

from run import evaluate_released_model as er


def evaluation(tmp_path, object_mode=None):
    args=SimpleNamespace(output_dir=tmp_path/'eval',data_root=tmp_path/'data',batch_size=16)
    protocol={'model':{'id':'test','backend':'llava15'},'protocol_sha256':'a'*64,
              'judge':{'model':'testjudge'},'scope':{}}
    if object_mode is not None:
        protocol['object_mode'] = object_mode
    e=er.ReleasedEvaluation(args,protocol,{})
    e.details.mkdir(parents=True)
    e.publish=lambda:None
    return e


def test_resume_rechecks_files_and_reexecutes_corrupted_output(tmp_path,monkeypatch):
    e=evaluation(tmp_path);source=tmp_path/'input';source.write_text('input');out=tmp_path/'answer'
    calls=[]
    def run(*a,**kw):calls.append(1);out.write_text('valid');return SimpleNamespace(returncode=0)
    monkeypatch.setattr(er.subprocess,'run',run)
    valid=lambda:er.require(out.read_text()=='valid','invalid answers')
    assert e.stage('qa_generate',['fake'],[source],[out],valid)
    assert e.stage('qa_generate',['fake'],[source],[out],valid)
    assert len(calls)==1
    out.write_text('corrupt')
    assert e.stage('qa_generate',['fake'],[source],[out],valid)
    assert len(calls)==2
    assert list(tmp_path.glob('answer.incomplete.*'))


def test_failed_stage_cannot_publish_completion(tmp_path,monkeypatch):
    e=evaluation(tmp_path);source=tmp_path/'input';source.write_text('input');out=tmp_path/'answer'
    monkeypatch.setattr(er.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1))
    assert not e.stage('qa_generate',['fake'],[source],[out],lambda:None)
    assert e.state['stages']['qa_generate']['status']=='failed'
    assert not e.record_valid('qa_generate')


def test_protocol_does_not_claim_qwen_uses_llava_chat():
    qwen=er.generation_settings('qwen25vl');llava=er.generation_settings('llava15')
    assert qwen['image_aspect_ratio']=='native_processor'
    assert llava['conv_mode']=='llava_v1'
    assert qwen['caption_max_new_tokens']==llava['caption_max_new_tokens']==1024


def test_state_from_other_model_is_rejected(tmp_path):
    root=tmp_path/'eval';(root/'details').mkdir(parents=True)
    er.retention.dump(root/'details/status.json',{'stages':{},'model_id':'other','protocol_sha256':'a'*64})
    with pytest.raises(ValueError,match='another model'):evaluation(tmp_path)


def test_local_object_score_runs_only_lexical_scoring(tmp_path, monkeypatch):
    e = evaluation(tmp_path, object_mode='local')
    stages = []

    def capture(name, command, inputs, outputs, validate):
        stages.append((name, command))
        return True

    monkeypatch.setattr(e, 'stage', capture)
    assert e.score('object')
    assert [name for name, _ in stages] == ['object_score_local']
    assert '--use_gpt' not in stages[0][1]
    assert '--gpt-model' not in stages[0][1]
    assert len(e.stages) == len(e.required_metrics) == 11
    assert {'object_hal_local_chairs', 'object_hal_local_chairi'} <= set(e.required_metrics)


def test_local_state_cannot_resume_gpt_scoring(tmp_path):
    root = tmp_path / 'eval'
    er.retention.dump(root / 'details/status.json', {
        'stages': {'object_score_gpt': {'status': 'completed'}},
        'model_id': 'test', 'protocol_sha256': 'a' * 64,
    })
    with pytest.raises(ValueError, match='Unexpected evaluation stages'):
        evaluation(tmp_path, object_mode='local')
