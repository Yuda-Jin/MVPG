import csv
import hashlib
import json
from pathlib import Path

import pytest

from mvpg_run import comparison_reproduction as cr


def fixture_table(tmp_path):
    headers=['Base Model','Algorithm','Variant','Data Size','Data Unit','Feedback',*cr.METRICS,
             'Result Source','Source URL','Source Table','Evaluation Judge','Base Match','Notes','Source Path']
    rows=[]
    for algorithm in ['Base','SENTINEL','TARS','OURS']:
        row={h:'' for h in headers}
        row.update({'Base Model':'test/base','Algorithm':algorithm,'Result Source':'paper_reported',
                    'Source URL':'https://example.org/paper','Evaluation Judge':'paperjudge'})
        for h in cr.METRICS:row[h]='9'
        rows.append(row)
    source=tmp_path/'paper.csv';cr.export_csv(source,headers,rows)
    component={'repo_id':'test/base','revision':'a'*40,'files':[]}
    manifest={'jobs':[{'id':'base','algorithm':'Base','base_model':component,'release':None,'backend':'llava15'},
                      {'id':'sentinel','algorithm':'SENTINEL','base_model':component,'release':dict(component,repo_id='test/sentinel'),'backend':'llava15'}]}
    return source,manifest,rows


def test_pending_public_weights_do_not_borrow_paper_scores(tmp_path):
    source,manifest,_=fixture_table(tmp_path)
    plan=cr.make_plan(source,manifest,tmp_path/'run')
    for row in plan['rows'][:2]:
        assert row['Reproduction Status']=='pending'
        assert all(row[c]=='' for c in cr.METRICS)
    assert plan['rows'][2]['Reproduction Status']=='paper_only'
    assert all(plan['rows'][2][c]=='9' for c in cr.METRICS)
    assert plan['rows'][2]['Evaluation Judge']=='paperjudge'
    assert all(plan['rows'][3][c]=='' for c in cr.METRICS)
    assert len(plan['jobs'])==2


def test_resume_never_silently_accepts_edited_source(tmp_path):
    source,manifest,_=fixture_table(tmp_path)
    cr.make_plan(source,manifest,tmp_path/'run')
    source.write_bytes(source.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='changed'):
        cr.make_plan(source,manifest,tmp_path/'run')


def test_unknown_selected_job_is_rejected_before_evaluation(tmp_path):
    from run.reproduce_comparison import main
    source,manifest,_=fixture_table(tmp_path)
    cr.make_plan(source,manifest,tmp_path/'run')
    with pytest.raises(SystemExit) as exc:
        main(['run','--output-dir',str(tmp_path/'run'),'--jobs','typo_model'])
    assert exc.value.code==2
    assert not (tmp_path/'run'/'results.csv').exists()


def test_failed_public_model_keeps_blank_metrics(tmp_path,monkeypatch):
    source,manifest,_=fixture_table(tmp_path)
    plan=cr.make_plan(source,manifest,tmp_path/'run')
    def broken(*a,**kw):raise OSError('offline')
    monkeypatch.setattr(cr,'prepare_component',broken)
    assert not cr.run_queue(plan,tmp_path/'run',data_root=tmp_path,cache_root=tmp_path,
                            env_file=tmp_path/'.env',project_root=tmp_path)
    assert all(j['status']=='failed' for j in plan['jobs'])
    assert all(plan['rows'][0][c]=='' for c in cr.METRICS)
    assert all(plan['rows'][2][c]=='9' for c in cr.METRICS)


def test_verified_local_cache_uses_git_blob_for_small_config_and_carries_sha(tmp_path):
    cached=tmp_path/'cached';cached.mkdir()
    content=b'{"model_type":"dummy"}'
    (cached/'config.json').write_bytes(content)
    component={'repo_id':'test/model','revision':'a'*40,'files':[{'path':'config.json','size':len(content),
       'git_blob_sha1':hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()}],
       'local_candidates':[str(cached)]}
    prepared=cr.prepare_component(component,tmp_path/'cache')
    assert prepared['files'][0]['sha256']==hashlib.sha256(content).hexdigest()
    assert cr.verify_file(Path(prepared['local_path'])/'config.json',prepared['files'][0])


def test_symlink_escape_path_rejected(tmp_path):
    with pytest.raises(ValueError,match='Unsafe'):
        cr.prepare_component({'repo_id':'test/model','revision':'a'*40,
          'files':[{'path':'../outside','size':5,'sha256':'a'*64}]},tmp_path)


def complete_result():
    spec={'id':'model','base_model':{'repo_id':'test/base','revision':'a'*40},'release':None}
    names=['qa_generate','qa_review','qa_score','mmhal_generate','mmhal_score',
           'pope_generate','pope_score','amber_generate','amber_score','object_generate','object_score_local','object_score_gpt']
    result={'schema':'released_model_evaluation_v1','status':'completed','training_step':None,
            'model':spec,'scope':cr.SCOPE,'stages':{n:{'status':'completed'} for n in names},
            'metrics':{key:0.5 for key,_ in cr.METRICS.values()}}
    return spec,result


@pytest.mark.parametrize('damage',['other_model','other_revision','partial','nan','training_step','missing_stage'])
def test_registration_rejects_wrong_or_partial_results(damage):
    spec,result=complete_result()
    result=json.loads(json.dumps(result))
    if damage=='other_model':result['model']['id']='other'
    elif damage=='other_revision':result['model']['base_model']['revision']='b'*40
    elif damage=='partial':result['status']='incomplete'
    elif damage=='nan':result['metrics']['amber_chair']=float('nan')
    elif damage=='training_step':result['training_step']=0
    elif damage=='missing_stage':result['stages'].pop('qa_review')
    with pytest.raises(ValueError):cr.validate_complete_result(result,spec)


def test_completed_metric_units_are_explicit():
    _,result=complete_result();row={};cr.fill_metrics(row,result['metrics'])
    assert row['POPE-Adversarial(3000) Acc up (%)']=='50.0'
    assert row['MMHal(96) HalRate down (0-1)']=='0.5'
    assert row['AMBER(1004) CHAIR down (%)']=='0.5'
