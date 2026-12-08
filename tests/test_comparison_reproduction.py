import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from mvpg_run import comparison_reproduction as cr


def test_chunked_download_retries_preserve_pin_and_resume_options():
    from requests.exceptions import ChunkedEncodingError
    calls=[]; delays=[]
    def download(**kwargs):
        calls.append(kwargs)
        if len(calls)<3:raise ChunkedEncodingError('truncated stream')
        return '/cache/model.bin'
    options={'repo_id':'test/model','filename':'model.bin','revision':'a'*40,
             'resume_download':True,'token':False}
    assert cr.download_with_retry(download,sleep_fn=delays.append,**options)=='/cache/model.bin'
    assert calls==[options]*3 and delays==[2,4]


@pytest.mark.parametrize('status',[401,403,404])
def test_permanent_hub_error_is_not_retried(status):
    from requests import Response
    from requests.exceptions import HTTPError
    response=Response();response.status_code=status
    calls=[]
    def download(**kwargs):
        calls.append(kwargs);raise HTTPError('permanent',response=response)
    with pytest.raises(HTTPError):
        cr.download_with_retry(download,sleep_fn=lambda _:pytest.fail('unexpected retry'),
                               repo_id='test/model',filename='model.bin')
    assert len(calls)==1


def test_repeated_network_failure_has_bounded_attempts():
    from requests.exceptions import ConnectionError
    calls=[]
    def download(**kwargs):
        calls.append(kwargs);raise ConnectionError('offline')
    with pytest.raises(ConnectionError):
        cr.download_with_retry(download,max_attempts=3,sleep_fn=lambda _:None,
                               repo_id='test/model',filename='model.bin')
    assert len(calls)==3


@pytest.mark.parametrize('status',[429,503])
def test_retryable_hub_http_status(status):
    from requests import Response
    from requests.exceptions import HTTPError
    response=Response();response.status_code=status
    assert cr.retryable_download_error(HTTPError('temporary',response=response))
    assert not cr.retryable_download_error(ValueError('checksum mismatch'))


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


def test_user_skip_clears_metrics_and_is_never_retried(tmp_path,monkeypatch):
    source,manifest,_=fixture_table(tmp_path)
    plan=cr.make_plan(source,manifest,tmp_path/'run')
    row=plan['rows'][1]
    row.update({column:'1' for column in cr.METRICS})
    row['Protocol SHA256']='old-partial'
    cr.skip_jobs(plan,{'sentinel'},'用户暂时跳过')
    assert row['Reproduction Status']=='skipped_user'
    assert all(row[column]=='' for column in cr.METRICS)
    assert row['Protocol SHA256']==''
    def forbidden(*a,**kw):pytest.fail('Skipped job must not download or evaluate')
    monkeypatch.setattr(cr,'prepare_component',forbidden)
    assert cr.run_queue(plan,tmp_path/'run',data_root=tmp_path,cache_root=tmp_path,
                        env_file=tmp_path/'.env',project_root=tmp_path,selected_ids={'sentinel'})
    assert plan['jobs'][1]['attempts']==0


def test_skip_validation_does_not_erase_completed_results(tmp_path):
    source,manifest,_=fixture_table(tmp_path)
    plan=cr.make_plan(source,manifest,tmp_path/'run')
    plan['jobs'][0]['status']='completed'
    previous=json.dumps(plan,sort_keys=True)
    with pytest.raises(ValueError,match='completed'):
        cr.skip_jobs(plan,{'base','sentinel'},'skip')
    assert json.dumps(plan,sort_keys=True)==previous
    with pytest.raises(ValueError,match='known'):
        cr.skip_jobs(plan,{'typo'},'skip')


def test_cli_skip_persists_blank_row_and_keeps_other_rows(tmp_path):
    from run.reproduce_comparison import main
    source,manifest,_=fixture_table(tmp_path)
    cr.make_plan(source,manifest,tmp_path/'run')
    assert main(['skip','--output-dir',str(tmp_path/'run'),'--jobs','sentinel'])==0
    saved=cr.read_json(tmp_path/'run/details/plan.json')
    assert saved['jobs'][1]['status']=='skipped_user'
    assert saved['rows'][2]['Result Source']=='paper_reported_fallback'
    assert all(saved['rows'][2][column]=='9' for column in cr.METRICS)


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


def test_hub_checkpoint_subfolder_uses_pinned_nested_cache(tmp_path, monkeypatch):
    payload = b'official stage-one weights'
    revision = 'a' * 40
    subfolder = 'checkpoint-45400/lora'
    item = {'path': 'adapter_model.bin', 'size': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest()}
    component = {'repo_id': 'test/povid', 'revision': revision,
                 'subfolder': subfolder, 'files': [item]}
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs['local_dir']) / kwargs['subfolder'] / kwargs['filename']
        path.write_bytes(payload)
        return str(path)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(cr.shutil, 'disk_usage', lambda _: SimpleNamespace(free=20 * 1024**3))
    endpoint = 'https://example.org'
    prepared = cr.prepare_component(component, tmp_path, endpoint=endpoint)
    repo_root = tmp_path / 'test--povid' / revision
    assert calls[0]['repo_id'] == component['repo_id']
    assert calls[0]['revision'] == revision
    assert calls[0]['subfolder'] == subfolder
    assert calls[0]['filename'] == item['path']
    assert Path(calls[0]['local_dir']) == repo_root
    assert calls[0]['token'] is False
    assert calls[0]['endpoint'] == endpoint
    assert Path(prepared['local_path']) == repo_root / subfolder
    assert cr.read_json(prepared['receipt'])['files'] == [item]
    cr.prepare_component(component, tmp_path, endpoint=endpoint)
    assert len(calls) == 1


@pytest.mark.parametrize('tampered', [False, True])
def test_modelscope_download_verifies_bytes_before_publication(tmp_path, monkeypatch, tampered):
    payload = b'official'
    revision = 'b' * 40
    item = {'path': 'adapter_model.bin', 'size': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest()}
    component = {'repo_id': 'author/model', 'provider': 'modelscope',
                 'revision': revision, 'files': [item]}
    destination = tmp_path / 'author--model' / revision
    destination.mkdir(parents=True)
    partial = destination / '.adapter_model.bin.incomplete'
    partial.write_bytes(payload[:3])

    def run(command, *, check):
        assert check
        assert command[command.index('--continue-at') + 1] == '-'
        assert Path(command[command.index('--output') + 1]) == partial
        assert partial.read_bytes() == payload[:3]
        url = urlsplit(command[-1])
        assert (url.scheme, url.netloc, url.path) == (
            'https', 'modelscope.cn', '/api/v1/models/author/model/repo')
        assert parse_qs(url.query) == {'Revision': [revision], 'FilePath': [item['path']]}
        partial.write_bytes(b'tampered' if tampered else payload)

    monkeypatch.setattr(cr.subprocess, 'run', run)
    monkeypatch.setattr(cr.shutil, 'disk_usage', lambda _: SimpleNamespace(free=20 * 1024**3))
    target = destination / item['path']
    if tampered:
        with pytest.raises(ValueError, match='pinned size/SHA256'):
            cr.prepare_component(component, tmp_path)
        assert not target.exists()
        assert not (destination / 'verified_files.json').exists()
    else:
        prepared = cr.prepare_component(component, tmp_path)
        assert target.read_bytes() == payload
        assert not partial.exists()
        assert cr.read_json(prepared['receipt'])['files'] == [item]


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


def test_lexical_plan_and_result_exclude_gpt_object_scores(tmp_path):
    source, manifest, _ = fixture_table(tmp_path)
    plan = cr.make_plan(source, manifest, tmp_path/'run', object_mode='local')
    assert plan['object_mode'] == 'local'
    assert all(plan['rows'][2][k] == '' for k in (*cr.OBJECT_COLUMNS, *cr.MMHAL_COLUMNS))
    assert plan['rows'][2]['AMBER(1004) Cover up (%)'] == '9'
    with pytest.raises(ValueError, match='mode changed'):
        cr.make_plan(source, manifest, tmp_path/'run')

    spec, result = complete_result()
    with pytest.raises(ValueError, match='mode differs'):
        cr.validate_complete_result(result, spec, object_mode='local')
    result['object_mode'] = 'local'
    result['stages'].pop('object_score_gpt')
    result['metrics'].update(object_hal_local_chairs=12.5, object_hal_local_chairi=3.7)
    cr.validate_complete_result(result, spec, object_mode='local')
    row = {}
    cr.fill_metrics(row, result['metrics'], object_mode='local')
    assert [row[k] for k in cr.OBJECT_COLUMNS] == ['12.5', '3.7']
