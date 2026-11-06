from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from run import supervise_release_reproduction as supervisor


def test_turbo_imports_network_settings_and_bypasses_judge_only(monkeypatch,tmp_path):
    script=tmp_path/'network_turbo';script.write_text('mock')
    sourced=b'https_proxy=http://proxy.invalid:1234\0no_proxy=localhost,127.0.0.1\0REQUESTS_CA_BUNDLE=/safe/ca.pem\0UNRELATED_SECRET=do-not-import\0'
    monkeypatch.setattr(supervisor.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout=sourced))
    original={'EXISTING':'keep'}
    result=supervisor.academic_turbo_environment(original,'api.deepseek.com',source_path=script)
    assert original=={'EXISTING':'keep'}
    assert result['https_proxy']=='http://proxy.invalid:1234'
    assert result['REQUESTS_CA_BUNDLE']=='/safe/ca.pem'
    assert result['no_proxy']==result['NO_PROXY']=='localhost,127.0.0.1,api.deepseek.com'
    assert 'UNRELATED_SECRET' not in result


def test_turbo_requires_successful_https_proxy_setup(monkeypatch,tmp_path):
    script=tmp_path/'network_turbo';script.write_text('mock')
    monkeypatch.setattr(supervisor.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout=b''))
    with pytest.raises(ValueError,match='Could not enable'):
        supervisor.academic_turbo_environment({},'api.deepseek.com',source_path=script)
    monkeypatch.setattr(supervisor.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout=b'no_proxy=localhost\0'))
    with pytest.raises(ValueError,match='HTTPS proxy'):
        supervisor.academic_turbo_environment({},'api.deepseek.com',source_path=script)


def test_waiting_recovery_enters_after_lock_release(monkeypatch,tmp_path):
    attempts=[];sleeps=[];released=[]
    @contextmanager
    def lock(directory):
        attempts.append(directory)
        if len(attempts)<3:
            raise ValueError('busy')
        try:
            yield
        finally:
            released.append(True)
    monkeypatch.setattr(supervisor,'run_lock',lock)
    monkeypatch.setattr(supervisor.time,'sleep',sleeps.append)
    with supervisor.supervisor_lock(tmp_path,wait=True):
        assert len(attempts)==3
    assert sleeps==[30,30] and released==[True]


def test_default_supervisor_does_not_wait_for_duplicate(monkeypatch,tmp_path):
    @contextmanager
    def lock(directory):
        raise ValueError('busy')
        yield
    monkeypatch.setattr(supervisor,'run_lock',lock)
    with pytest.raises(ValueError,match='busy'):
        with supervisor.supervisor_lock(tmp_path):
            pytest.fail('cannot acquire busy lock')


def test_body_failure_does_not_trigger_wait_retry(monkeypatch,tmp_path):
    released=[]
    @contextmanager
    def lock(directory):
        try:
            yield
        finally:
            released.append(True)
    monkeypatch.setattr(supervisor,'run_lock',lock)
    monkeypatch.setattr(supervisor.time,'sleep',lambda _:pytest.fail('body failure must propagate'))
    with pytest.raises(ValueError,match='body'):
        with supervisor.supervisor_lock(tmp_path,wait=True):
            raise ValueError('body')
    assert released==[True]
