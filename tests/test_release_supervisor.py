from contextlib import contextmanager

import pytest

from run import supervise_release_reproduction as supervisor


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
