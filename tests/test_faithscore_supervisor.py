import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from run import supervise_faithscore_training as supervisor


def setup(monkeypatch, tmp_path, *, count=5000, training_status="completed"):
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None))
    job, data = tmp_path/"job", tmp_path/"data"
    (job/"train").mkdir(parents=True)
    data.mkdir()
    (data/"status.json").write_text(json.dumps({"stage":"complete","completed":count}))
    (job/"train/manifest.json").write_text(json.dumps({"status":training_status,"counts":{"updated":5000}}))
    calls = []
    def spawn(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(pid=123, returncode=0, poll=lambda:0)
    monkeypatch.setattr(supervisor.subprocess,"Popen",spawn)
    args = ["--job-dir",str(job),"--data-dir",str(data),"--repo",str(tmp_path),"--max-restarts","0"]
    return args, job, calls


def test_verified_dataset_then_target_checked_training(monkeypatch,tmp_path):
    args,job,calls = setup(monkeypatch,tmp_path)
    assert supervisor.main(args) == 0
    assert len(calls) == 2
    assert "--resume" in calls[1] and "--checkpoint-every" in calls[1]
    assert json.loads((job/"job_status.json").read_text())["status"] == "completed"


def test_partial_dataset_cannot_enter_training(monkeypatch,tmp_path):
    args,job,calls = setup(monkeypatch,tmp_path,count=4999)
    with pytest.raises(RuntimeError,match="not fully verified"):
        supervisor.main(args)
    assert len(calls) == 1
    assert json.loads((job/"job_status.json").read_text())["status"] == "failed"


def test_zero_exit_without_finished_target_is_failure(monkeypatch,tmp_path):
    args,job,calls = setup(monkeypatch,tmp_path,training_status="running")
    with pytest.raises(RuntimeError,match="training failed"):
        supervisor.main(args)
    assert json.loads((job/"job_status.json").read_text())["status"] == "failed"
