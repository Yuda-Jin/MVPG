import json
import os
from pathlib import Path
import signal

import pytest

from run import supervise_faithscore_experiment as es


@pytest.fixture
def experiment(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    job = tmp_path / "job"
    config = {"schema": es.SCHEMA, "target_updates": 1000, "image_count": 5000,
        "optimizer": {"name": "adamw", "lr": .002, "max_update_norm": .01},
        "init_checkpoint": "/original/checkpoint-000000", "eval_steps": [0, 1000],
        "train_command": ["python", "trainer.py", "--output-dir", str(job / "train"), "--resume", "auto"],
        "eval_command": ["python", "evaluator.py", "--output-dir", str(job / "eval")]}
    return es.Supervisor(job, config, repo, max_restarts=2, poll_seconds=.001)


def mark_training_complete(supervisor, monkeypatch):
    train = supervisor.train_dir
    checkpoint = train / "checkpoint-001000"
    checkpoint.mkdir(parents=True)
    es.atomic_write(train / "manifest.json", {"status": "completed", "counts": {
        "attempted": 1400, "updated": 1000, "skipped": 400}})
    es.atomic_write(checkpoint / "online_state.json", {"schema": "sealed-test-fixture"})
    es.atomic_write(train / "latest_checkpoint.json", {
        "path": checkpoint.name, "state_sha256": es.sha(checkpoint / "online_state.json")})
    monkeypatch.setattr(es, "checkpoint_info", lambda path: {
        "step": 1000, "checkpoint": str(checkpoint), "adapter_sha256": {"weights": "fixture"}})


def mark_evaluation_complete(supervisor):
    root = supervisor.eval_dir
    stages = {}
    for step in (0, 1000):
        for name in ("qa_generate", "qa_review", "qa_score", "mmhal_generate", "mmhal_score",
                     "pope_generate", "pope_score", "amber_generate", "amber_score",
                     "object_generate", "object_score_local", "object_score_gpt"):
            artifact = root / "details" / f"{step:06d}-{name}.json"
            es.atomic_write(artifact, {"step": step, "stage": name})
            stages[f"{step:06d}/{name}"] = {"status": "completed", "outputs_sha256": {str(artifact): es.sha(artifact)}}
    es.atomic_write(root / "details/status.json", {"status": "completed", "stages": stages})
    es.atomic_write(root / "results.json", {"status": "completed", "checkpoints": [{"step": 0}, {"step": 1000}]})


def test_training_finishes_and_is_verified_before_evaluation(experiment, monkeypatch):
    calls = []

    def child(stage):
        calls.append(stage)
        experiment.state["attempts_started"][stage] += 1
        if stage == "train":
            mark_training_complete(experiment, monkeypatch)
        else:
            assert experiment.training_complete()
            mark_evaluation_complete(experiment)
        return 0

    monkeypatch.setattr(experiment, "run_child", child)
    assert experiment.run() == 0
    assert calls == ["train", "eval"]
    state = es.read(experiment.state_path)
    assert state["status"] == "completed" and state["counts"]["updated"] == 1000
    assert state["evaluation_completed_stages"] == 24
    assert "评测汇总" in (experiment.root / "experiment.md").read_text(encoding="utf-8")
    assert experiment.run() == 0 and calls == ["train", "eval"]


def test_training_failures_are_bounded_and_never_start_evaluation(experiment, monkeypatch):
    calls = []

    def fail(stage):
        calls.append(stage)
        experiment.state["attempts_started"][stage] += 1
        return 9

    monkeypatch.setattr(experiment, "run_child", fail)
    assert experiment.run() == 1
    assert calls == ["train"] * 3
    assert es.read(experiment.state_path)["status"] == "failed"
    assert experiment.run() == 1 and len(calls) == 3


def test_target_exhaustion_does_not_retry(experiment, monkeypatch):
    es.atomic_write(experiment.train_dir / "manifest.json", {
        "status": "target_not_reached", "counts": {"attempted": 5000, "updated": 999, "skipped": 4001}})
    monkeypatch.setattr(experiment, "run_child", lambda _: pytest.fail("must not restart exhausted training"))
    assert experiment.run() == 1
    assert es.read(experiment.state_path)["status"] == "target_not_reached"


def test_zero_exit_without_sealed_target_cannot_start_evaluation(experiment, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, "run_child", lambda stage: calls.append(stage) or 0)
    assert experiment.run() == 1 and calls == ["train"]
    assert "verified target checkpoint" in es.read(experiment.state_path)["error"]


def test_stop_is_forwarded_and_prevents_restarts_or_evaluation(experiment, monkeypatch):
    processes, forwarded = [], []

    class Child:
        pid = 99999999

        def __init__(self):
            self.returncode = None

        def poll(self):
            if self.returncode is None and not experiment.stop_requested:
                experiment.stop_requested = True
                experiment.stop_signal = signal.SIGTERM
            return self.returncode

        def wait(self, **kwargs):
            return self.returncode

    def popen(command, **kwargs):
        assert command == experiment.config["train_command"]
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["OMP_NUM_THREADS"] == "8"
        assert kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(experiment.repo)
        child = Child()
        processes.append(child)
        return child

    def forward(signum):
        forwarded.append(signum)
        experiment.child.returncode = -int(signum)

    monkeypatch.setattr(es.subprocess, "Popen", popen)
    monkeypatch.setattr(experiment, "forward_signal", forward)
    assert experiment.run() == 143
    assert len(processes) == 1 and forwarded == [signal.SIGTERM]
    assert es.read(experiment.state_path)["status"] == "stopped_by_user"
    assert experiment.run() == 143 and len(processes) == 1


def test_config_drift_is_rejected(experiment, monkeypatch):
    experiment.root.mkdir()
    es.freeze_config(experiment.root, experiment.config)
    experiment.config["optimizer"]["lr"] = .003
    monkeypatch.setattr(experiment, "run_child", lambda _: pytest.fail("must reject drift"))
    with pytest.raises(ValueError, match="configuration changed"):
        experiment.run()


def test_tampered_final_checkpoint_is_a_failed_job(experiment, monkeypatch):
    mark_training_complete(experiment, monkeypatch)
    pointer = experiment.train_dir / "latest_checkpoint.json"
    value = es.read(pointer)
    value["state_sha256"] = "0" * 64
    es.atomic_write(pointer, value)
    monkeypatch.setattr(experiment, "run_child", lambda _: pytest.fail("must not train or evaluate tampered state"))
    assert experiment.run() == 1
    assert "state hash changed" in es.read(experiment.state_path)["error"]


def test_evaluation_requires_all_expected_stages_and_hashes(experiment):
    mark_evaluation_complete(experiment)
    assert experiment.evaluation_complete()
    state_file = experiment.eval_dir / "details/status.json"
    state = es.read(state_file)
    record = state["stages"]["001000/object_score_gpt"]
    artifact = Path(next(iter(record["outputs_sha256"])))
    artifact.write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        experiment.evaluation_complete()
    record["outputs_sha256"] = {str(artifact): es.sha(artifact)}
    record["status"] = "failed"
    es.atomic_write(state_file, state)
    with pytest.raises(ValueError, match="incomplete or failed"):
        experiment.evaluation_complete()


def test_checkpoint_completed_count_must_match_target(experiment, monkeypatch):
    mark_training_complete(experiment, monkeypatch)
    manifest = es.read(experiment.train_dir / "manifest.json")
    manifest["counts"]["updated"] = 999
    es.atomic_write(experiment.train_dir / "manifest.json", manifest)
    with pytest.raises(ValueError, match="target update count"):
        experiment.training_complete()


def test_supervisor_never_persists_environment_credentials(experiment, monkeypatch):
    secret = "not-a-real-key-do-not-write"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    class FinishedChild:
        pid = 99999999
        def poll(self): return 0
        def wait(self, **kwargs): return 0

    def popen(command, **kwargs):
        assert kwargs["env"]["OPENAI_API_KEY"] == secret
        return FinishedChild()

    experiment.root.mkdir()
    monkeypatch.setattr(es.subprocess, "Popen", popen)
    assert experiment.run_child("train") == 0
    assert secret not in "".join(path.read_text(encoding="utf-8") for path in experiment.root.iterdir() if path.is_file())


@pytest.mark.parametrize("field,value", [("target_updates", True), ("image_count", 0),
    ("eval_steps", [0, 500]), ("train_command", "python train.py")])
def test_invalid_config_is_rejected(experiment, field, value):
    config = dict(experiment.config, **{field: value})
    with pytest.raises(ValueError):
        es.validate_config(config)
