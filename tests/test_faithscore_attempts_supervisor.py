import json
import os
from pathlib import Path
import signal

import pytest

from run import supervise_faithscore_attempts as sa


@pytest.fixture
def supervisor(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    job = tmp_path / "job"
    config = {"schema": sa.SCHEMA, "target_attempts": 1000, "image_count": 5000,
        "optimizer": {"name": "adamw", "lr": .002}, "init_checkpoint": "/base/checkpoint-000000",
        "train_command": ["python", "trainer.py", "--output-dir", str(job / "train"),
            "--budget-unit", "attempts", "--max-attempts", "1000", "--resume", "auto"],
        "eval_command_template": ["python", "evaluator.py", "--checkpoint", "{checkpoint_dir}",
            "--single-checkpoint", "--output-dir", str(job / "evaluation")]}
    return sa.AttemptsSupervisor(job, config, repo, poll_seconds=.001)


def complete_training(supervisor, monkeypatch, updates):
    train = supervisor.train_dir
    # The final suffix is intentional: the last image can skip, leaving an
    # update-count-named snapshot with an older history prefix elsewhere.
    checkpoint = train / f"checkpoint-{updates:06d}-attempt-00001000"
    checkpoint.mkdir(parents=True)
    counts = {"attempted": 1000, "updated": updates, "skipped": 1000 - updates}
    sa.atomic_write(train / "manifest.json", {
        "status": "completed", "budget_unit": "attempts", "target_attempts": 1000, "counts": counts})
    sa.atomic_write(checkpoint / "online_state.json", {
        "counts": counts, "budget_unit": "attempts", "target_attempts": 1000})
    sa.atomic_write(train / "latest_checkpoint.json", {
        "path": checkpoint.name, "state_sha256": sa.sha(checkpoint / "online_state.json"),
        "updated": updates, "attempted": 1000})

    def info(path):
        assert Path(path).resolve() == checkpoint
        return {"step": updates, "checkpoint": str(checkpoint), "model_base": "/base",
                "adapter_sha256": {"weights": "sealed-fixture"},
                "training_manifest": str(checkpoint / "online_state.json")}

    monkeypatch.setattr(sa, "checkpoint_info", info)
    return checkpoint


def complete_evaluation(supervisor):
    assert supervisor.training_complete()
    root = supervisor.eval_dir
    step = supervisor.state["final_update_count"]
    checkpoint = supervisor.state["final_checkpoint"]
    stages = {}
    for name in sa.STAGE_NAMES:
        artifact = root / f"details/{step:06d}-{name}.json"
        sa.atomic_write(artifact, {"step": step, "stage": name})
        stages[f"{step:06d}/{name}"] = {
            "status": "completed", "outputs_sha256": {str(artifact): sa.sha(artifact)}}
    sa.atomic_write(root / "results.json", {"status": "completed", "checkpoints": [
        {"step": step, "checkpoint": checkpoint, "metrics": {}}]})
    sa.atomic_write(root / "details/status.json", {"status": "completed", "stages": stages})
    sa.atomic_write(root / "details/protocol.json", {"checkpoints": [sa.checkpoint_info(checkpoint)]})


@pytest.mark.parametrize("updates", [0, 37])
def test_attempt_budget_evaluates_actual_final_snapshot_even_when_all_updates_skip(supervisor, monkeypatch, updates):
    calls = []

    def child(stage):
        calls.append(stage)
        supervisor.state["attempts_started"][stage] += 1
        if stage == "train":
            complete_training(supervisor, monkeypatch, updates)
        else:
            command = supervisor.child_command("eval")
            assert command[command.index("--checkpoint") + 1] == supervisor.state["final_checkpoint"]
            assert "attempt-00001000" in command[command.index("--checkpoint") + 1]
            assert not any("{" in item for item in command)
            complete_evaluation(supervisor)
        return 0

    monkeypatch.setattr(supervisor, "run_child", child)
    assert supervisor.run() == 0
    assert calls == ["train", "eval"]
    state = sa.read(supervisor.state_path)
    assert state["status"] == "completed" and state["target_attempts"] == 1000
    assert state["counts"] == {"attempted": 1000, "updated": updates, "skipped": 1000 - updates}
    assert state["final_update_count"] == updates and state["evaluation_completed_stages"] == 12
    assert "跳过更新也计入预算" in (supervisor.root / "experiment.md").read_text(encoding="utf-8")
    assert supervisor.run() == 0 and calls == ["train", "eval"]


def test_partial_attempt_budget_cannot_begin_evaluation(supervisor, monkeypatch):
    complete_training(supervisor, monkeypatch, 37)
    path = supervisor.train_dir / "manifest.json"
    value = sa.read(path)
    value["counts"] = {"attempted": 999, "updated": 37, "skipped": 962}
    sa.atomic_write(path, value)
    with pytest.raises(ValueError, match="exact inference-attempt budget"):
        supervisor.child_command("eval")


def test_snapshot_history_must_include_final_skipped_attempt(supervisor, monkeypatch):
    checkpoint = complete_training(supervisor, monkeypatch, 37)
    path = checkpoint / "online_state.json"
    value = sa.read(path)
    value["counts"] = {"attempted": 999, "updated": 37, "skipped": 962}
    sa.atomic_write(path, value)
    pointer = supervisor.train_dir / "latest_checkpoint.json"
    entry = sa.read(pointer)
    entry["state_sha256"] = sa.sha(path)
    sa.atomic_write(pointer, entry)
    with pytest.raises(ValueError, match="counters differ"):
        supervisor.training_complete()


def test_final_evaluation_must_bind_exact_checkpoint_and_artifacts(supervisor, monkeypatch):
    complete_training(supervisor, monkeypatch, 37)
    complete_evaluation(supervisor)
    assert supervisor.evaluation_complete()
    path = supervisor.eval_dir / "results.json"
    value = sa.read(path)
    value["checkpoints"][0]["checkpoint"] = str(supervisor.train_dir / "checkpoint-000037")
    sa.atomic_write(path, value)
    with pytest.raises(ValueError, match="exact final"):
        supervisor.evaluation_complete()
    value["checkpoints"][0]["checkpoint"] = supervisor.state["final_checkpoint"]
    sa.atomic_write(path, value)
    artifact = supervisor.eval_dir / "details/000037-amber_generate.json"
    artifact.write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        supervisor.evaluation_complete()


def test_success_exit_without_completed_attempt_budget_is_not_evaluated(supervisor, monkeypatch):
    calls = []
    monkeypatch.setattr(supervisor, "run_child", lambda stage: calls.append(stage) or 0)
    assert supervisor.run() == 1 and calls == ["train"]
    assert sa.read(supervisor.state_path)["status"] == "failed"


def test_config_change_requires_a_new_job(supervisor, monkeypatch):
    supervisor.root.mkdir()
    from run.supervise_faithscore_experiment import freeze_config
    freeze_config(supervisor.root, supervisor.config)
    supervisor.config["optimizer"]["lr"] = .003
    monkeypatch.setattr(supervisor, "run_child", lambda _: pytest.fail("configuration changed"))
    with pytest.raises(ValueError, match="configuration changed"):
        supervisor.run()


def test_training_retry_budget_never_triggers_evaluation(supervisor, monkeypatch):
    calls = []

    def fail(stage):
        calls.append(stage)
        supervisor.state["attempts_started"][stage] += 1
        return 9

    monkeypatch.setattr(supervisor, "run_child", fail)
    assert supervisor.run() == 1 and calls == ["train"] * 3
    assert supervisor.state["status"] == "failed"


def test_stop_reaches_owned_worker_and_does_not_restart(supervisor, monkeypatch):
    children, signals = [], []

    class Child:
        pid = 99999999
        returncode = None

        def poll(self):
            if self.returncode is None and not supervisor.stop_requested:
                supervisor.stop_requested, supervisor.stop_signal = True, signal.SIGTERM
            return self.returncode

        def wait(self):
            return self.returncode

    def popen(command, **kwargs):
        assert command == supervisor.config["train_command"]
        assert kwargs["start_new_session"]
        assert kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(supervisor.repo)
        child = Child()
        children.append(child)
        return child

    def forward(signum):
        signals.append(signum)
        supervisor.child.returncode = -int(signum)

    monkeypatch.setattr(sa.subprocess, "Popen", popen)
    monkeypatch.setattr(supervisor, "forward_signal", forward)
    assert supervisor.run() == 143
    assert len(children) == 1 and signals == [signal.SIGTERM]
    assert supervisor.state["status"] == "stopped_by_user"
    assert supervisor.run() == 143 and len(children) == 1


@pytest.mark.parametrize("field,value", [
    ("target_attempts", True), ("target_attempts", 999), ("image_count", 0),
    ("train_command", ["python", "trainer.py"]),
    ("eval_command_template", ["python", "eval.py", "--checkpoint", "/guessed/checkpoint-001000"]),
])
def test_invalid_or_mismatched_budget_is_rejected(supervisor, field, value):
    with pytest.raises(ValueError):
        sa.validate_config(dict(supervisor.config, **{field: value}))
