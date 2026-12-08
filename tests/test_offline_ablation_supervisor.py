"""CPU-only scheduling and protocol guards; no process or GPU is launched."""
import copy
import json
from pathlib import Path

import pytest

from run import run_faithscore_offline_ablation as driver


@pytest.fixture
def experiment(tmp_path):
    root, control = tmp_path / "offline", tmp_path / "online"
    root.mkdir()
    control.mkdir()
    return driver.OfflineExperiment(root, control)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def gate_environment(monkeypatch, experiment, states, alive):
    """One status snapshot per gate iteration, with explicit fake /proc state."""
    snapshots = iter(states)
    calls = {"memory": 0, "sleep": []}
    original_read, original_is_dir = driver.read, Path.is_dir
    status_path = experiment.control / "checkpoint_evaluation_20261113/status.json"

    def read(path):
        return copy.deepcopy(next(snapshots)) if Path(path) == status_path else original_read(path)

    def is_dir(path):
        if path.as_posix().startswith("/proc/"):
            return int(path.name) in alive
        return original_is_dir(path)

    def memory(command, **kwargs):
        assert command[0] == "nvidia-smi"
        calls["memory"] += 1
        return "80000\n"

    def sleep(seconds):
        # Memory must not even be queried before the serial sweep gate opens.
        assert calls["memory"] == 0
        calls["sleep"].append(seconds)

    monkeypatch.setattr(driver, "read", read)
    monkeypatch.setattr(Path, "is_dir", is_dir)
    monkeypatch.setattr(driver.subprocess, "check_output", memory)
    monkeypatch.setattr(driver.time, "sleep", sleep)
    return calls


def test_final_child_exit_handoff_waits_for_live_supervisor(monkeypatch, experiment):
    calls = gate_environment(monkeypatch, experiment, [
        {"stage": "evaluating", "image_attempts": 9000, "child_pid": 22, "pid": 11},
        {"stage": "completed", "pid": 11}], alive={11})
    experiment.wait_parallel_gate()
    assert calls == {"memory": 1, "sleep": [15]}
    receipt = driver.read(experiment.root / "parallel_start_receipt.json")
    assert receipt["sweep_stage"] == "completed"


def test_active_8000_does_not_release_gpu_gate(monkeypatch, experiment):
    calls = gate_environment(monkeypatch, experiment, [
        {"stage": "evaluating", "image_attempts": 8000, "child_pid": 22, "pid": 11},
        {"stage": "evaluating", "image_attempts": 9000, "child_pid": 33, "pid": 11}],
        alive={11, 22, 33})
    experiment.wait_parallel_gate()
    assert calls == {"memory": 1, "sleep": [15]}
    receipt = driver.read(experiment.root / "parallel_start_receipt.json")
    assert receipt["sweep_image_attempts"] == 9000


@pytest.mark.parametrize("snapshot,alive", [
    ({"stage": "evaluating", "image_attempts": 9000, "child_pid": 22, "pid": 11}, {11, 22}),
    ({"stage": "completed"}, set()),
])
def test_final_active_node_or_completed_sweep_releases_gate(monkeypatch, experiment, snapshot, alive):
    calls = gate_environment(monkeypatch, experiment, [snapshot], alive)
    experiment.wait_parallel_gate()
    assert calls == {"memory": 1, "sleep": []}


def test_failed_sweep_never_releases_gate(monkeypatch, experiment):
    calls = gate_environment(monkeypatch, experiment, [{"stage": "failed", "pid": 11}], {11})
    with pytest.raises(RuntimeError, match="sweep failed"):
        experiment.wait_parallel_gate()
    assert calls == {"memory": 0, "sleep": []}


@pytest.mark.parametrize("already_completed", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_collect_checks_feedback_protocol_after_new_or_cached_success(
        monkeypatch, experiment, already_completed, changed):
    from mvpg_run.claim_feedback import offline_feedback
    expected = {"name": "canonical_atomic", "decomposer_model": "deepseek-flash",
                "endpoint": "https://example.invalid/v1/chat/completions"}
    actual = dict(expected, decomposer_model="different-model") if changed else expected
    save(experiment.control / "train/plan.json", {"feedback": expected})
    target = experiment.root / "pilot_corpus/manifest.json"
    manifest = {"status": "completed", "feedback_protocol": actual}
    calls = {"child": 0, "integrity": 0}

    class CachedCorpus:
        def __init__(self, path, source, *, expected_images):
            assert path == experiment.root / "pilot_corpus"
            assert source == experiment.root / "pilot_images.jsonl"
            assert expected_images == 24

        def assert_integrity(self):
            calls["integrity"] += 1

    def child(stage, command):
        assert stage == "pilot_corpus" and command[2] == "run/prepare_faithscore_offline.py"
        calls["child"] += 1
        save(target, manifest)

    monkeypatch.setattr(offline_feedback, "FrozenCorpus", CachedCorpus)
    monkeypatch.setattr(experiment, "child", child)
    if already_completed:
        save(target, manifest)
    if changed:
        with pytest.raises(RuntimeError, match="feedback protocol differs from the online control"):
            experiment.collect(True)
    else:
        experiment.collect(True)
    assert calls == {"child": int(not already_completed), "integrity": int(already_completed)}


@pytest.mark.parametrize("pilot,images,presentations", [(True, 24, 48), (False, 5000, 10000)])
def test_training_command_keeps_per_answer_pure_kl_and_control_hyperparameters(
        monkeypatch, experiment, pilot, images, presentations):
    from run.train_faithscore_offline import build_parser
    commands = []

    class Captured(Exception):
        pass

    def child(stage, command, **kwargs):
        commands.append((stage, command, kwargs))
        raise Captured()

    monkeypatch.setattr(experiment, "child", child)
    with pytest.raises(Captured):
        experiment.train(pilot)
    stage, command, options = commands[0]
    assert command[:3] == [driver.PYTHON, "-u", "run/train_faithscore_offline.py"]
    args = build_parser().parse_args(command[3:])
    assert stage == ("pilot_train" if pilot else "train")
    assert options["initialized_directory"] == experiment.root / stage
    assert args.init_checkpoint == str(experiment.initial)
    assert args.expected_images == images and args.max_attempts == presentations
    assert args.corpus == str(experiment.root / ("pilot_corpus" if pilot else "corpus"))
    expected = {"budget_unit": "attempts", "batch_update_schedule": "per_sample_routed",
        "feedback_routing": "split_nll_kl", "positive_objective": "nll",
        "retention_objective": "reference_kl", "retention_kl_coefficient": .1,
        "optimizer": "adamw", "lr": .002, "optimizer_beta1": .9, "optimizer_beta2": .999,
        "optimizer_eps": 1e-8, "weight_decay": 0., "alpha": 1., "beta": 1.,
        "max_update_norm": .01, "lora_rank": 16, "lora_alpha": 32,
        "seed": 42, "rollout_batch_size": 4, "decomposition_batch_size": 1,
        "verifier_batch_size": 4, "canonicalize_uncertainty": True,
        "temperature": .7, "top_p": .9, "max_new_tokens": 256,
        "checkpoint_every_attempts": 1000, "checkpoint_every": 1000,
        "routing_window_size": 100, "audit_loss_change": True}
    assert {key: getattr(args, key) for key in expected} == expected
