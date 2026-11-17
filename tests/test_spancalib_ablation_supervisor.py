"""CPU-only guards for training comparability and exact epoch evaluation."""
import ast
import json
from pathlib import Path

import pytest

from run import run_spancalib_ablation as driver


CONTROL_EVALUATOR = (Path(__file__).resolve().parents[1] /
    "output/mvpg_routedkl_experiments/per_sample_purekl_coco7b_2epoch_20261111/evaluate_epochs.py")


@pytest.fixture
def experiment(tmp_path):
    root, control = tmp_path / "span", tmp_path / "control"
    root.mkdir()
    control.mkdir()
    return driver.SpanCalibExperiment(root, control)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("pilot,attempts,phase", [(True, 24, "pilot"), (False, 10000, "train")])
def test_pilot_and_formal_share_control_initialization_and_training_settings(monkeypatch, experiment, pilot, attempts, phase):
    from run.train_faithscore_online import build_parser

    class Captured(Exception):
        pass

    commands = []

    def child(stage, command, **kwargs):
        commands.append((stage, command, kwargs))
        raise Captured()

    monkeypatch.setattr(experiment, "child", child)
    with pytest.raises(Captured):
        experiment.train(pilot)
    stage, command, options = commands[0]
    args = build_parser().parse_args(command[3:])
    assert stage == phase and options["initialized_directory"] == experiment.root / phase
    assert args.init_checkpoint == str(experiment.initial)
    assert args.expected_images == 5000 and args.max_attempts == attempts
    assert args.input == str(driver.DATA)
    expected = {"budget_unit": "attempts", "batch_update_schedule": "per_sample_routed",
        "feedback_routing": "split_nll_kl", "positive_objective": "nll",
        "retention_objective": "reference_kl", "retention_kl_coefficient": .1,
        "optimizer": "adamw", "lr": .002, "optimizer_beta1": .9, "optimizer_beta2": .999,
        "optimizer_eps": 1e-8, "weight_decay": 0., "alpha": 1., "beta": 1.,
        "max_update_norm": .01, "lora_rank": 16, "lora_alpha": 32,
        "seed": 42, "rollout_batch_size": 4, "verifier_batch_size": 1,
        "canonicalize_uncertainty": False, "temperature": .7, "top_p": .9, "max_new_tokens": 256,
        "checkpoint_every_attempts": 1000, "checkpoint_every": 1000,
        "routing_window_size": 100, "audit_loss_change": True}
    assert {key: getattr(args, key) for key in expected} == expected
    assert args.verifier_model is None and args.decomposer_model is None
    assert args.spancalib_model_root == Path(driver.SPAN_ROOT)
    assert args.spancalib_python == Path(driver.SPAN_PYTHON)


def test_evaluator_only_changes_identity_and_report_metadata():
    if not CONTROL_EVALUATOR.exists():
        pytest.skip("Control evaluator is a local archive; deployment seals it independently")
    original = CONTROL_EVALUATOR.read_text(encoding="utf-8")
    adapted = driver.adapt_evaluator(original)
    old, new = ast.parse(original), ast.parse(adapted)

    def methods(module):
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef))
        return {node.name: ast.dump(node) for node in cls.body if isinstance(node, ast.FunctionDef)}

    before, after = methods(old), methods(new)
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {"identify_checkpoints", "report"}
    assert 'and plan["settings"]["optimizer"]["update_policy"] == "per_sample_correction_or_reference_kl_v1"' in adapted
    assert 'and pointer["state_sha256"] == final["state_sha256"]' in adapted
    assert driver.SPAN_EXECUTION in adapted
    assert "released_spancalib_union_calibrated_strict_v1" in adapted


def test_unknown_evaluator_is_not_silently_rewritten():
    with pytest.raises(RuntimeError, match="identity/display"):
        driver.adapt_evaluator("# newer evaluator has different guards")


def test_completed_training_is_verified_without_launching_another_child(monkeypatch, experiment):
    manifest = {"status": "completed", "counts": {"attempted": 10000}}
    save(experiment.root / "train/manifest.json", manifest)
    calls = []
    monkeypatch.setattr(experiment, "child", lambda *a, **kw: pytest.fail("Completed training must not relaunch"))
    monkeypatch.setattr(experiment, "validate_initialization", lambda directory: calls.append(directory))
    monkeypatch.setattr(experiment, "validate_plan", lambda directory, attempts: manifest)
    assert experiment.train(False) == manifest
    assert calls == [experiment.root / "train"]


def test_completed_wrong_budget_is_rejected(monkeypatch, experiment):
    manifest = {"status": "completed", "counts": {"attempted": 9996}}
    save(experiment.root / "train/manifest.json", manifest)
    monkeypatch.setattr(experiment, "validate_initialization", lambda directory: None)
    monkeypatch.setattr(experiment, "validate_plan", lambda directory, attempts: manifest)
    with pytest.raises(RuntimeError, match="image-attempt budget"):
        experiment.train(False)
