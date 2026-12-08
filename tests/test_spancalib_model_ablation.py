"""Model-specific command and evaluator isolation, without model/GPU loading."""
import ast
from pathlib import Path

import pytest

from run import run_spancalib_model_ablation as driver
from run.train_faithscore_online import build_parser


@pytest.mark.parametrize("model_key", ["llava13b", "qwen25vl7b"])
@pytest.mark.parametrize("pilot,attempts", [(True, 24), (False, 10000)])
def test_command_preserves_native_model_and_uses_its_zero_adapter(tmp_path, monkeypatch, model_key, pilot, attempts):
    run = driver.ModelSpanCalibExperiment(tmp_path / model_key, tmp_path / "control", model_key)
    profile = driver.PROFILES[model_key]
    calls = []

    class Captured(Exception):
        pass

    def child(stage, command, **kwargs):
        calls.append(command)
        raise Captured()

    monkeypatch.setattr(run, "child", child)
    with pytest.raises(Captured):
        run.train(pilot)
    command, = calls
    assert command[0] == profile["python"]
    args = build_parser().parse_args(command[3:])
    assert args.model_name == profile["model"] and args.student_family == profile["family"]
    assert args.init_checkpoint == str(run.initial)
    assert args.max_attempts == attempts and args.expected_images == 5000
    assert args.verifier_model is None and args.verifier_python is None
    assert args.decomposer_model is None and not args.canonicalize_uncertainty
    assert args.spancalib_model_root == Path(driver.common.SPAN_ROOT)
    assert args.spancalib_python == Path(driver.common.SPAN_PYTHON)
    assert args.retention_objective == "reference_kl" and args.retention_kl_coefficient == .1
    assert args.batch_update_schedule == "per_sample_routed" and args.rollout_batch_size == 4
    assert args.verifier_batch_size == 1 and args.lr == .002 and args.max_update_norm == .01
    assert args.checkpoint_every == 1000 and args.checkpoint_every_attempts == 1000
    assert args.routing_window_size == 100 and args.optimizer == "adamw"
    assert args.lora_rank == 16 and args.lora_alpha == 32
    if model_key == "qwen25vl7b":
        assert (args.qwen_min_pixels, args.qwen_max_pixels, args.qwen_attention_implementation) == (3136, 12845056, "sdpa")
    else:
        assert args.qwen_min_pixels is None and args.qwen_max_pixels is None


@pytest.mark.parametrize("model_key,control_name", [
    ("llava13b", "per_sample_purekl_coco13b_2epoch_20261110"),
    ("qwen25vl7b", "per_sample_purekl_coco_qwen25vl7b_2epoch_20261111"),
])
def test_evaluator_retains_all_scoring_and_checkpoint_checks(model_key, control_name):
    path = Path(__file__).resolve().parents[1] / "output/mvpg_routedkl_experiments" / control_name / "evaluate_epochs.py"
    if not path.exists():
        pytest.skip("Control archive absent locally; deployed supervisor validates it")
    before = path.read_text(encoding="utf-8")
    after = driver.adapt_model_evaluator(before, model_key)

    def methods(source):
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
        return {n.name: ast.dump(n) for n in node.body if isinstance(n, ast.FunctionDef)}

    original, adapted = methods(before), methods(after)
    assert {key for key in original if original[key] != adapted[key]} == {"identify_checkpoints", "report"}
    assert driver.common.SPAN_EXECUTION in after
    assert 'and pointer["state_sha256"] == final["state_sha256"]' in after
    assert 'and plan["settings"]["optimizer"]["update_policy"] == "per_sample_correction_or_reference_kl_v1"' in after
    other_key = "qwen25vl7b" if model_key == "llava13b" else "llava13b"
    with pytest.raises(RuntimeError, match="identity/display"):
        driver.adapt_model_evaluator(before, other_key)


def test_model_initializers_are_different_and_not_pilot_results():
    profiles = driver.PROFILES
    assert profiles["llava13b"]["initial_sha"] != profiles["qwen25vl7b"]["initial_sha"]
    for key in profiles:
        run = driver.ModelSpanCalibExperiment(Path("new") / key, Path("control") / key, key)
        assert run.initial == run.control / "pilot/checkpoint-000000"
        assert run.initial != run.root / "pilot/checkpoint-000000"
