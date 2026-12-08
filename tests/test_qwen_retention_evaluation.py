import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from run import evaluate_checkpoint as ec
from run import evaluate_retention as er
from run import generate_qwen_benchmarks as gq


def settings():
    return dict(min_pixels=3136, max_pixels=12845056, padding_side="left",
                attn_implementation="sdpa", chat_template_sha256="a" * 64,
                training_sampling_defaults={"repetition_penalty": 1.0, "top_k": 50})


def zero_checkpoint(tmp_path):
    checkpoint = tmp_path / "train/checkpoint-000000"
    checkpoint.mkdir(parents=True)
    for name, data in {"adapter_model.bin": b"adapter", "adapter_config.json": b"{}",
                       "history.jsonl": b"", "rng_state.pt": b"rng"}.items():
        (checkpoint / name).write_bytes(data)
    state = {"schema": "current_policy_faithscore_claim_sgd_v1",
             "signature": {"model_name": str(tmp_path / "Qwen"), "student_family": "qwen25_vl",
                           "qwen_processor": settings()},
             "counts": {"attempted": 0, "updated": 0, "skipped": 0},
             "files": {p.name: ec.sha(p) for p in checkpoint.iterdir()}}
    (checkpoint / "online_state.json").write_text(json.dumps(state))
    (tmp_path / "Qwen").mkdir()
    (tmp_path / "Qwen/generation_config.json").write_text('{"repetition_penalty": 1.05}')
    return checkpoint, state


def plan_metadata_checkpoint(tmp_path):
    """Match the real trainer: backend signature plus native settings in config."""
    from mvpg_run.claim_feedback.checkpointing import backend_signature
    from mvpg_run.claim_feedback.online_training import _digest

    checkpoint, state = zero_checkpoint(tmp_path)
    backend_type = type("Qwen25VLBackend", (), {"__module__": "mvpg_run.claim_feedback.qwen_backend"})
    backend = backend_type()
    backend.model = SimpleNamespace(named_parameters=lambda: [])
    config = dict(model_name=str(tmp_path / "Qwen"), student_family="qwen25_vl", qwen_processor=settings())
    state["signature"] = backend_signature(backend, config)
    plan = dict(schema=state["schema"], signature=state["signature"], config=config, image_count=5000)
    state["plan_sha256"] = _digest(plan)
    (checkpoint.parent / "plan.json").write_text(json.dumps(plan))
    (checkpoint / "online_state.json").write_text(json.dumps(state))
    return checkpoint, state


def test_real_training_metadata_selects_native_qwen_generation_without_resealing(tmp_path):
    checkpoint, state = plan_metadata_checkpoint(tmp_path)
    assert "student_family" not in state["signature"]
    assert "qwen_processor" not in state["signature"]
    before = {p: p.read_bytes() for p in checkpoint.iterdir()}
    info = ec.checkpoint_info(checkpoint)
    assert info["student_family"] == "qwen25_vl" and info["qwen_processor"] == settings()
    for bench in er.BENCHMARKS:
        command = er.generation_command(bench, info, tmp_path / "answers", tmp_path / "questions", tmp_path, 4)
        assert command[2] == "run/generate_qwen_benchmarks.py"
        assert "--image_aspect_ratio" not in command and "--use-qlora" not in command
    assert {p: p.read_bytes() for p in checkpoint.iterdir()} == before


@pytest.mark.parametrize("damage", ["changed_plan", "missing_plan", "wrong_model", "wrong_family", "invalid_processor"])
def test_qwen_plan_metadata_is_verified_before_dispatch(tmp_path, damage):
    from mvpg_run.claim_feedback.online_training import _digest

    checkpoint, state = plan_metadata_checkpoint(tmp_path)
    path = checkpoint.parent / "plan.json"
    plan = ec.read(path)
    if damage == "missing_plan":
        path.unlink()
    else:
        if damage == "changed_plan":
            plan["config"]["qwen_processor"]["max_pixels"] += 1
        elif damage == "wrong_model":
            plan["config"]["model_name"] = str(tmp_path / "other")
        elif damage == "wrong_family":
            plan["config"]["student_family"] = "llava15"
        elif damage == "invalid_processor":
            plan["config"]["qwen_processor"]["padding_side"] = "right"
        path.write_text(json.dumps(plan))
        if damage != "changed_plan":
            state["plan_sha256"] = _digest(plan)
            (checkpoint / "online_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="sealed|base-model|native processor"):
        ec.checkpoint_info(checkpoint)


def test_checkpoint_preserves_native_processor_from_sealed_identity(tmp_path):
    checkpoint, state = zero_checkpoint(tmp_path)
    info = ec.checkpoint_info(checkpoint)
    assert info["student_family"] == "qwen25_vl"
    assert info["qwen_processor"] == settings()
    state["signature"]["qwen_processor"]["max_pixels"] = None
    (checkpoint / "online_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="native processor configuration"):
        ec.checkpoint_info(checkpoint)


def test_qwen_generation_does_not_receive_llava_template_or_square_padding(tmp_path):
    info = dict(checkpoint="/qwen/checkpoint", student_family="qwen25_vl")
    for bench in er.BENCHMARKS:
        command = er.generation_command(bench, info, tmp_path / "answers", tmp_path / "questions", tmp_path, 4)
        assert command[2] == "run/generate_qwen_benchmarks.py"
        assert command[command.index("--benchmark") + 1] == bench
        assert command[command.index("--batch-size") + 1] == "4"
        assert "--image_aspect_ratio" not in command and "--use-qlora" not in command


@pytest.mark.parametrize("checkpoint_factory", [zero_checkpoint, plan_metadata_checkpoint])
def test_native_protocol_and_old_scorer_executable_are_sealed(tmp_path, monkeypatch, checkpoint_factory):
    checkpoint, _ = checkpoint_factory(tmp_path)
    data = tmp_path / "data"
    (data / "mmhal").mkdir(parents=True)
    (data / "mmhal/response_template.json").write_text("[]")
    scorer = tmp_path / "scorer-python"
    scorer.write_text("existing interpreter")
    args = er.parse_args(["--checkpoint", str(checkpoint), "--single-checkpoint", "--output-dir", str(tmp_path / "eval"),
                          "--data-root", str(data), "--batch-size", "4", "--scorer-python", str(scorer)])
    # The backend agent creates this module independently; don't import/load it.
    backend_path = er.REPO / "mvpg_run/claim_feedback/qwen_backend.py"
    original_is_file, original_sha = Path.is_file, er.sha
    monkeypatch.setattr(Path, "is_file", lambda p: True if p == backend_path else original_is_file(p))
    monkeypatch.setattr(er, "sha", lambda p: "b" * 64 if p == backend_path else original_sha(p))
    protocol = er.make_protocol(args, {"GPT_MODEL": "deepseek-flash"})
    assert protocol["generation"]["qwen_processor"] == settings()
    assert protocol["generation"]["conv_mode"] == "native_qwen25vl"
    assert protocol["generation"]["image_aspect_ratio"] == "native_processor"
    assert protocol["generation"]["repetition_penalty"] == 1.05
    assert protocol["generation"]["native_generation_config_sha256"] == ec.sha(tmp_path / "Qwen/generation_config.json")
    assert protocol["generation"]["qwen_processor"]["training_sampling_defaults"]["repetition_penalty"] == 1.0
    assert protocol["generation"]["effective_batch_sizes"] == dict(qa=4, mmhal=1, pope=4, amber=4, object=1)
    assert protocol["scorer_python"] == str(scorer.resolve())
    assert protocol["scope"] == dict(qa=90, mmhal=96, pope_adversarial=3000, amber_generative=1004, object=300)


@pytest.mark.parametrize("bench", ["qa", "mmhal", "pope", "amber", "object"])
def test_native_generator_keeps_scorer_schema_order_and_special_suffix(tmp_path, monkeypatch, bench):
    from mvpg_run.released_generation import prompt_text
    monkeypatch.setitem(gq.COUNTS, bench, 2)
    rows = [{"id": i + 1, "question_id": i + 10, "question": "Describe", "text": "Is there a cat?",
             "query": "Describe the image", "image_id": i + 20, "gt_answer": "cat"} for i in range(2)]
    predictions = [({"index": i, "row": row, "image_path": f"image{i}"}, f"answer{i}") for i, row in enumerate(rows)]
    output = tmp_path / "answers.jsonl"
    assert gq.write_predictions(output, predictions, bench, rows, "qwen") == 2
    answers = json.loads(output.read_text()) if bench == "mmhal" else [json.loads(x) for x in output.read_text().splitlines()]
    field = {"amber": "response", "mmhal": "model_answer"}.get(bench, "text")
    assert [a[field] for a in answers] == ["answer0", "answer1"]
    if bench == "mmhal":
        assert [a["gt_answer"] for a in answers] == ["cat", "cat"]
    if bench == "object":
        assert [a["image_id"] for a in answers] == [20, 21]
    assert prompt_text(bench, rows[0]).endswith("\nAnswer the question using a single word or phrase.") == (bench == "pope")
    with pytest.raises(ValueError, match="question order"):
        gq.write_predictions(tmp_path / "wrong.jsonl", predictions[::-1], bench, rows, "qwen")


def test_qwen_receipt_rejects_a_different_adapter_and_pixel_policy(tmp_path, monkeypatch):
    monkeypatch.setitem(gq.COUNTS, "qa", 2)
    source, output = tmp_path / "questions", tmp_path / "answers"
    source.write_text("questions")
    output.write_text("answers")
    model = tmp_path / "Qwen"
    model.mkdir()
    (model / "generation_config.json").write_text('{"repetition_penalty": 1.05}')
    info = dict(checkpoint="/qwen/ckpt", adapter_sha256={"adapter_model.bin": "f" * 64},
                model_base=str(model), qwen_processor=settings())
    record = dict(schema="qwen25vl_checkpoint_generation_v1", benchmark="qa", **info,
                  student_family="qwen25_vl", source_sha256=ec.sha(source), answer_sha256=ec.sha(output),
                  answer_count=2, batch_size_requested=4, batch_size_effective=4,
                  generation=dict(temperature=0., num_beams=1, precision="bf16", max_new_tokens=1024,
                                  image_aspect_ratio="native_processor", chat_template="native_qwen25vl",
                                  **gq.native_generation_settings(model)))
    receipt = Path(str(output) + ".generation.json")
    receipt.write_text(json.dumps(record))
    gq.validate_receipt(output, info, source, "qa", 4)
    record["qwen_processor"] = dict(settings(), max_pixels=1024)
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="receipt differs"):
        gq.validate_receipt(output, info, source, "qa", 4)
    record["qwen_processor"] = settings()
    record["generation"]["repetition_penalty"] = 1.0
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="receipt differs"):
        gq.validate_receipt(output, info, source, "qa", 4)


def test_scores_use_selected_old_environment_without_changing_judge_or_metrics(tmp_path, monkeypatch):
    args = SimpleNamespace(output_dir=tmp_path / "eval", data_root=tmp_path, batch_size=4)
    protocol = dict(schema="test", judge={"model": "deepseek-flash"}, scope={},
                    scorer_python="/old-env/python", object_mode="local", checkpoints=[])
    run = er.Evaluation(args, protocol, {})
    commands = []
    monkeypatch.setattr(run, "stage", lambda step, name, command, *a, **kw: commands.append((name, command)) or True)
    run.score("qa", {"step": 5})
    run.score("object", {"step": 5})
    assert all(command[0] == "/old-env/python" for _, command in commands)
    assert [name for name, _ in commands] == ["qa_review", "qa_score", "object_score_local"]
    assert "--use_gpt" not in commands[-1][1]
