import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from run import evaluate_retention as er


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def amber(tmp_path):
    source, answer = tmp_path / "source.json", tmp_path / "answer.jsonl"
    rows = [{"id": index, "response": "a dog"} for index in range(1, 1005)]
    er.dump(source, [{"id": row["id"]} for row in rows])
    jsonl(answer, rows)
    return source, answer, rows


def test_generative_amber_does_not_require_discriminative_answers(amber):
    source, answer, _ = amber
    assert er.validate_answers("amber", answer, source) == 1004


@pytest.mark.parametrize("damage", ["partial", "reverse", "duplicate", "missing_text"])
def test_generative_amber_rejects_misalignment(amber, damage):
    source, answer, rows = amber
    if damage == "partial":
        rows.pop()
    elif damage == "reverse":
        rows.reverse()
    elif damage == "duplicate":
        rows[-1]["id"] = rows[0]["id"]
    else:
        rows[0].pop("response")
    jsonl(answer, rows)
    with pytest.raises(ValueError):
        er.validate_answers("amber", answer, source)


def test_same_greedy_protocol_and_supported_batch_arguments(tmp_path):
    info = {"model_base": "/base", "checkpoint": "/adapter"}
    for bench in er.BENCHMARKS:
        command = er.generation_command(bench, info, tmp_path / "out", tmp_path / "questions", tmp_path, 16)
        assert command[command.index("--temperature") + 1] == "0.0"
        assert command[command.index("--image_aspect_ratio") + 1] == "pad"
        assert ("--batch-size" in command) == (bench in ("qa", "pope", "amber"))
        assert ("--short_eval" in command) == (bench == "pope")


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    args = SimpleNamespace(output_dir=tmp_path / "evaluation", data_root=tmp_path / "data", batch_size=16)
    protocol = {"schema": "test", "judge": {"model": "deepseek-flash"}, "scope": {},
                "checkpoints": [{"step": 0, "checkpoint": "/base"}, {"step": 500, "checkpoint": "/trained"}]}
    evaluation = er.Evaluation(args, protocol, {})
    evaluation.details.mkdir(parents=True)
    monkeypatch.setattr(evaluation, "publish", lambda: None)
    return evaluation


def test_resume_requires_input_and_output_hashes(evaluation, tmp_path, monkeypatch):
    source, answer = tmp_path / "input", tmp_path / "answer"
    source.write_text("first")
    calls = []

    def run(*args, **kwargs):
        calls.append(True)
        answer.write_text("new answer")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(er.subprocess, "run", run)
    invoke = lambda: evaluation.stage(0, "qa_generate", ["fake"], [source], [answer],
                                      lambda: er.require(answer.read_text() == "new answer", "bad answer"))
    assert invoke() and invoke()
    assert len(calls) == 1
    answer.write_text("edited answer")
    assert invoke()
    assert len(calls) == 2
    assert list(tmp_path.glob("answer.incomplete.*"))
    source.write_text("second")
    assert invoke() and len(calls) == 3


def test_failed_stage_cannot_become_completed_from_an_old_score(evaluation, tmp_path, monkeypatch):
    source, review = tmp_path / "input", tmp_path / "review"
    source.write_text("input")
    review.write_text("old score")
    monkeypatch.setattr(er.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    assert not evaluation.stage(0, "qa_score", ["fake"], [source], [review], lambda: True)
    assert evaluation.state["stages"]["000000/qa_score"]["status"] == "failed"
    monkeypatch.setattr(er.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert evaluation.stage(500, "qa_score", ["fake"], [source], [review], lambda: True)


def test_regeneration_invalidates_dependent_scores(evaluation, tmp_path, monkeypatch):
    source, answer = tmp_path / "input", tmp_path / "answer"
    source.write_text("input")
    evaluation.state["stages"]["000000/qa_score"] = {"status": "completed"}
    root, _ = evaluation.paths_for(0, "qa")
    review = root / "reviews/qa.jsonl"
    review.write_text("stale review")

    def run(*args, **kwargs):
        answer.write_text("new")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(er.subprocess, "run", run)
    assert evaluation.stage(0, "qa_generate", ["fake"], [source], [answer], lambda: True)
    assert evaluation.state["stages"]["000000/qa_score"]["status"] == "blocked"
    assert not review.exists() and list(review.parent.glob("qa.jsonl.incomplete.*"))


def test_report_preserves_general_score_and_deltas(evaluation, monkeypatch):
    monkeypatch.undo()
    for step, value in [(0, 78.5), (500, 72.0)]:
        root, _ = evaluation.paths_for(step, "qa")
        (root / "logs/qa_score.log").write_text(f"all {value}\n")
        evaluation.state["stages"][f"{step:06d}/qa_score"] = {"status": "completed"}
    evaluation.publish()
    report = er.read(evaluation.root / "results.json")
    assert report["checkpoints"][1]["metrics"]["llava_bench_gpt_score"] == 72.0
    assert report["checkpoints"][1]["deltas_from_step0"]["llava_bench_gpt_score"] == -6.5
    text = (evaluation.root / "results.md").read_text(encoding="utf-8")
    assert "LLaVA-Bench" in text and "-6.50" in text and "DeepSeek judge" in text


def test_mmhal_keeps_one_question_resolution(tmp_path):
    review = tmp_path / "review.json"
    er.dump(review, ["Rating: 2"] + ["Rating: 4"] * 95)
    metrics = er.exact_mmhal_metrics(review)
    assert metrics["mmhal_hallucination_rate"] == 1 / 96
    assert metrics["mmhal_avg_score"] == (2 + 95 * 4) / 96


def test_external_adoption_checks_decoding_command(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "REPO", tmp_path)
    implementation = tmp_path / "eval_llava_rlhf_coco/model_vqa.py"
    implementation.parent.mkdir()
    implementation.write_text("generation")
    source = tmp_path / "questions.jsonl"
    source.write_text("question")
    info = {"checkpoint": "/adapter", "model_base": "/model", "step": 0, "adapter_sha256": {"weights": "hash"}}
    command = er.generation_command("qa", info, tmp_path / "out", source, tmp_path, 16)
    receipt = tmp_path / "receipt.json"
    record = dict(info, source_sha256=er.sha(source), implementation_sha256=er.sha(implementation),
                  batch_size=16, temperature=0.0, image_aspect_ratio="pad", test_prompt="", command=command)
    er.dump(receipt, record)
    er.external_generation_valid(receipt, info, source, 16)
    command[command.index("--temperature") + 1] = "1.0"
    er.dump(receipt, record)
    with pytest.raises(ValueError, match="command differs"):
        er.external_generation_valid(receipt, info, source, 16)


def test_steps_need_baseline_and_unique_increasing_updates(tmp_path):
    common = ["--training-dir", str(tmp_path), "--output-dir", str(tmp_path), "--data-root", str(tmp_path)]
    for steps in ("500,1000", "0,500,500", "0,1000,500", "0,-1"):
        with pytest.raises(SystemExit):
            er.parse_args(common + ["--steps", steps])


def test_explicit_single_checkpoint_accepts_only_one_nonnegative_step(tmp_path):
    common = ["--training-dir", str(tmp_path), "--output-dir", str(tmp_path),
              "--data-root", str(tmp_path), "--single-checkpoint"]
    args = er.parse_args(common + ["--steps", "500"])
    assert args.single_checkpoint and args.steps == [500]
    for steps in ("0,500", "500,1000", "-1"):
        with pytest.raises(SystemExit):
            er.parse_args(common + ["--steps", steps])


def test_single_checkpoint_report_does_not_invent_baseline_deltas(evaluation, monkeypatch):
    monkeypatch.undo()
    evaluation.protocol["checkpoints"] = [{"step": 500, "checkpoint": "/trained"}]
    root, _ = evaluation.paths_for(500, "qa")
    (root / "logs/qa_score.log").write_text("all 72.0\n")
    evaluation.state["stages"]["000500/qa_score"] = {"status": "completed"}
    evaluation.publish()
    report = er.read(evaluation.root / "results.json")
    assert [row["step"] for row in report["checkpoints"]] == [500]
    assert report["checkpoints"][0]["deltas_from_step0"] == {}
    assert report["baseline_comparison"] == "unavailable_without_fresh_step0_evaluation"
    text = (evaluation.root / "results.md").read_text(encoding="utf-8")
    assert "No fresh step 0 baseline" in text
    assert "Parentheses show change" not in text


def test_explicit_snapshot_path_accepts_attempt_suffix_without_guessing_steps(tmp_path):
    checkpoint = tmp_path / "checkpoint-000047-attempt-00001000"
    common = ["--checkpoint", str(checkpoint), "--output-dir", str(tmp_path / "eval"),
              "--data-root", str(tmp_path / "data"), "--single-checkpoint"]
    args = er.parse_args(common)
    assert args.checkpoint == checkpoint.resolve() and args.steps is None and args.training_dir is None
    for extra in (["--steps", "1000"], ["--training-dir", str(tmp_path)]):
        with pytest.raises(SystemExit):
            er.parse_args(common + extra)
    with pytest.raises(SystemExit):
        er.parse_args(common[:-1])


def test_explicit_snapshot_protocol_uses_sealed_update_count(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "mmhal").mkdir(parents=True)
    (data / "mmhal/response_template.json").write_text("[]")
    checkpoint = tmp_path / "checkpoint-000047-attempt-00001000"
    args = er.parse_args(["--checkpoint", str(checkpoint), "--single-checkpoint",
                         "--output-dir", str(tmp_path / "eval"), "--data-root", str(data)])
    seen = []
    def info(path, base):
        seen.append(path)
        return {"step": 47, "checkpoint": str(path), "model_base": "/model", "adapter_sha256": {}}
    monkeypatch.setattr(er, "checkpoint_info", info)
    protocol = er.make_protocol(args, {})
    assert seen == [checkpoint.resolve()]
    assert protocol["checkpoints"][0]["step"] == 47
    assert protocol["evaluation_mode"] == "single_checkpoint_without_fresh_baseline"
    assert "object_mode" not in protocol

    coco = data / "coco/annotations"
    coco.mkdir(parents=True)
    for name in ("captions_train2014.json", "captions_val2014.json", "instances_train2014.json", "instances_val2014.json"):
        (coco / name).write_text("{}", encoding="utf-8")
    args.object_mode = "local"
    local = er.make_protocol(args, {})
    assert local["object_mode"] == "local"
    extra = set(local["sources_sha256"]) - set(protocol["sources_sha256"])
    assert {Path(path).name for path in extra} == {p.name for p in coco.iterdir()} | {"synonyms_refine.txt"}


def test_local_mode_uses_eleven_stages_and_preserves_checkpoint_counts(tmp_path, monkeypatch):
    args = er.parse_args(["--checkpoint", str(tmp_path / "ckpt"), "--single-checkpoint",
                         "--output-dir", str(tmp_path / "eval"), "--data-root", str(tmp_path),
                         "--object-mode", "local", "--no-register"])
    assert args.object_mode == "local" and args.no_register
    info = dict(step=4200, checkpoint=str(args.checkpoint), attempted=5000, optimizer_steps=3100)
    protocol = dict(schema="test", judge={"model": "deepseek-flash"}, scope={},
                    checkpoints=[info], object_mode="local")
    run = er.Evaluation(args, protocol, {})
    logs = {
        "qa_score": "all 78.5\n",
        "pope_score": "Accuracy: 0.87\nPrecision: 0.95\nRecall: 0.80\nF1 score: 0.85\nYes ratio: 0.4\n",
        "amber_score": "CHAIR: 4.5\nCover: 52.1\nHal: 23.0\nCog: 2.5\n",
        "object_score_local": "CHAIRs: 22.0\nCHAIRi: 7.1\nCHAIRs_refine: 15.3\n",
    }
    commands = {}

    def stage(step, name, command, inputs, outputs, validate):
        commands[name] = command
        root, _ = run.paths_for(step, name)
        (root / f"logs/{name}.log").write_text(logs.get(name, ""), encoding="utf-8")
        if name == "mmhal_score":
            er.dump(root / "reviews/mmhal.jsonl", ["Rating: 4"] * 95 + ["Rating: 2"])
        run.state["stages"][f"{step:06d}/{name}"] = {"status": "completed"}
        return True

    monkeypatch.setattr(run, "stage", stage)
    monkeypatch.setattr(run, "generate", lambda bench, checkpoint: stage(
        checkpoint["step"], bench + "_generate", [], [], [], None))
    monkeypatch.setattr(er, "answer_lengths", lambda *args: {"mean_words": 60})
    monkeypatch.setattr(er, "register_retention_results", lambda *a, **kw: pytest.fail("Unexpected registration"))
    assert run.run() == 0
    assert len(commands) == 11 and "object_score_gpt" not in commands
    assert {name for name, command in commands.items() if "--gpt-model" in command} == {"qa_review", "mmhal_score"}
    assert "--use_gpt" not in commands["object_score_local"]
    report = er.read(run.root / "results.json")
    row, = report["checkpoints"]
    assert report["object_mode"] == "local"
    assert {key: row[key] for key in info} == info
    assert len(row["metrics"]) == 11
    assert row["metrics"]["mmhal_hallucination_rate"] == 1 / 96
    assert row["metrics"]["object_hal_local_chairi"] == 7.1
    assert set(row["response_lengths"]) == set(er.BENCHMARKS)


def test_no_register_disables_legacy_registry(evaluation, monkeypatch):
    evaluation.args.no_register = True
    monkeypatch.setattr(evaluation, "generate", lambda *args: True)
    monkeypatch.setattr(evaluation, "score", lambda *args: None)
    monkeypatch.setattr(er, "register_retention_results", lambda *a, **kw: pytest.fail("Unexpected registration"))
    for i in range(24):
        evaluation.state["stages"][str(i)] = {"status": "completed"}
    assert evaluation.run() == 0
