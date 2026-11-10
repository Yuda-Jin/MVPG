"""The friendly entry must retain raw evidence and reject mixed experiments."""
import hashlib
import json
from pathlib import Path

import pytest

from run import evaluate_checkpoint as ec


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in values), encoding="utf-8")


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    repo, data = tmp_path / "repo", tmp_path / "data"
    monkeypatch.setattr(ec, "REPO", repo)
    model, checkpoint = tmp_path / "llava7b", tmp_path / "train/checkpoint-005000"
    model.mkdir()
    checkpoint.mkdir(parents=True)
    dump(checkpoint / "adapter_config.json", {"r": 16})
    (checkpoint / "adapter_model.bin").write_bytes(b"adapter")
    dump(checkpoint / "trainer_state.json", {"counts": {"updated": 100},
         "settings": {"max_updates": 5000}, "signature": {"model_name": str(model)}})
    for name in ["coco/train2017", "coco/val2014", "AMBER/image", "coco/annotations"]:
        (data / name).mkdir(parents=True)
    source, suffix = tmp_path / "original", "verified_fixture"
    paths = ec.sources(data)
    mm = [{"question": str(i), "image_src": str(i), "gt_answer": "dog"} for i in range(96)]
    dump(paths["mmhal"], mm)
    dump(source / f"mmhal_bench/answer/answer-file-{suffix}.jsonl", [dict(x, model_answer="dog") for x in mm])
    qa = [{"question_id": i} for i in range(90)]
    jsonl(paths["qa"], qa)
    jsonl(source / f"llava_bench/answer/answer-file-{suffix}.jsonl", [dict(x, text="yes") for x in qa])
    jsonl(source / f"llava_bench/review/review-file-{suffix}.jsonl", [dict(x, tuple=[8, 7]) for x in qa])
    for path in [repo / "eval_llava_rlhf_coco/table/caps_boxes_coco2014_val_80.jsonl",
                 repo / "eval_llava_rlhf_coco/llava/qa90_gpt4_answer.jsonl", repo / "eval_llava_rlhf_coco/table/rule.json"]:
        dump(path, {})
    for c in ["random", "popular", "adversarial"]:
        rows = [{"question_id": i} for i in range(3000)]
        jsonl(paths["pope_" + c], rows)
        jsonl(source / f"pop_bench/answer/answer-file-{suffix}_{c}.jsonl", [dict(x, text="yes") for x in rows])
    amber = [{"id": i} for i in range(15220)]
    dump(paths["amber"], amber)
    jsonl(source / f"AMBER_bench/answer/answer-file-{suffix}-all.jsonl", [dict(x, response="yes") for x in amber])
    objects = [{"image_id": i, "question": "Describe"} for i in range(300)]
    jsonl(paths["object"], objects)
    jsonl(source / f"objhal_bench/answer/answer-file-{suffix}.jsonl",
          [{"image_id": x["image_id"], "prompt": x["question"], "text": "dog"} for x in objects])
    for mode in ["local", "gpt"]:
        dump(source / f"objhal_bench/review-{mode}/review-file-{suffix}.jsonl",
             {"sentences": [{"image_id": x["image_id"], "caption": "dog"} for x in objects], "overall_metrics": {"sentence_num": 300}})
    review = source / f"mmhal_bench/review/review-file-{suffix}.jsonl"
    dump(review, ["Rating: 3"] + ["Rating: 4"] * 95)
    dump(Path(str(review) + ".meta.json"), {"judge_model": "deepseek-flash",
         "schema": "mmhal_ordered_reviews_v1", "judge_request_options": {"extra_body": {"thinking": {"type": "disabled"}}},
         "response_sha256": ec.sha(source / f"mmhal_bench/answer/answer-file-{suffix}.jsonl")})
    info = ec.checkpoint_info(checkpoint)
    settings = {"GPT_MODEL": "deepseek-flash", "OPENAI_ENDPOINT": "https://api.deepseek.com", "JUDGE_THINKING": "disabled"}
    identity = ec.make_identity(info, settings, data, 16)
    dump(source / f"llava_bench/review/review-file-{suffix}.jsonl.meta.json",
         {"inputs_sha256": ec.qa_fingerprint(source / f"llava_bench/answer/answer-file-{suffix}.jsonl"),
          "judge_model": "deepseek-flash", "max_tokens": 1024, "schema": "llava_bench_reviews_v1",
          "judge_request_options": ec.judge_options(identity)})
    logs = source / "logs" / suffix
    logs.mkdir(parents=True)
    dump(logs / "manifest.json", {"model": str(model), "adapter": str(checkpoint), "adapter_sha256": info["adapter_sha256"],
         "judge_model": "deepseek-flash", "judge_endpoint": "https://api.deepseek.com", "judge_thinking": "disabled",
         "batch_size": "16", "sources_sha256": identity["sources_sha256"]})
    texts = {"mmhal_score": "Average score: 3.99\nHallucination rate: 0.00\n",
             "llava_score": "all 80.0\n", "llava_review": "review complete\n",
             "amber_score": "CHAIR: 8.4\nCover: 52.6\nHal: 38.5\nCog: 4.5\n" +
             "".join(h + "\nAccuracy: 80\nPrecision: 81\nRecall: 79\nF1: 80\n" for h in
                     ["Discriminative Task:", "Existence:", "Attribute:", "Relation:"])}
    for c in ["random", "popular", "adversarial"]:
        texts[f"pope_{c}_score"] = "Accuracy: 0.85\nPrecision: 0.90\nRecall: 0.79\nF1 score: 0.84\nYes ratio: 0.44\n"
    for mode in ["local", "gpt"]:
        texts[f"object_score_{mode}"] = "CHAIRs: 53.33\nCHAIRi: 27.39\nCHAIRs_refine: 55.36\n"
    for name in ec.STAGES:
        (logs / (name + ".log")).write_text(texts.get(name, "generated\n"))
    (logs / "stages.tsv").write_text("stage\tstatus\texit_code\tmessage\tlog\n" +
         "".join(f"{name}\tcompleted\t0\tok\t{logs / (name + '.log')}\n" for name in ec.STAGES))
    dump(source / f"summary_{suffix}.json", {"model_suffix": suffix})
    (source / ".ipynb_checkpoints").mkdir()
    (source / ".ipynb_checkpoints/junk").write_text("cache")
    (source / ".env").write_text("OPENAI_API_KEY=secret-do-not-copy")
    return {"source": source, "output": tmp_path / "clean", "checkpoint": checkpoint, "logs": logs,
            "data": data, "settings": settings, "identity": identity, "suffix": suffix}


def import_args(e):
    return ["--checkpoint", str(e["checkpoint"]), "--import-existing", str(e["source"]),
            "--output-dir", str(e["output"])]


def inventory(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_import_keeps_old_evidence_and_publishes_only_paper_metrics(experiment):
    e = experiment
    before = inventory(e["source"])
    assert ec.main(import_args(e)) == 0
    assert inventory(e["source"]) == before
    assert {p.name for p in e["output"].iterdir()} == {"results.md", "results.json", "details"}
    result = ec.read(e["output"] / "results.json")
    assert result["status"] == "complete" and result["step"] == 100
    assert result["completed_stages"] == 16 and sum(result["counts"].values()) == 24706
    assert set(result["metrics"]) == {k for k, _, _ in ec.PAPER_COLUMNS}
    assert result["metrics"]["mmhal_avg_score"] == 383 / 96
    assert result["object_scoring"] == "gpt"
    assert not (e["output"] / "details/.env").exists()
    assert not (e["output"] / "details/.ipynb_checkpoints").exists()
    assert ec.main(import_args(e)) == 0  # Idempotent, no engine calls.


def test_incomplete_stage_cannot_publish_complete(experiment):
    e = experiment
    status = e["logs"] / "stages.tsv"
    status.write_text(status.read_text().replace("object_score_local\tcompleted", "object_score_local\tfailed"))
    assert ec.main(import_args(e)) == 1
    result = ec.read(e["output"] / "results.json")
    assert result["status"] == "incomplete"
    assert "object_hal_chairs" not in result["metrics"]


def test_wrong_answer_order_cannot_publish_score(experiment):
    e = experiment
    path = e["source"] / f"pop_bench/answer/answer-file-{e['suffix']}_adversarial.jsonl"
    rows = path.read_text().splitlines()
    path.write_text("\n".join(reversed(rows)) + "\n")
    assert ec.main(import_args(e)) == 1
    assert "pope_adv_accuracy" not in ec.read(e["output"] / "results.json")["metrics"]


def test_refresh_rejects_tampered_evaluation_manifest(experiment):
    e = experiment
    assert ec.main(import_args(e)) == 0
    manifest = e["output"] / f"details/logs/{e['suffix']}/manifest.json"
    value = ec.read(manifest); value["judge_model"] = "other-judge"; dump(manifest, value)
    args = ["--checkpoint", str(e["checkpoint"]), "--output-dir", str(e["output"]), "--refresh-only"]
    assert ec.main(args) == 1
    result = ec.read(e["output"] / "results.json")
    assert result["status"] == "incomplete" and result["metrics"] == {}


def test_imported_partial_run_can_resume_without_repeating_name_or_data(experiment, monkeypatch):
    e = experiment
    status = e["logs"] / "stages.tsv"
    status.write_text(status.read_text().replace("object_score_local\tcompleted", "object_score_local\tfailed"))
    assert ec.main(import_args(e)) == 1
    monkeypatch.setattr(ec, "env_settings", lambda _: dict(e["settings"], key_present=True))
    calls = []
    monkeypatch.setattr(ec, "run_engine", lambda *args: calls.append(args) or 9)
    assert ec.main(["--checkpoint", str(e["checkpoint"]), "--output-dir", str(e["output"])]) == 9
    assert calls[0][0]["name"] == e["suffix"]
    assert calls[0][0]["identity"]["data_root"] == str(e["data"])


@pytest.mark.parametrize("target", ["inside", "foreign"])
def test_import_refuses_recursive_or_foreign_output(experiment, target):
    e = experiment
    e["output"] = e["source"] / "nested" if target == "inside" else e["output"]
    if target == "foreign":
        e["output"].mkdir(); (e["output"] / "user.txt").write_text("keep")
    assert ec.main(import_args(e)) == 2
    if target == "foreign":
        assert (e["output"] / "user.txt").read_text() == "keep"


def test_engine_exit_preserved_and_protocol_drift_rejected(experiment, monkeypatch):
    e = experiment
    settings = dict(e["settings"], key_present=True, OPENAI_API_KEY="secret-never-persist")
    monkeypatch.setattr(ec, "env_settings", lambda _: settings)
    calls = []
    monkeypatch.setattr(ec, "run_engine", lambda *args: calls.append(args) or 7)
    args = ["--checkpoint", str(e["checkpoint"]), "--data-root", str(e["data"]), "--output-dir", str(e["output"])]
    assert ec.main(args) == 7
    assert len(calls) == 1
    assert b"secret-never-persist" not in b"".join(p.read_bytes() for p in e["output"].rglob("*") if p.is_file())
    assert ec.main(args + ["--batch-size", "32"]) == 2
    settings["GPT_MODEL"] = "different-judge"
    assert ec.main(args) == 2
    assert len(calls) == 1


def test_legacy_intermediate_does_not_inherit_parent_final_count(tmp_path):
    checkpoint = tmp_path / "train/checkpoint-000025"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.bin").write_bytes(b"weights")
    dump(checkpoint / "adapter_config.json", {})
    dump(checkpoint.parent / "manifest.json", {"counts": {"updated": 100}, "backend": {"model_name": "/model"}})
    with pytest.raises(ValueError, match="Legacy intermediate"):
        ec.checkpoint_info(checkpoint)


def online_snapshot(tmp_path, step=2, name=None):
    checkpoint = tmp_path / "online_train" / (name or f"checkpoint-{step:06d}")
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.bin").write_bytes(b"online-adapter")
    dump(checkpoint / "adapter_config.json", {"r": 16, "lora_alpha": 32})
    jsonl(checkpoint / "history.jsonl", [
        {"attempt": i + 1, "global_step": i + 1, "skipped": False} for i in range(step)])
    (checkpoint / "rng_state.pt").write_bytes(b"rng-snapshot")
    state = {"schema": "current_policy_faithscore_claim_sgd_v1",
             "counts": {"attempted": step, "updated": step, "skipped": 0},
             "signature": {"model_name": str(tmp_path / "llava7b")},
             "files": {p.name: ec.sha(p) for p in checkpoint.iterdir() if p.is_file()}}
    dump(checkpoint / "online_state.json", state)
    # A live parent may be much newer than the checkpoint being evaluated.
    dump(checkpoint.parent / "manifest.json", {"counts": {"updated": 1231}})
    return checkpoint, state


@pytest.mark.parametrize("step", [0, 500, 1000])
def test_online_snapshot_uses_its_sealed_count_and_base_identity(tmp_path, step):
    checkpoint, state = online_snapshot(tmp_path, step)
    info = ec.checkpoint_info(checkpoint)
    assert info["step"] == step
    assert info["training_manifest"] == str(checkpoint / "online_state.json")
    assert info["model_base"] == str((tmp_path / "llava7b").resolve())
    assert ec.checkpoint_info(checkpoint, str(tmp_path / "llava7b")) == info
    assert ec.name_for(info).startswith(f"llava7b_step{step}_")


@pytest.mark.parametrize("filename", ["adapter_model.bin", "adapter_config.json", "history.jsonl", "rng_state.pt"])
def test_online_snapshot_rejects_changed_sealed_file(tmp_path, filename):
    checkpoint, state = online_snapshot(tmp_path)
    with (checkpoint / filename).open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="sealed file hash differs"):
        ec.checkpoint_info(checkpoint)


@pytest.mark.parametrize("filename", ["adapter_model.bin", "adapter_config.json", "history.jsonl", "rng_state.pt"])
def test_online_snapshot_requires_all_critical_seals(tmp_path, filename):
    checkpoint, state = online_snapshot(tmp_path)
    del state["files"][filename]
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="lacks sealed"):
        ec.checkpoint_info(checkpoint)


@pytest.mark.parametrize("name", ["../outside.bin", "/outside.bin", r"C:\outside.bin", r"C:outside.bin", r"..\outside.bin"])
def test_online_snapshot_rejects_unsafe_sealed_paths(tmp_path, name):
    checkpoint, state = online_snapshot(tmp_path)
    state["files"][name] = "a" * 64
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="unsafe sealed file path"):
        ec.checkpoint_info(checkpoint)


@pytest.mark.parametrize("counts", [
    {"attempted": 2, "updated": True, "skipped": 1},
    {"attempted": 2, "updated": 1, "skipped": 0},
    {"attempted": 3, "updated": 3, "skipped": 0},
    {"attempted": 2, "updated": 1, "skipped": 1},
])
def test_online_snapshot_rejects_counts_not_matching_committed_history(tmp_path, counts):
    checkpoint, state = online_snapshot(tmp_path)
    state["counts"] = counts
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="counts|total"):
        ec.checkpoint_info(checkpoint)


def test_online_snapshot_rejects_resealed_history_with_wrong_global_steps(tmp_path):
    checkpoint, state = online_snapshot(tmp_path)
    jsonl(checkpoint / "history.jsonl", [
        {"attempt": 1, "global_step": 1, "skipped": False},
        {"attempt": 2, "global_step": 3, "skipped": False}])
    state["files"]["history.jsonl"] = ec.sha(checkpoint / "history.jsonl")
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="successful-update count"):
        ec.checkpoint_info(checkpoint)


def test_online_snapshot_rejects_wrong_explicit_base_and_mixed_state(tmp_path):
    checkpoint, state = online_snapshot(tmp_path)
    with pytest.raises(ValueError, match="Explicit base model differs"):
        ec.checkpoint_info(checkpoint, str(tmp_path / "other7b"))
    dump(checkpoint / "trainer_state.json", {"counts": {"updated": 1000}})
    with pytest.raises(ValueError, match="mixes online and fixed-pool"):
        ec.checkpoint_info(checkpoint)


def test_online_snapshot_rejects_unpublished_pending_directory(tmp_path):
    checkpoint, state = online_snapshot(tmp_path, name=".checkpoint-000002.pending-abc")
    with pytest.raises(ValueError, match="unpublished pending"):
        ec.checkpoint_info(checkpoint)


def optimizer_online_snapshot(tmp_path):
    checkpoint, state = online_snapshot(tmp_path)
    state["schema"] = "current_policy_faithscore_claim_optimizer_v2"
    (checkpoint / "optimizer_state.pt").write_bytes(b"sealed-adamw-state")
    state["files"]["optimizer_state.pt"] = ec.sha(checkpoint / "optimizer_state.pt")
    dump(checkpoint / "online_state.json", state)
    return checkpoint, state


def test_stateful_online_checkpoint_is_evaluable(tmp_path):
    checkpoint, _ = optimizer_online_snapshot(tmp_path)
    assert ec.checkpoint_info(checkpoint)["step"] == 2


def batched_online_snapshot(tmp_path, schedule="split_routed"):
    checkpoint, state = optimizer_online_snapshot(tmp_path)
    state["signature"]["rollout_batch_size"] = 4
    split_routed = schedule == "split_routed"
    per_sample_routed = schedule == "per_sample_routed"
    if split_routed or per_sample_routed:
        state["signature"]["batch_update_schedule"] = schedule
    optimizer_steps = {"shared": 1, "split_routed": 2, "per_sample_routed": 3}[schedule]
    state["counts"] = {"attempted": 4, "updated": 3, "skipped": 1, "optimizer_steps": optimizer_steps}
    rows = []
    for index, (branch, updated) in enumerate(zip(("retention", "correction", "skip", "retention"), (1, 2, 2, 3))):
        row = dict(attempt=index + 1, global_step=updated, skipped=branch == "skip",
                   rollout_batch_first_attempt=1, rollout_batch_size=4, actor_update=0,
                   optimizer_step=optimizer_steps, optimizer_step_advanced=index == 3,
                   update_branch=branch)
        if split_routed or per_sample_routed:
            row["optimizer_step_advanced_count"] = optimizer_steps if index == 3 else 0
            if branch != "skip":
                row["routed_optimizer_step"] = updated if per_sample_routed else (1 if branch == "correction" else 2)
        rows.append(row)
    jsonl(checkpoint / "history.jsonl", rows)
    state["files"]["history.jsonl"] = ec.sha(checkpoint / "history.jsonl")
    plan = dict(schema=state["schema"], signature=state["signature"], image_count=4)
    dump(checkpoint.parent / "plan.json", plan)
    state["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False,
                                                  allow_nan=False).encode("utf-8")).hexdigest()
    dump(checkpoint / "online_state.json", state)
    return checkpoint, state, rows


@pytest.mark.parametrize("schedule,optimizer_steps", [("split_routed", 2), ("shared", 1), ("per_sample_routed", 3)])
def test_batched_online_checkpoint_preserves_separate_counts(tmp_path, schedule, optimizer_steps):
    checkpoint, _, _ = batched_online_snapshot(tmp_path, schedule)
    info = ec.checkpoint_info(checkpoint)
    assert (info["step"], info["attempted"], info["optimizer_steps"]) == (3, 4, optimizer_steps)


def test_batched_online_checkpoint_rejects_resealed_history_with_wrong_substep(tmp_path):
    checkpoint, state, rows = batched_online_snapshot(tmp_path)
    rows[1]["routed_optimizer_step"] = 2
    jsonl(checkpoint / "history.jsonl", rows)
    state["files"]["history.jsonl"] = ec.sha(checkpoint / "history.jsonl")
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="substep history changed"):
        ec.checkpoint_info(checkpoint)


def test_batched_online_checkpoint_rejects_wrong_optimizer_count(tmp_path):
    checkpoint, state, _ = batched_online_snapshot(tmp_path)
    state["counts"]["optimizer_steps"] = 3
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="optimizer-step count"):
        ec.checkpoint_info(checkpoint)


def test_per_sample_checkpoint_rejects_resealed_merged_retention_step(tmp_path):
    checkpoint, state, rows = batched_online_snapshot(tmp_path, "per_sample_routed")
    rows[-1]["routed_optimizer_step"] = rows[0]["routed_optimizer_step"]
    jsonl(checkpoint / "history.jsonl", rows)
    state["files"]["history.jsonl"] = ec.sha(checkpoint / "history.jsonl")
    dump(checkpoint / "online_state.json", state)
    with pytest.raises(ValueError, match="substep history changed"):
        ec.checkpoint_info(checkpoint)


def test_batched_online_checkpoint_rejects_changed_parent_plan(tmp_path):
    checkpoint, _, _ = batched_online_snapshot(tmp_path)
    plan_path = checkpoint.parent / "plan.json"
    plan = ec.read(plan_path)
    plan["image_count"] += 1
    dump(plan_path, plan)
    with pytest.raises(ValueError, match="sealed training plan"):
        ec.checkpoint_info(checkpoint)


@pytest.mark.parametrize("damage", ["unsealed", "changed", "missing"])
def test_stateful_online_checkpoint_requires_sealed_optimizer_state(tmp_path, damage):
    checkpoint, state = optimizer_online_snapshot(tmp_path)
    if damage == "unsealed":
        del state["files"]["optimizer_state.pt"]
        dump(checkpoint / "online_state.json", state)
    elif damage == "changed":
        (checkpoint / "optimizer_state.pt").write_bytes(b"another-state")
    else:
        (checkpoint / "optimizer_state.pt").unlink()
    with pytest.raises(ValueError, match="lacks sealed|hash differs|missing"):
        ec.checkpoint_info(checkpoint)


def test_per_run_lock_rejects_concurrent_writer(tmp_path):
    with ec.run_lock(tmp_path):
        with pytest.raises(ValueError, match="Another evaluation"):
            with ec.run_lock(tmp_path):
                pass
