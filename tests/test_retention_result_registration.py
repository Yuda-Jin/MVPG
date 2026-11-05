"""Completed evaluation publication is idempotent and isolated from real output."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from run import compare_experiments as comparison
from run import evaluate_retention as evaluation
from run import experiment_results
from run import register_retention_results as registration


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def complete_evaluation(tmp_path, steps=(500,), *, formal=False):
    job = tmp_path / ("claim_feedback_faithscore_test7b" if formal else "job")
    root = job / "evaluation"
    scope = dict(qa=90, mmhal=96, pope_adversarial=3000, amber_generative=1004, object=300)
    judge = dict(model="deepseek-flash", endpoint="https://api.deepseek.com", thinking="disabled")
    infos, measured, stages = [], [], {}
    for step in steps:
        checkpoint = job / f"train/checkpoint-{step:06d}"
        checkpoint.mkdir(parents=True)
        adapter_hashes = {}
        for name in ("adapter_config.json", "adapter_model.bin"):
            path = checkpoint / name
            path.write_text(f"adapter {step}", encoding="utf-8")
            adapter_hashes[name] = comparison.file_hash(path)
        infos.append(dict(checkpoint=str(checkpoint), step=step, model_base="/cache/llava-v1.5-7b",
                          adapter_sha256=adapter_hashes, training_manifest=str(checkpoint / "online_state.json")))
        dump(checkpoint / "online_state.json", dict(schema="current_policy_faithscore_claim_optimizer_v2",
            counts=dict(attempted=step + 50, updated=step, skipped=50), plan_sha256="plan",
            signature=dict(model_name="/cache/llava-v1.5-7b"), files=adapter_hashes))
        marker = root / f"details/step-{step:06d}/sealed.log"
        marker.parent.mkdir(parents=True)
        marker.write_text("sealed stage evidence", encoding="utf-8")
        for name in registration.REQUIRED_STAGES:
            stages[f"{step:06d}/{name}"] = dict(status="completed", outputs_sha256={str(marker): comparison.file_hash(marker)})
        metrics = dict(mmhal_avg_score=2.5, mmhal_hallucination_rate=.5, pope_adv_accuracy=.85,
            pope_adv_precision=.9, amber_chair=3.4, amber_cover=48.2, amber_hal=15.4, amber_cog=1.2,
            object_hal_gpt_chairs=0, object_hal_gpt_chairi=10.34,
            object_hal_local_chairs=99.0, object_hal_local_chairi=99.0)
        lengths = {bench: dict(count=scope[{"pope": "pope_adversarial", "amber": "amber_generative"}.get(bench, bench)],
                    mean_words=20., mean_characters=100., empty_answers=0) for bench in registration.BENCHMARKS}
        measured.append(dict(checkpoint=str(checkpoint), step=step, metrics=metrics, response_lengths=lengths))
    protocol = dict(schema="faithscore_retention_evaluation_v1", checkpoints=infos, scope=scope, judge=judge,
                    batch_size=16, data_root="/data/evaluation", generation=dict(temperature=0., precision="bf16"),
                    sources_sha256={"questions.json": "sourcehash"}, implementation_sha256={"scorer.py": "codehash"})
    result = dict(schema=protocol["schema"], status="completed", checkpoints=measured, scope=scope, judge=judge)
    dump(root / "details/protocol.json", protocol)
    dump(root / "details/status.json", dict(status="completed", stages=stages))
    dump(job / "train/manifest.json", dict(status="completed", plan_sha256="plan",
        counts=dict(attempted=steps[-1] + 50, updated=steps[-1], skipped=50),
        final_checkpoint=infos[-1]["checkpoint"], settings=dict(lr=.002)))
    return dump(root / "results.json", result), result, protocol


def test_registration_publishes_ten_metrics_and_preserves_raw_evidence(tmp_path):
    results, _, _ = complete_evaluation(tmp_path)
    before = results.read_bytes()
    project, out = tmp_path / "project", tmp_path / "registry"
    run_ids = registration.register_retention_results(results, output_dir=out, project_root=project, reference_file=None)
    # A no-op evaluator resume republishes status timestamps. The archived
    # artifact evidence must stay stable even when that mutable file changes.
    status_path = results.parent / "details/status.json"
    state = comparison.read_json(status_path)
    state["updated_at_unix"] = 123456789
    dump(status_path, state)
    again = registration.register_retention_results(results, output_dir=out, project_root=project, reference_file=None)
    assert run_ids == again and len(run_ids) == 1
    saved = comparison.read_json(out / "registry.json")["rows"]
    assert len(saved) == 1 and "history" not in saved[0]
    row = saved[0]
    assert set(row["metrics"]) == set(registration.PAPER_METRICS)
    assert row["metrics"]["object_hal_chairs"] == 0  # real zero, not the local score 99
    assert row["protocol"]["response_lengths"]["object"]["empty_answers"] == 0
    assert row["steps"] == 500 and row["protocol"]["training_counts"]["updated"] == 500
    assert row["protocol"]["generation"]["temperature"] == 0
    assert row["source"]["results_sha256"] == hashlib.sha256(before).hexdigest()
    assert row["source"]["evaluation_manifest_sha256"]
    assert results.read_bytes() == before
    assert (project / "EXPERIMENT_RESULTS.md").is_file()
    assert (project / "docs/experiment_results.json").is_file()


@pytest.mark.parametrize("damage", ["running", "stage_pending", "artifact_changed", "missing_metric", "local_only", "missing_length", "wrong_count"])
def test_partial_or_unsealed_results_are_not_registered(tmp_path, damage):
    results, report, _ = complete_evaluation(tmp_path)
    status_path = results.parent / "details/status.json"
    state = comparison.read_json(status_path)
    if damage == "running":
        report["status"] = "running"
    elif damage == "stage_pending":
        state["stages"]["000500/mmhal_score"]["status"] = "pending"
    elif damage == "artifact_changed":
        next(iter(state["stages"].values()))["outputs_sha256"] = {str(results.parent / "absent.log"): "old"}
    elif damage == "missing_metric":
        report["checkpoints"][0]["metrics"]["mmhal_avg_score"] = None
    elif damage == "local_only":
        report["checkpoints"][0]["metrics"].pop("object_hal_gpt_chairs")
    elif damage == "missing_length":
        report["checkpoints"][0]["response_lengths"].pop("mmhal")
    else:
        report["checkpoints"][0]["response_lengths"]["mmhal"]["count"] = 1
    dump(results, report)
    dump(status_path, state)
    out = tmp_path / "registry"
    assert registration.register_retention_results(results, output_dir=out, reference_file=None) == []
    assert not out.exists()


def test_existing_artifact_identity_reuses_legacy_run_id_and_metadata(tmp_path):
    results, _, _ = complete_evaluation(tmp_path)
    row = registration.retention_rows(results)[0]
    row.update(run_id="existing-custom-run-id", method="Original experiment method", model="LLaVA-v1.5-7B")
    row["protocol"]["training_feedback_reported"] = "FaithScore"
    out = tmp_path / "registry"
    comparison.update_registry(out, row, reference_file=None)
    ids = registration.register_retention_results(results, output_dir=out, reference_file=None)
    saved = comparison.read_json(out / "registry.json")["rows"]
    assert ids == ["existing-custom-run-id"] and len(saved) == 1
    assert saved[0]["method"] == "Original experiment method"
    assert saved[0]["protocol"]["training_feedback_reported"] == "FaithScore"


def test_snapshot_counts_do_not_inherit_the_final_run_total(tmp_path):
    results, _, protocol = complete_evaluation(tmp_path, steps=(500, 1000))
    rows = registration.retention_rows(results)
    assert [row["protocol"]["training_counts"]["attempted"] for row in rows] == [550, 1050]
    assert "training_status" not in rows[0]["protocol"]
    assert rows[1]["protocol"]["training_status"] == "completed"
    Path(protocol["checkpoints"][0]["training_manifest"]).unlink()
    # The parent manifest knows 1050/1000, but that is no evidence for step 500.
    early = registration.retention_rows(results)[0]
    assert "training_counts" not in early["protocol"]


def test_formal_job_reuses_literal_helper_identity_without_executing_it(tmp_path):
    results, _, _ = complete_evaluation(tmp_path, formal=True)
    helper = results.parent.parent / "register_experiment.py"
    helper.write_text("RUN = 'faithscore_test7b'\nMETHOD = 'Exact old experiment method'\nraise RuntimeError('must not execute')\n", encoding="utf-8")
    row = registration.retention_rows(results)[0]
    assert row["run_id"] == "faithscore_test7b_final_eval"
    assert row["method"] == "Exact old experiment method"
    assert row["model"] == "LLaVA-v1.5-7B"
    # Simulate the old helper's subsequent strict upsert with fewer fields.
    old_helper_row = copy.deepcopy(row)
    old_helper_row["protocol"] = {key: row["protocol"][key] for key in ("evaluation_status", "generation", "sources_sha256", "batch_size")}
    assert len(comparison.upsert([row], old_helper_row)) == 1


def test_registry_root_hook_runs_only_for_default_or_explicit_project(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment_results, "sync_project_results", lambda registry, root: calls.append((registry, root)))
    root = tmp_path / "project"
    default = root / "output/experiment_comparison"
    monkeypatch.setattr(comparison, "DEFAULT_OUTPUT", default)
    monkeypatch.setattr(comparison, "PROJECT_ROOT", root)
    comparison.update_registry(tmp_path / "custom", reference_file=None)
    assert not calls
    comparison.update_registry(default, reference_file=None)
    assert calls[-1][1] == root
    comparison.update_registry(tmp_path / "custom", reference_file=None, project_root=tmp_path / "explicit")
    assert calls[-1][1] == tmp_path / "explicit" and len(calls) == 2


def test_script_style_import_can_sync_to_an_explicit_temporary_root(tmp_path):
    run = Path(comparison.__file__).resolve().parent
    command = [sys.executable, "-c", "import sys;sys.path.insert(0,sys.argv[1]);import compare_experiments as c;c.update_registry(sys.argv[2],reference_file=None,project_root=sys.argv[3])",
               str(run), str(tmp_path / "registry"), str(tmp_path / "project")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "project/EXPERIMENT_RESULTS.md").is_file()


def test_completed_spelling_renders_as_completed():
    row = dict(run_id="old", source_type="local_run", method="old", model="7b", steps=0,
               judge="deepseek-flash", status="completed", metrics={}, protocol={}, source={})
    assert "已完成" in comparison.render_markdown({"rows": [row]})


@pytest.mark.parametrize("complete", [True, False])
def test_evaluation_registers_only_after_final_completed_publish(tmp_path, monkeypatch, complete):
    args = SimpleNamespace(output_dir=tmp_path / "evaluation", data_root=tmp_path, batch_size=16)
    protocol = dict(checkpoints=[dict(step=500, checkpoint="/adapter")])
    run = evaluation.Evaluation(args, protocol, {})
    published, registered = [], []
    def publish():
        published.append(run.state["status"])
    monkeypatch.setattr(run, "publish", publish)
    monkeypatch.setattr(run, "generate", lambda *args: True)
    monkeypatch.setattr(run, "score", lambda *args: None)
    monkeypatch.setattr(evaluation, "register_retention_results",
        lambda path, **kwargs: registered.append((path, published[-1])) or ["registered"])
    for name in registration.REQUIRED_STAGES[:12 if complete else 11]:
        run.state["stages"][f"000500/{name}"] = dict(status="completed")
    assert run.run() == (0 if complete else 1)
    assert registered == ([(args.output_dir / "results.json", "completed")] if complete else [])
