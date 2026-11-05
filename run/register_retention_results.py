"""Register complete retention evaluations without rerunning or editing them.

The comparison registry is the normal publication route. Its default-directory
hook also refreshes the project results table. Partial reports remain solely in
their evaluation directory and never become benchmark records here.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import math
from pathlib import Path
import posixpath
import re

if __package__:
    from .compare_experiments import (DEFAULT_OUTPUT, DEFAULT_REFERENCE,
        _safe_endpoint, file_hash, read_json, read_json_snapshot, update_registry, validate_row)
else:  # python run/register_retention_results.py
    from compare_experiments import (DEFAULT_OUTPUT, DEFAULT_REFERENCE,
        _safe_endpoint, file_hash, read_json, read_json_snapshot, update_registry, validate_row)


PAPER_METRICS = (
    "mmhal_avg_score", "mmhal_hallucination_rate", "pope_adv_accuracy",
    "pope_adv_precision", "amber_chair", "amber_cover", "amber_hal", "amber_cog",
    "object_hal_chairs", "object_hal_chairi",
)
BENCHMARKS = ("qa", "mmhal", "pope", "amber", "object")
REQUIRED_STAGES = tuple(name + "_generate" for name in BENCHMARKS) + (
    "qa_review", "qa_score", "mmhal_score", "pope_score", "amber_score",
    "object_score_local", "object_score_gpt",
)


def _identity(path):
    """Compare recorded remote paths lexically, without resolving them locally."""
    value = posixpath.normpath(str(path).replace("\\", "/"))
    return value.casefold() if re.match(r"^[A-Za-z]:/", value) else value


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _counts(manifest, step):
    counts = manifest.get("counts")
    if (not isinstance(counts, dict)
            or any(type(counts.get(key)) is not int or counts[key] < 0
                   for key in ("attempted", "updated", "skipped"))
            or counts["updated"] != step
            or counts["attempted"] != counts["updated"] + counts["skipped"]):
        return None
    return {key: counts[key] for key in ("attempted", "updated", "skipped")}


def _training_metadata(info):
    """Use the evaluated snapshot's counts, never its later run's totals."""
    checkpoint, step = Path(info["checkpoint"]), info["step"]
    candidates = [checkpoint / "online_state.json", checkpoint / "trainer_state.json"]
    if info.get("training_manifest"):
        candidates.insert(0, Path(info["training_manifest"]))
    snapshot = None
    protocol, source = {}, {}
    for path in dict.fromkeys(candidates):
        if not path.is_file() or _identity(path.parent) != _identity(checkpoint):
            continue
        if path.name not in ("online_state.json", "trainer_state.json"):
            continue
        manifest, digest = read_json_snapshot(path)
        if not isinstance(manifest, dict) or _counts(manifest, step) is None:
            continue
        sealed = manifest.get("files")
        if path.name == "online_state.json" and (not isinstance(sealed, dict) or any(
                sealed.get(name) != value for name, value in info["adapter_sha256"].items())):
            continue
        model = (manifest.get("signature") or {}).get("model_name")
        if model and _identity(model) != _identity(info["model_base"]):
            continue
        snapshot = manifest
        protocol["training_counts"] = _counts(manifest, step)
        for key in ("budget_unit", "target_attempts", "feedback_routing", "routing_counts",
                    "answer_routing", "feedback_status_counts", "settings"):
            if key in manifest:
                renamed = {"settings": "training_settings", "target_attempts": "training_target_attempts"}.get(key, key)
                protocol[renamed] = copy.deepcopy(manifest[key])
        source.update(training_snapshot=str(path), training_snapshot_sha256=digest)
        break

    parent_path = checkpoint.parent / "manifest.json"
    if parent_path.is_file():
        manifest, digest = read_json_snapshot(parent_path)
        if isinstance(manifest, dict):
            # A parent config can describe earlier snapshots only when their
            # immutable training-plan identity matches. Its final counts cannot.
            same_plan = bool(snapshot and snapshot.get("plan_sha256")
                             and snapshot.get("plan_sha256") == manifest.get("plan_sha256"))
            exact_final = (manifest.get("final_checkpoint") is not None
                           and _identity(manifest["final_checkpoint"]) == _identity(checkpoint)
                           and _counts(manifest, step) is not None)
            if exact_final and "training_counts" not in protocol:
                protocol["training_counts"] = _counts(manifest, step)
            if same_plan or exact_final:
                if isinstance(manifest.get("settings"), dict):
                    protocol["training_settings"] = copy.deepcopy(manifest["settings"])
                for key in ("budget_unit", "feedback_routing", "answer_routing"):
                    if key in manifest:
                        protocol[key] = copy.deepcopy(manifest[key])
                if exact_final:
                    protocol["training_status"] = manifest.get("status")
                    for key in ("routing_counts", "feedback_status_counts", "target_attempts", "target_updates"):
                        if key in manifest:
                            renamed = "training_" + key if key.startswith("target_") else key
                            protocol[renamed] = copy.deepcopy(manifest[key])
                source.update(training_manifest=str(parent_path), training_manifest_sha256=digest)
    return protocol, source


def _metrics(checkpoint):
    measured = checkpoint.get("metrics")
    if not isinstance(measured, dict):
        return None
    result = {key: measured.get(key) for key in PAPER_METRICS}
    # Only judge-assisted object extraction matches the registered paper column.
    # A missing judge score must never be filled from the local extractor.
    result["object_hal_chairs"] = measured.get("object_hal_gpt_chairs")
    result["object_hal_chairi"] = measured.get("object_hal_gpt_chairi")
    return result if all(_finite(value) for value in result.values()) else None


def _response_lengths(checkpoint, scope):
    lengths = checkpoint.get("response_lengths")
    if not isinstance(lengths, dict):
        return None
    for bench in BENCHMARKS:
        row = lengths.get(bench)
        if (not isinstance(row, dict) or type(row.get("count")) is not int or row["count"] <= 0
                or type(row.get("empty_answers")) is not int
                or not 0 <= row["empty_answers"] <= row["count"]
                or any(not _finite(row.get(key)) or row[key] < 0
                       for key in ("mean_words", "mean_characters"))):
            return None
        scope_key = {"pope": "pope_adversarial", "amber": "amber_generative"}.get(bench, bench)
        if row["count"] != scope.get(scope_key):
            return None
    return copy.deepcopy(lengths)


def _completed_stages(stages, step, root):
    """Completion includes the unmodified artifacts sealed by the evaluator."""
    for name in REQUIRED_STAGES:
        record = stages.get(f"{step:06d}/{name}", {})
        if not isinstance(record, dict) or record.get("status") != "completed":
            return False
        outputs = record.get("outputs_sha256")
        if not isinstance(outputs, dict) or not outputs:
            return False
        for filename, digest in outputs.items():
            path = Path(filename).resolve()
            if (root not in path.parents or not path.is_file()
                    or not isinstance(digest, str) or file_hash(path) != digest):
                return False
    return True


def _job_registration(results_path, total):
    """Read an old helper's literal identity without importing or executing it."""
    job = results_path.parent.parent.name
    if (total == 1 and results_path.parent.name == "evaluation"
            and job.startswith("claim_feedback_faithscore_")):
        helper = results_path.parent.parent / "register_experiment.py"
        if helper.is_file():
            literals = {}
            for node in ast.parse(helper.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in ("RUN", "METHOD"):
                            literals[target.id] = node.value.value
            if literals.get("RUN") == job.removeprefix("claim_feedback_") and literals.get("METHOD", "").strip():
                return literals["RUN"] + "_final_eval", literals["METHOD"]
    return None, None


def _new_run_id(results_path, info, total, existing):
    candidate, _ = _job_registration(results_path, total)
    if candidate and not any(row["run_id"] == candidate for row in existing):
        # Match the old helper's *full* identity when we can prove it, so its
        # later call remains idempotent under the strict registry protocol.
        return candidate
    job = results_path.parent.parent.name
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", job + "_" + results_path.parent.name).strip("_")[:100]
    identity = _identity(results_path) + "\n" + _identity(info["checkpoint"])
    return f"retention_{label}_step{info['step']}_{hashlib.sha256(identity.encode()).hexdigest()[:12]}"


def _model_label(model_base):
    name = Path(model_base).name
    match = re.fullmatch(r"llava-v1\.5-(7|13)b", name, re.I)
    return f"LLaVA-v1.5-{match[1]}B" if match else name


def retention_rows(results_path, *, registry=None, protocol_path=None, status_path=None):
    """Build only fully completed checkpoint rows; leave source files untouched."""
    results_path = Path(results_path).expanduser().resolve()
    protocol_path = Path(protocol_path) if protocol_path is not None else results_path.parent / "details/protocol.json"
    status_path = Path(status_path) if status_path is not None else results_path.parent / "details/status.json"
    report, result_digest = read_json_snapshot(results_path)
    if not isinstance(report, dict) or report.get("status") != "completed":
        return []
    protocol, protocol_digest = read_json_snapshot(protocol_path)
    state, _ = read_json_snapshot(status_path)
    if not isinstance(state, dict) or state.get("status") != "completed":
        return []
    if (not isinstance(protocol, dict) or report.get("schema") != protocol.get("schema")
            or protocol.get("schema") != "faithscore_retention_evaluation_v1"
            or report.get("judge") != protocol.get("judge")
            or report.get("scope") != protocol.get("scope")):
        raise ValueError("Retention report and evaluation protocol do not agree")
    judge = protocol.get("judge")
    if (not isinstance(judge, dict) or not isinstance(judge.get("model"), str) or not judge["model"].strip()
            or type(protocol.get("batch_size")) is not int or protocol["batch_size"] < 1
            or not isinstance(protocol.get("generation"), dict)
            or not isinstance(protocol.get("sources_sha256"), dict) or not protocol["sources_sha256"]):
        raise ValueError("Completed retention evaluation lacks judge, decoding or source provenance")
    checkpoints, infos = report.get("checkpoints"), protocol.get("checkpoints")
    if not isinstance(checkpoints, list) or not isinstance(infos, list):
        raise ValueError("Retention checkpoints must be lists")
    identities = [(_identity(item.get("checkpoint")), item.get("step")) for item in infos]
    if len(set(identities)) != len(infos):
        raise ValueError("Duplicate checkpoint identity in retention evaluation")
    if len(checkpoints) != len(infos) or set(identities) != {
            (_identity(item.get("checkpoint")), item.get("step")) for item in checkpoints}:
        raise ValueError("Retention report checkpoints differ from the evaluation protocol")
    existing = (registry or {}).get("rows", [])
    rows = []
    for checkpoint in checkpoints:
        step = checkpoint.get("step")
        if type(step) is not int or step < 0:
            raise ValueError("Checkpoint step must be an actual nonnegative update count")
        info = next(info for info in infos if info.get("step") == step
                    and _identity(info.get("checkpoint")) == _identity(checkpoint.get("checkpoint")))
        if (not isinstance(info.get("checkpoint"), str) or not info["checkpoint"].strip()
                or not isinstance(info.get("model_base"), str) or not info["model_base"].strip()
                or not isinstance(info.get("adapter_sha256"), dict) or not info["adapter_sha256"]):
            raise ValueError("Checkpoint lacks model or adapter identity")
        stages = state.get("stages", {})
        if not isinstance(stages, dict) or not _completed_stages(stages, step, results_path.parent):
            continue
        metrics, lengths = _metrics(checkpoint), _response_lengths(checkpoint, protocol["scope"])
        if metrics is None or lengths is None:
            continue
        matches = [row for row in existing if row.get("source_type") == "local_run"
                   and _identity(row.get("source", {}).get("results_json")) == _identity(results_path)
                   and _identity(row.get("source", {}).get("checkpoint")) == _identity(info["checkpoint"])]
        if len(matches) > 1:
            raise ValueError("Multiple existing run IDs describe the same results and checkpoint")
        prior = matches[0] if matches else {}
        run_id = prior.get("run_id") or _new_run_id(results_path, info, len(infos), existing)
        metadata = copy.deepcopy(prior.get("protocol", {}))
        metadata.update(evaluation_status="completed", directly_comparable_to_paper=False,
            scope=copy.deepcopy(protocol["scope"]), data_root=protocol.get("data_root"),
            generation=copy.deepcopy(protocol["generation"]), batch_size=protocol["batch_size"],
            judge=copy.deepcopy(judge), judge_endpoint=_safe_endpoint(judge.get("endpoint")),
            judge_thinking=judge.get("thinking"), sources_sha256=copy.deepcopy(protocol["sources_sha256"]),
            implementation_sha256=copy.deepcopy(protocol.get("implementation_sha256", {})),
            adapter_sha256=copy.deepcopy(info["adapter_sha256"]), model_path=info["model_base"],
            checkpoint_step_unit="successful_updates", response_lengths=lengths)
        metadata.setdefault("object_hal_scoring", "DeepSeek object extraction" if judge["model"].lower().startswith("deepseek")
                            else f"{judge['model']} object extraction")
        source = copy.deepcopy(prior.get("source", {}))
        source.update(summary=str(results_path), results_json=str(results_path), results_sha256=result_digest,
            checkpoint=info["checkpoint"], adapter_sha256=copy.deepcopy(info["adapter_sha256"]),
            protocol=str(protocol_path), evaluation_manifest=str(protocol_path), evaluation_manifest_sha256=protocol_digest,
            status_json=str(status_path), completed_stage_outputs_sha256={name:
                copy.deepcopy(stages[f"{step:06d}/{name}"]["outputs_sha256"]) for name in REQUIRED_STAGES})
        training_metadata, training_source = _training_metadata(info)
        # Counts inherited from an old per-job record are not evidence for this
        # snapshot. Keep them only after verifying a matching state/manifest.
        for key in ("training_counts", "routing_counts", "feedback_status_counts"):
            metadata.pop(key, None)
        metadata.update(training_metadata)
        source.update(training_source)
        _, helper_method = _job_registration(results_path, len(infos))
        rows.append(validate_row({"run_id": run_id, "source_type": "local_run",
            "method": prior.get("method") or helper_method or ("Original base / zero-effect LoRA" if step == 0
                                               else "FaithScore online / checkpoint evaluation"),
            "model": prior.get("model") or _model_label(info["model_base"]),
            "steps": step, "judge": judge["model"],
            "status": "completed" if prior.get("status") == "completed" else "complete",
            "metrics": metrics, "protocol": metadata, "source": source}))
    return rows


def register_retention_results(results_path, *, output_dir=None, project_root=None,
                               protocol_path=None, status_path=None, reference_file=DEFAULT_REFERENCE):
    """Publish completed rows through the normal registry and root-table hook."""
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT
    path = output_dir / "registry.json"
    registry = read_json(path) if path.is_file() else {"rows": []}
    rows = retention_rows(results_path, registry=registry, protocol_path=protocol_path, status_path=status_path)
    for row in rows:
        update_registry(output_dir, row, reference_file=reference_file, project_root=project_root)
    return [row["run_id"] for row in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args(argv)
    run_ids = register_retention_results(args.results_json, output_dir=args.output_dir, project_root=args.project_root)
    print(f"Registered {len(run_ids)} complete retention checkpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
