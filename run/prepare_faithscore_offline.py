"""Freeze original-base rollouts and FaithScore feedback before offline training.

Each batch has separately committed generation and feedback directories. Only a
directory with a valid seal is reusable; interrupted temporary directories remain
available for inspection but are never mistaken for a completed stage.
"""
from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SCHEMA = "mvpg_frozen_faithscore_corpus_v1"
IDENTITY_FIELDS = ("id", "image", "question", "response", "response_ids")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       indent=2) + "\n").encode("utf-8")


def _write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending-" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_json(path, value):
    _write_bytes(path, _json_bytes(value))


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _commit_stage(path, payload, *, rng=None):
    """Publish JSON, optional RNG and their seal in a single directory rename."""
    import torch
    path = Path(path)
    if path.exists():
        raise ValueError("An immutable preparation stage already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".pending-" + uuid.uuid4().hex)
    temporary.mkdir()
    _write_json(temporary / "records.json", payload)
    files = {"records.json": _sha(temporary / "records.json")}
    if rng is not None:
        with (temporary / "rng_after_generation.pt").open("xb") as stream:
            torch.save(rng, stream)
            stream.flush()
            os.fsync(stream.fileno())
        files["rng_after_generation.pt"] = _sha(temporary / "rng_after_generation.pt")
    _write_json(temporary / "seal.json", {"schema": SCHEMA, "files": files})
    os.replace(temporary, path)


def _read_stage(path, *, with_rng=False):
    import torch
    path = Path(path)
    seal = _read_json(path / "seal.json")
    expected = {"records.json", "rng_after_generation.pt"} if with_rng else {"records.json"}
    if seal.get("schema") != SCHEMA or set(seal.get("files", {})) != expected:
        raise ValueError("Invalid frozen preparation stage seal")
    for name, checksum in seal["files"].items():
        if not (path / name).is_file() or _sha(path / name) != checksum:
            raise ValueError("Frozen preparation stage file changed")
    payload = _read_json(path / "records.json")
    rng = (torch.load(path / "rng_after_generation.pt", map_location="cpu", weights_only=True)
           if with_rng else None)
    return payload, rng


def _source_hashes(source_files=None):
    if source_files is None:
        source_files = [Path(__file__), REPO / "run/train_faithscore_online.py",
            *[REPO / "mvpg_run/claim_feedback" / name for name in (
                "backends.py", "data.py", "faithscore_runtime.py", "faithscore_feedback.py",
                "faithscore_verifier.py", "checkpointing.py", "online_training.py")],
            REPO / "mvpg_run/llava_inference.py"]
    result = {}
    for item in source_files:
        path = Path(item).resolve()
        name = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
        result[name.replace("\\", "/")] = _sha(path)
    return result


def _token_alignment(tokenizer, feedback):
    from mvpg_run.claim_feedback.backends import response_tokens
    from mvpg_run.claim_feedback.data import align_claims
    if feedback is None:
        return None
    try:
        ids, offsets = response_tokens(tokenizer, feedback)
    except ValueError as exc:
        return {"ids": None, "units": None, "alignment": None, "error": str(exc)}
    units, alignment = align_claims(feedback, offsets, allow_whole_claim_negative=True)
    return {"ids": ids, "offsets": [list(pair) for pair in offsets], "units": units,
            "alignment": alignment, "error": None}


def _memory_peaks():
    import torch
    return [{"device": index, "max_allocated_bytes": torch.cuda.max_memory_allocated(index),
             "max_reserved_bytes": torch.cuda.max_memory_reserved(index)}
            for index in range(torch.cuda.device_count())]


def prepare_corpus(backend, feedback_fn, args, *, source_files=None):
    """Collect a sealed pool; injectable frozen backend/feedback also allow CPU tests."""
    import torch
    from mvpg_run.claim_feedback.checkpointing import capture_rng_state, restore_rng_state
    from mvpg_run.claim_feedback.data import read_jsonl, validate_record
    from mvpg_run.claim_feedback.online_training import image_order
    from mvpg_run.claim_feedback.training import seed_everything

    input_path, root = Path(args.input).resolve(), Path(args.output_dir).resolve()
    raw = list(read_jsonl(input_path, validate=False))
    if (len(raw) != args.expected_images or not raw
            or len({str(row["id"]) for row in raw}) != len(raw)
            or len({row["image"] for row in raw}) != len(raw)):
        raise ValueError("Expected the configured number of unique source images and IDs")
    records = [validate_record({"id": str(row["id"]), "image": row["image"],
        "question": row["question"], "response": "", "claims": [],
        "metadata": row.get("metadata", {})}) for row in raw]
    if args.rollout_batch_size < 1:
        raise ValueError("rollout_batch_size must be positive")
    generation = {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
        "top_p": args.top_p, "batch_size": args.rollout_batch_size, "seed": args.seed}
    plan = {"schema": SCHEMA, "image_count": len(records), "input": str(input_path),
        "input_sha256": _sha(input_path), "model_name": str(Path(args.model_name).resolve()),
        "verifier_model": str(Path(args.verifier_model).resolve()), "precision": args.precision,
        "generation": generation, "feedback_protocol": copy.deepcopy(feedback_fn.protocol),
        "source_sha256": _source_hashes(source_files),
        "preparation_settings": {name: getattr(args, name, None) for name in (
            "image_root", "decomposition_batch_size", "verifier_batch_size", "positive_weight",
            "negative_weight", "api_max_retries", "api_timeout", "decomposition_max_tokens",
            "canonicalize_uncertainty", "verifier_max_new_tokens")},
        "source_order": "image_order(image_count, seed, epoch=0)",
        "generator_policy": "original_frozen_base_no_lora_no_optimizer"}
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "preparation_plan.json"
    if plan_path.exists():
        if not getattr(args, "resume", None):
            raise ValueError("Existing preparation requires --resume auto")
        if _read_json(plan_path) != plan:
            raise ValueError("Preparation input, source files, models or settings changed")
    else:
        unexpected = [p for p in root.iterdir() if not p.name.startswith(".")
                      and ".pending-" not in p.name]
        if unexpected:
            raise ValueError("New preparation requires an empty output directory")
        _write_json(plan_path, plan)
    old_manifest = _read_json(root / "manifest.json") if (root / "manifest.json").exists() else {}
    if old_manifest.get("status") == "completed":
        if (old_manifest.get("records_file") != "records.jsonl"
                or _sha(root / "records.jsonl") != old_manifest.get("records_sha256")):
            raise ValueError("Completed frozen corpus changed")
        return old_manifest
    model = backend.model
    model.eval()
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Corpus generation requires a fully frozen original model")
    if any("lora_" in name for name, _ in model.named_parameters()):
        raise ValueError("Corpus generation must not create or load LoRA parameters")
    # Both generator and verifier have been loaded before entering this function.
    seed_everything(args.seed)
    elapsed_prior = old_manifest.get("elapsed_seconds", 0.0)
    started = time.perf_counter()
    completed_rows, labels = [], Counter()
    counts = {"generated_count": 0, "verified_count": 0, "feedback_failed_count": 0}
    manifest = dict(plan, status="running", records_file="records.jsonl",
                    records_sha256=None, batch_count=0)

    def publish(stage, **extra):
        manifest.update(status="running", stage=stage, **counts, **extra,
            label_counts={key: labels[key] for key in ("+", "-", "?")},
            elapsed_seconds=elapsed_prior + time.perf_counter() - started,
            gpu_memory_peaks=_memory_peaks(),
            updated_utc=datetime.now(timezone.utc).isoformat())
        _write_json(root / "manifest.json", manifest)

    if callable(getattr(feedback_fn, "set_stage_callback", None)):
        feedback_fn.set_stage_callback(lambda stage: publish(stage))
    order = image_order(len(records), args.seed, 0)
    try:
        for batch_number, offset in enumerate(range(0, len(order), args.rollout_batch_size)):
            indices = order[offset:offset + args.rollout_batch_size]
            sources = [records[index] for index in indices]
            batch_root = root / "batches" / f"batch-{batch_number:06d}"
            generated_path, feedback_path = batch_root / "generated", batch_root / "feedback"
            publish("generation", current_batch=batch_number, batch_count=batch_number)
            if generated_path.exists():
                generated_payload, rng = _read_stage(generated_path, with_rng=True)
                if generated_payload.get("source_indices") != indices:
                    raise ValueError("Frozen generation order changed")
                generated = generated_payload["generated"]
            else:
                if feedback_path.exists():
                    raise ValueError("Frozen feedback has no sealed generation")
                generated = backend.generate_batch(copy.deepcopy(sources), image_root=args.image_root,
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)
                rng = capture_rng_state()
                generated = [validate_record(row) for row in generated]
                if len(generated) != len(sources):
                    raise ValueError("Generator returned the wrong number of records")
                for source, row in zip(sources, generated):
                    if (any(source[key] != row[key] for key in IDENTITY_FIELDS[:3])
                            or "response_ids" not in row or row["claims"]):
                        raise ValueError("Generator changed source identity or failed to preserve exact IDs")
                _commit_stage(generated_path, {"source_indices": indices, "generated": generated}, rng=rng)
            generated = [validate_record(row) for row in generated]
            if len(generated) != len(sources) or any(
                any(source[key] != row[key] for key in IDENTITY_FIELDS[:3]) or "response_ids" not in row
                for source, row in zip(sources, generated)):
                raise ValueError("Frozen generation changed source identity or IDs")
            restore_rng_state(rng)
            counts["generated_count"] += len(generated)
            publish("generation_frozen")
            if feedback_path.exists():
                rows, _ = _read_stage(feedback_path)
            else:
                verified = feedback_fn.feedback_batch(copy.deepcopy(generated))
                if len(verified) != len(generated):
                    raise ValueError("Feedback returned the wrong number of records")
                rows = []
                for index, original, feedback in zip(indices, generated, verified):
                    if feedback is not None:
                        feedback = validate_record(feedback)
                        if any(feedback[key] != original[key] for key in IDENTITY_FIELDS):
                            raise ValueError("Feedback changed the frozen response or source identity")
                    rows.append({"source_index": index, "id": original["id"],
                        "generated": original, "feedback": feedback,
                        "token_alignment": _token_alignment(backend.tokenizer, feedback)})
                _commit_stage(feedback_path, rows)
            if len(rows) != len(indices):
                raise ValueError("Frozen feedback has the wrong number of records")
            for index, original, row in zip(indices, generated, rows):
                if (row.get("source_index") != index or row.get("id") != original["id"]
                        or row.get("generated") != original):
                    raise ValueError("Frozen feedback does not match its generation")
                feedback = row["feedback"]
                if feedback is not None:
                    feedback = validate_record(feedback)
                    if any(feedback[key] != original[key] for key in IDENTITY_FIELDS):
                        raise ValueError("Frozen feedback changed response identity")
                if row["token_alignment"] != _token_alignment(backend.tokenizer, feedback):
                    raise ValueError("Frozen token alignment changed")
                counts["verified_count"] += int(feedback is not None)
                counts["feedback_failed_count"] += int(feedback is None)
                if feedback is not None:
                    labels.update(claim["label"] for claim in feedback["claims"])
            completed_rows.extend(rows)
            # Verification must not perturb the next batch's generation RNG.
            restore_rng_state(rng)
            publish("feedback_frozen", batch_count=batch_number + 1)
            print(json.dumps({key: manifest[key] for key in ("status", "stage", "batch_count",
                "generated_count", "verified_count", "feedback_failed_count", "label_counts",
                "elapsed_seconds", "gpu_memory_peaks")}, ensure_ascii=False), flush=True)
        if _sha(input_path) != plan["input_sha256"] or _source_hashes(source_files) != plan["source_sha256"]:
            raise ValueError("Preparation input or source files changed during collection")
        completed_rows.sort(key=lambda row: row["source_index"])
        if [row["source_index"] for row in completed_rows] != list(range(len(records))):
            raise ValueError("Frozen corpus does not contain every source exactly once")
        data = b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False,
            sort_keys=True) + "\n").encode("utf-8") for row in completed_rows)
        _write_bytes(root / "records.jsonl", data)
        manifest.update(status="completed", stage="completed", records_sha256=_sha(root / "records.jsonl"),
            elapsed_seconds=elapsed_prior + time.perf_counter() - started,
            completed_utc=datetime.now(timezone.utc).isoformat())
        _write_json(root / "manifest.json", manifest)
        return manifest
    except BaseException as exc:
        # Do not persist exception strings from network clients or command-line credentials.
        manifest.update(status="failed", error_type=type(exc).__name__,
                        elapsed_seconds=elapsed_prior + time.perf_counter() - started)
        _write_json(root / "manifest.json", manifest)
        raise


def main(argv=None):
    from run.train_faithscore_online import build_parser
    from mvpg_run.claim_feedback.backends import LlavaBackend
    from mvpg_run.claim_feedback.faithscore_runtime import make_feedback

    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(rollout_batch_size=4, decomposition_batch_size=1,
                        verifier_batch_size=4, canonicalize_uncertainty=True)
    args = parser.parse_args(argv)
    if args.student_family != "llava15" or args.share_verifier_backbone or args.verifier_python:
        parser.error("Offline collection requires separate original LLaVA and FaithScore backbones")
    if args.resume not in (None, "auto"):
        parser.error("Preparation resume accepts only --resume auto")
    if min(args.rollout_batch_size, args.decomposition_batch_size, args.verifier_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    if args.decomposition_batch_size > args.rollout_batch_size:
        parser.error("Decomposition batch size cannot exceed generation batch size")
    import fcntl
    root = Path(args.output_dir).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with root.with_name(root.name + ".preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        feedback = make_feedback(args)
        backend = LlavaBackend(args.model_name, device=args.device, precision=args.precision, train=False)
        backend.model.eval()
        backend.model.requires_grad_(False)
        backend.model.config.use_cache = True
        backend.model.config.cache_shape = (2048,)
        manifest = prepare_corpus(backend, feedback, args)
        print(json.dumps({key: manifest[key] for key in (
            "status", "image_count", "records_file", "records_sha256")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
