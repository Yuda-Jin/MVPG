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
SPAN_SCHEMA = "mvpg_frozen_spancalib_corpus_v1"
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


def _commit_stage(path, payload, *, rng=None, schema=SCHEMA):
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
    _write_json(temporary / "seal.json", {"schema": schema, "files": files})
    os.replace(temporary, path)


def _read_stage(path, *, with_rng=False, schema=SCHEMA):
    import torch
    path = Path(path)
    seal = _read_json(path / "seal.json")
    expected = {"records.json", "rng_after_generation.pt"} if with_rng else {"records.json"}
    if seal.get("schema") != schema or set(seal.get("files", {})) != expected:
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


def make_frozen_backend(args):
    """Keep original weights, native preprocessing and the online rollout policy."""
    if args.student_family == "qwen25_vl":
        from mvpg_run.claim_feedback.qwen_backend import Qwen25VLBackend
        backend = Qwen25VLBackend(args.model_name, device=args.device, precision=args.precision,
            train=False, min_pixels=args.qwen_min_pixels, max_pixels=args.qwen_max_pixels,
            attn_implementation=args.qwen_attention_implementation)
        # The online Qwen actor uses these sampling overrides. A train=False
        # backend otherwise inherits the release's different repetition penalty.
        backend.model.generation_config = copy.deepcopy(backend.model.generation_config)
        backend.model.generation_config.repetition_penalty = 1.0
        backend.model.generation_config.top_k = 50
    else:
        from mvpg_run.claim_feedback.backends import LlavaBackend
        backend = LlavaBackend(args.model_name, device=args.device, precision=args.precision, train=False)
        backend.model.config.cache_shape = (2048,)
    backend.model.eval()
    backend.model.requires_grad_(False)
    backend.model.config.use_cache = True
    return backend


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
    span_root = getattr(args, "spancalib_model_root", None)
    student_family = getattr(args, "student_family", "llava15")
    if student_family not in {"llava15", "qwen25_vl"}:
        raise ValueError("Unsupported frozen generator family")
    schema = SPAN_SCHEMA if span_root else SCHEMA
    if source_files is None:
        source_files = [REPO / name for name in _source_hashes()]
        if student_family == "qwen25_vl":
            source_files.append(REPO / "mvpg_run/claim_feedback/qwen_backend.py")
        if getattr(args, "verifier_python", None):
            source_files.extend(REPO / name for name in (
                "mvpg_run/claim_feedback/faithscore_worker.py", "run/faithscore_verifier_worker.py"))
    if span_root:
        from mvpg_run.claim_feedback.offline_feedback import validate_span_protocol
        validate_span_protocol(feedback_fn.protocol, span_root)
        source_files = list(source_files) + [REPO / "mvpg_run/claim_feedback" / name for name in (
            "spancalib_online.py", "spancalib_verifier.py", "offline_feedback.py")]
    plan = {"schema": schema, "image_count": len(records), "input": str(input_path),
        "input_sha256": _sha(input_path), "model_name": str(Path(args.model_name).resolve()),
        "precision": args.precision, "student_family": student_family,
        "generation": generation, "feedback_protocol": copy.deepcopy(feedback_fn.protocol),
        "source_sha256": _source_hashes(source_files),
        "preparation_settings": {name: getattr(args, name, None) for name in (
            "image_root", "decomposition_batch_size", "verifier_batch_size", "positive_weight",
            "negative_weight", "api_max_retries", "api_timeout", "decomposition_max_tokens",
            "canonicalize_uncertainty", "verifier_max_new_tokens")},
        "source_order": "image_order(image_count, seed, epoch=0)",
        "generator_policy": "original_frozen_base_no_lora_no_optimizer"}
    if student_family == "qwen25_vl":
        plan.update(qwen_processor=copy.deepcopy(backend.processor_config),
            student_runtime=copy.deepcopy(backend.runtime_versions),
            qwen_sampling_overrides={"repetition_penalty": 1.0, "top_k": 50})
    if getattr(args, "verifier_python", None):
        plan.update(verifier_execution="independent_oldenv_faithscore_worker_v1",
                    verifier_python=str(Path(args.verifier_python).absolute()))
    if span_root:
        plan.update(spancalib_model_root=str(Path(span_root).resolve()), feedback_backend="spancalib_dual")
    else:
        plan["verifier_model"] = str(Path(args.verifier_model).resolve())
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
                generated_payload, rng = _read_stage(generated_path, with_rng=True, schema=schema)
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
                _commit_stage(generated_path, {"source_indices": indices, "generated": generated}, rng=rng, schema=schema)
            generated = [validate_record(row) for row in generated]
            if len(generated) != len(sources) or any(
                any(source[key] != row[key] for key in IDENTITY_FIELDS[:3]) or "response_ids" not in row
                for source, row in zip(sources, generated)):
                raise ValueError("Frozen generation changed source identity or IDs")
            restore_rng_state(rng)
            counts["generated_count"] += len(generated)
            publish("generation_frozen")
            if feedback_path.exists():
                rows, _ = _read_stage(feedback_path, schema=schema)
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
                _commit_stage(feedback_path, rows, schema=schema)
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
    from run.train_faithscore_online import build_parser, _validate_feedback_args

    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(rollout_batch_size=4, decomposition_batch_size=1,
                        verifier_batch_size=None, canonicalize_uncertainty=None,
                        feedback_routing="split_nll_kl")
    args = parser.parse_args(argv)
    span = bool(args.spancalib_model_root)
    if args.verifier_batch_size is None:
        args.verifier_batch_size = 1 if span else 4
    if args.canonicalize_uncertainty is None:
        args.canonicalize_uncertainty = not span
    try:
        _validate_feedback_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.share_verifier_backbone:
        parser.error("Offline collection requires separate original-generator and frozen feedback backbones")
    if args.student_family == "qwen25_vl" and not span and not args.verifier_python:
        parser.error("Qwen collection requires --verifier-python for the original LLaVA FaithScore runtime")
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
        worker = None
        try:
            if span:
                from mvpg_run.claim_feedback.spancalib_online import OnlineSpanCalib
                worker = OnlineSpanCalib(args.spancalib_python, args.spancalib_model_root,
                    image_root=args.image_root, device=args.verifier_device,
                    positive_weight=args.positive_weight, negative_weight=args.negative_weight)
                feedback = worker.__enter__()
            else:
                from mvpg_run.claim_feedback.faithscore_runtime import make_feedback
                if args.verifier_python:
                    from mvpg_run.claim_feedback.faithscore_worker import FaithScoreVerifierProcess
                    worker = FaithScoreVerifierProcess(args.verifier_model,
                        python_executable=args.verifier_python, device=args.verifier_device,
                        precision=args.precision, max_new_tokens=args.verifier_max_new_tokens,
                        log_path=root.parent / (root.name + ".verifier_worker.log"))
                    feedback = make_feedback(args, verifier=worker)
                else:
                    feedback = make_feedback(args)
            backend = make_frozen_backend(args)
            manifest = prepare_corpus(backend, feedback, args)
        finally:
            if worker is not None:
                worker.close()
        print(json.dumps({key: manifest[key] for key in (
            "status", "image_count", "records_file", "records_sha256")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
