"""Current-policy generation, frozen feedback and per-response manual SGD.

The successful-update counter is separate from attempted images. Checkpoints
seal an adapter, RNG state and journal prefix together; recovery rolls back to
that precise prefix and preserves interrupted work in a recovery directory.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid

from .backends import response_tokens
from .checkpointing import backend_signature, capture_rng_state, restore_rng_state
from .data import align_claims, validate_record
from .metrics import TrainingMetrics
from .optimization import masked_objectives, response_step
from .training import TrainingTargetNotReached, provenance, seed_everything, write_json


PROTOCOL = "current_policy_faithscore_claim_sgd_v1"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def image_order(size, seed, epoch):
    """A reproducible full-image permutation independent of generation RNG."""
    order = list(range(size))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return order


def _append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _save_checkpoint(backend, root, name, history_path, state):
    import torch
    target = root / name
    if target.exists():
        # The previous process may have published the directory and died before
        # advancing the pointer, or an explicit recovery may fork an old state.
        # Preserve that snapshot and publish this one under a distinct name.
        name += "-recovered-" + uuid.uuid4().hex[:8]
        target = root / name
    pending = root / ("." + name + ".pending-" + uuid.uuid4().hex)
    # backend.save creates the directory; failed pending snapshots remain audit
    # artifacts and are never selected by latest_checkpoint.json.
    backend.save(pending)
    shutil.copyfile(history_path, pending / "history.jsonl")
    torch.save(capture_rng_state(), pending / "rng_state.pt")
    sealed = dict(state, schema=PROTOCOL, saved_utc=_now())
    sealed["files"] = {str(p.relative_to(pending)): _sha(p)
                       for p in sorted(pending.rglob("*")) if p.is_file()}
    write_json(pending / "online_state.json", sealed)
    pending.replace(target)
    write_json(root / "latest_checkpoint.json", {"path": name,
        "state_sha256": _sha(target / "online_state.json"),
        "updated": state["counts"]["updated"], "attempted": state["counts"]["attempted"]})
    print(f"Saved checkpoint: {target} ({state['counts']['updated']} updates)", flush=True)
    return target


def _load_checkpoint(path, *, plan_hash, signature, records, seed):
    import torch
    path = Path(path).resolve()
    state = json.loads((path / "online_state.json").read_text(encoding="utf-8"))
    if state.get("schema") != PROTOCOL or state.get("plan_sha256") != plan_hash:
        raise ValueError("Online resume requires the same input, feedback protocol and training settings")
    if state.get("signature") != signature:
        raise ValueError("Online checkpoint backend signature changed")
    files = state.get("files", {})
    if "history.jsonl" not in files or "rng_state.pt" not in files:
        raise ValueError("Online checkpoint lacks sealed history/RNG")
    for name, expected in files.items():
        item = (path / name).resolve()
        if path not in item.parents or not item.is_file() or _sha(item) != expected:
            raise ValueError(f"Checkpoint file changed or is unsafe: {name}")
    history = (path / "history.jsonl").read_bytes()
    rows = [json.loads(line) for line in history.splitlines()]
    counts = state.get("counts", {})
    if set(counts) != {"attempted", "updated", "skipped"} or any(
            type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Invalid online checkpoint counters")
    if counts["attempted"] != len(rows) or counts["attempted"] != counts["updated"] + counts["skipped"]:
        raise ValueError("Online checkpoint counts disagree with sealed history")
    updates = 0
    reasons = Counter()
    cached_epoch, order = None, None
    for i, row in enumerate(rows):
        epoch, offset = divmod(i, len(records))
        if epoch != cached_epoch:
            order, cached_epoch = image_order(len(records), seed, epoch), epoch
        index = order[offset]
        if (row.get("attempt") != i + 1 or row.get("record_index") != index
                or row.get("epoch") != epoch or row.get("record_id") != records[index]["id"]
                or not isinstance(row.get("skipped"), bool)):
            raise ValueError("Online checkpoint history order changed")
        updates += not row["skipped"]
        if row.get("global_step") != updates:
            raise ValueError("Online checkpoint successful-update count changed")
        reasons[row["reason"]] += 1
    if updates != counts["updated"] or dict(reasons) != state.get("reasons", {}):
        raise ValueError("Online checkpoint reason/update totals changed")
    return state, history, torch.load(path / "rng_state.pt", map_location="cpu", weights_only=True)


def train_online(backend, records, feedback_fn, output_dir, *, max_updates=5000,
                 max_attempts=100000, checkpoint_every=500, seed=42,
                 lr=1e-3, alpha=1.0, beta=1.0, max_update_norm=1e-3,
                 max_new_tokens=256, temperature=0.7, top_p=0.9,
                 image_root=".", resume=None, config=None, tensorboard=False,
                 audit_loss_change=False, log_every=1):
    """Generate fresh text with the current actor before every attempted update.

    ``feedback_fn`` must return the same sampled text/IDs with source-anchored
    claim labels. FaithScore gives claim labels rather than error-word labels:
    whole-claim negative anchors are an explicit protocol choice here. Any
    positive/negative shared tokens are removed by the existing alignment code.
    """
    import torch
    for key, value in (("max_updates", max_updates), ("max_attempts", max_attempts),
                       ("checkpoint_every", checkpoint_every), ("log_every", log_every),
                       ("max_new_tokens", max_new_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key, value, positive in (("lr", lr, True), ("alpha", alpha, False),
                                 ("beta", beta, False), ("max_update_norm", max_update_norm, True),
                                 ("temperature", temperature, False)):
        if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"Invalid {key}")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0,1]")
    records = [validate_record(r) for r in records]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Input images must have unique IDs and cannot be empty")
    if any(r["response"] or r["claims"] or r.get("response_ids") for r in records):
        raise ValueError("Online input must contain images/prompts, not frozen responses or feedback")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(mode="modulated", lr=lr, alpha=alpha, beta=beta,
        max_update_norm=max_update_norm, seed=seed, image_root=str(Path(image_root).resolve()),
        max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
        allow_whole_claim_negative=True, skip_no_negative=True,
        audit_loss_change=audit_loss_change)
    signature = backend_signature(backend, config)
    plan = {"schema": PROTOCOL, "records_sha256": _digest(records),
            "image_count": len(records), "settings": settings, "signature": signature,
            "feedback": getattr(feedback_fn, "protocol", None), "config": config or {}}
    plan_hash = _digest(plan)
    plan_path = root / "plan.json"
    if plan_path.exists():
        if not resume or json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing online output requires --resume and an unchanged protocol")
    else:
        if any(root.iterdir()):
            raise ValueError("New online run requires an empty output directory")
        write_json(plan_path, plan)

    counts, reasons = Counter(attempted=0, updated=0, skipped=0), Counter()
    history = b""
    resumed, rng_state, checkpoint = None, None, None
    if resume:
        if resume == "auto":
            pointer = root / "latest_checkpoint.json"
            if pointer.exists():
                latest = json.loads(pointer.read_text(encoding="utf-8"))
                checkpoint = (root / latest["path"]).resolve()
                if checkpoint.parent != root or _sha(checkpoint / "online_state.json") != latest["state_sha256"]:
                    raise ValueError("Latest online checkpoint pointer changed")
            elif (root / "steps.jsonl").exists():
                raise ValueError("Online output has history but no recoverable checkpoint")
        else:
            checkpoint = Path(resume).resolve()
        if checkpoint:
            resumed, history, rng_state = _load_checkpoint(checkpoint, plan_hash=plan_hash,
                signature=signature, records=records, seed=seed)
            backend.load_checkpoint(checkpoint)
            counts.update(resumed["counts"])
            reasons.update(resumed["reasons"])
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    for name in ("steps.jsonl", "metrics.jsonl", "manifest.json", "training_metrics_summary.json"):
        source = root / name
        if source.exists():
            archive = root / "recoveries" / session
            archive.mkdir(parents=True, exist_ok=True)
            source.replace(archive / name)
    artifacts = root / "details" / "sessions" / session
    artifacts.mkdir(parents=True, exist_ok=False)
    steps_path = root / "steps.jsonl"
    steps_path.write_bytes(history)
    manifest = {"status": "running", "started_utc": _now(), "updated_utc": _now(),
        "protocol": PROTOCOL, "plan_sha256": plan_hash, "settings": settings,
        "target_updates": max_updates, "max_attempts": max_attempts,
        "checkpoint_every": checkpoint_every, "checkpoint_step_unit": "successful_updates",
        "image_count": len(records), "counts": dict(counts), "reasons": dict(reasons),
        "resume_from": str(checkpoint) if checkpoint else None, "session": session,
        "negative_scope": "whole_atomic_claim_source_anchors_not_verified_error_words",
        "optimizer_state": "none: manual SGD without momentum or scheduler",
        "provenance": provenance()}
    write_json(root / "manifest.json", manifest)

    def state():
        return {"plan_sha256": plan_hash, "signature": signature,
                "counts": dict(counts), "reasons": dict(reasons), "session": session}

    def status(stage, **extra):
        manifest.update(status="running", stage=stage, updated_utc=_now(),
                        counts=dict(counts), reasons=dict(reasons), **extra)
        write_json(root / "manifest.json", manifest)

    if rng_state is not None:
        restore_rng_state(rng_state)
    else:
        seed_everything(seed)
    if checkpoint is None:
        checkpoint = _save_checkpoint(backend, root, "checkpoint-000000", steps_path, state())
    metrics = TrainingMetrics(root, tensorboard=tensorboard)
    for line in history.splitlines():
        item = json.loads(line)
        metrics.record(item, record_index=item["record_index"])
    if callable(getattr(feedback_fn, "set_stage_callback", None)):
        feedback_fn.set_stage_callback(lambda stage: status(stage))
    cuda_devices = sorted({p.device.index for p in backend.model.parameters() if p.is_cuda})
    cached_epoch, order = None, None
    try:
        with steps_path.open("a", encoding="utf-8", newline="\n") as log:
            while counts["updated"] < max_updates and counts["attempted"] < max_attempts:
                epoch, offset = divmod(counts["attempted"], len(records))
                if epoch != cached_epoch:
                    order, cached_epoch = image_order(len(records), seed, epoch), epoch
                index = order[offset]
                source = records[index]
                attempt = counts["attempted"] + 1
                path = artifacts / f"attempt-{attempt:08d}.json"
                status("generation", attempt=attempt, epoch=epoch, record_index=index,
                       record_id=source["id"], actor_update=counts["updated"])
                started = time.perf_counter()
                for device in cuda_devices:
                    torch.cuda.reset_peak_memory_stats(device)
                generated = backend.generate(source, image_root=image_root,
                    max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
                generated = validate_record(generated)
                if any(generated[k] != source[k] for k in ("id", "image", "question")):
                    raise ValueError("Actor generation rewrote the image/prompt identity")
                write_json(path, {"attempt": attempt, "actor_update": counts["updated"],
                                 "generated": generated, "stage": "generated"})
                generation_seconds = time.perf_counter() - started
                status("faithscore_feedback")
                feedback_started = time.perf_counter()
                feedback = validate_record(feedback_fn(generated))
                if any(feedback[k] != generated[k] for k in ("id", "image", "question", "response", "response_ids")):
                    raise ValueError("Feedback changed the sampled response or token IDs")
                feedback_seconds = time.perf_counter() - feedback_started
                write_json(path, {"attempt": attempt, "actor_update": counts["updated"],
                                 "feedback": feedback, "stage": "verified"})
                status("token_alignment_and_update")
                labels = Counter(c["label"] for c in feedback["claims"])
                row = {"attempt": attempt, "epoch": epoch, "record_index": index,
                    "record_id": source["id"], "actor_update": counts["updated"], "lr": lr,
                    "positive_claims": labels["+"], "negative_claims": labels["-"],
                    "uncertain_claims": labels["?"], "generation_seconds": generation_seconds,
                    "feedback_seconds": feedback_seconds,
                    "artifact": str(path.relative_to(root))}
                if not labels["-"]:
                    row.update(skipped=True, reason="no_negative_claims")
                else:
                    try:
                        ids, offsets = response_tokens(backend.tokenizer, feedback)
                    except ValueError as exc:
                        row.update(skipped=True, reason="unalignable_response", detail=str(exc))
                    else:
                        units, alignment = align_claims(feedback, offsets, allow_whole_claim_negative=True)
                        row.update(units=units, alignment=alignment)
                        if not any(u["label"] == "-" and u["weight"] > 0 and u["token_indices"] for u in units):
                            row.update(skipped=True, reason="no_aligned_negative_tokens")
                        else:
                            nll = backend.token_nll(feedback, ids, image_root=image_root)
                            pos, neg, stats = masked_objectives(nll, units)
                            row["objectives"] = stats
                            row.update(response_step(backend.model, pos, neg, mode="modulated",
                                lr=lr, alpha=alpha, beta=beta, max_update_norm=max_update_norm))
                            del nll, pos, neg
                            if audit_loss_change and not row["skipped"]:
                                with torch.no_grad():
                                    after = backend.token_nll(feedback, ids, image_root=image_root)
                                    p_after, n_after, _ = masked_objectives(after, units)
                                row["positive_loss_after"] = float(p_after) if p_after is not None else None
                                row["negative_loss_after"] = float(n_after) if n_after is not None else None
                                del after, p_after, n_after
                counts["attempted"] += 1
                counts["skipped" if row["skipped"] else "updated"] += 1
                reasons[row["reason"]] += 1
                row["global_step"] = counts["updated"]
                row["elapsed_seconds"] = time.perf_counter() - started
                if cuda_devices:
                    row["gpu_peak_allocated_bytes"] = sum(torch.cuda.max_memory_allocated(d) for d in cuda_devices)
                _append(log, row)
                metrics.record(row, record_index=index)
                write_json(root / "training_metrics_summary.json", metrics.summary())
                status("attempt_committed")
                if not row["skipped"] and counts["updated"] % checkpoint_every == 0:
                    status("checkpoint")
                    checkpoint = _save_checkpoint(backend, root,
                        f"checkpoint-{counts['updated']:06d}", steps_path, state())
                if counts["attempted"] % log_every == 0:
                    print(json.dumps({"attempt": attempt, "updated": counts["updated"],
                        "skipped": counts["skipped"], "reason": row["reason"],
                        "negative_claims": labels["-"], "elapsed_seconds": row["elapsed_seconds"]}), flush=True)
        # Seal even when the finite attempt budget ends short of the target.
        latest = json.loads((checkpoint / "online_state.json").read_text(encoding="utf-8"))
        if latest["counts"] != dict(counts):
            checkpoint = _save_checkpoint(backend, root,
                f"checkpoint-{counts['updated']:06d}-attempt-{counts['attempted']:08d}", steps_path, state())
        complete = counts["updated"] >= max_updates
        manifest.update(status="completed" if complete else "target_not_reached", stage="finished",
            counts=dict(counts), reasons=dict(reasons), finished_utc=_now(),
            final_checkpoint=str(checkpoint), updated_utc=_now())
        write_json(root / "manifest.json", manifest)
        write_json(root / "training_metrics_summary.json", metrics.summary())
        if not complete:
            raise TrainingTargetNotReached(f"Attempt budget exhausted: {counts['updated']}/{max_updates} successful updates")
        return manifest
    except BaseException as exc:
        # No emergency adapter is saved: an exception can occur after mutation.
        # A supervisor resumes only the last fully sealed checkpoint.
        if manifest["status"] != "target_not_reached":
            manifest.update(status="failed", stage="interrupted", error_type=type(exc).__name__,
                            error=str(exc), updated_utc=_now(), counts=dict(counts))
            write_json(root / "manifest.json", manifest)
        raise
    finally:
        metrics.close()
