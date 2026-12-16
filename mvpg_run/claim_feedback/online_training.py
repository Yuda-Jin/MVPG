"""Current-policy generation, frozen feedback and per-response updates.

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
import copy

from .backends import response_tokens
from .checkpointing import backend_signature, capture_rng_state, restore_rng_state
from .data import align_claims, validate_record
from .metrics import TrainingMetrics
from .optimization import masked_objectives, response_step, retention_step
from .training import TrainingTargetNotReached, provenance, seed_everything, write_json


PROTOCOL = "current_policy_faithscore_claim_sgd_v1"
OPTIMIZER_PROTOCOL = "current_policy_faithscore_claim_optimizer_v2"
REFERENCE_KL_SETTINGS = {
    "direction": "reference_to_student",
    "reference_policy": "original_frozen_base_without_lora",
    "vocabulary": "full",
    "positions": "aligned_positive_response_tokens_only",
    "temperature": 1.0,
    "eos": "included_in_vocabulary_no_additional_target_positions",
    "retention_guarantee": "local_first_order_only_not_a_finite_step_kl_bound",
}


def _routing_counts(rows=()):
    counts = dict(correction_attempts=0, correction_updates=0, correction_skipped=0,
                  retention_attempts=0, retention_updates=0, retention_skipped=0,
                  skipped_feedback_attempts=0)
    for row in rows:
        _record_routing(counts, row)
    return counts


def _record_routing(counts, row):
    if row.get("feedback_routing") != "split_nll_kl":
        raise ValueError("Routed history contains another feedback mode")
    branch = row.get("update_branch")
    if branch == "skip" and row.get("skipped") is True:
        counts["skipped_feedback_attempts"] += 1
    elif branch in ("correction", "retention") and isinstance(row.get("skipped"), bool):
        counts[branch + "_attempts"] += 1
        counts[branch + ("_skipped" if row["skipped"] else "_updates")] += 1
    else:
        raise ValueError("Invalid routed history branch/skip status")


def _answer_route(feedback, *, skip_fully_positive=False):
    """An unobserved negative is not evidence of an entirely supported answer."""
    claims = feedback["claims"]
    if any(claim["label"] == "-" for claim in claims):
        return "correction", None
    if not claims:
        return "skip", "no_verifiable_claims"
    if any(claim["label"] != "+" or claim["weight"] <= 0 for claim in claims):
        return "skip", "unresolved_without_negative"
    if feedback.get("metadata", {}).get("decomposition", {}).get("rejected"):
        return "skip", "unverified_rejected_claims"
    if skip_fully_positive:
        return "skip", "all_positive_ablation"
    return "retention", None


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


def _save_checkpoint(backend, root, name, history_path, state, optimizer=None):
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
    if optimizer is not None:
        torch.save(optimizer.state_dict(), pending / "optimizer_state.pt")
    sealed = dict(state, schema=OPTIMIZER_PROTOCOL if optimizer is not None else PROTOCOL,
                  saved_utc=_now())
    sealed["files"] = {str(p.relative_to(pending)): _sha(p)
                       for p in sorted(pending.rglob("*")) if p.is_file()}
    write_json(pending / "online_state.json", sealed)
    pending.replace(target)
    pointer = {"path": name,
        "state_sha256": _sha(target / "online_state.json"),
        "updated": state["counts"]["updated"], "attempted": state["counts"]["attempted"]}
    if "optimizer_steps" in state["counts"]:
        pointer["optimizer_steps"] = state["counts"]["optimizer_steps"]
    write_json(root / "latest_checkpoint.json", pointer)
    print(f"Saved checkpoint: {target} ({pointer.get('optimizer_steps', pointer['updated'])} updates)", flush=True)
    return target


def _batch_history_steps(rows, batch_size, image_count, *, split_routed=False, per_sample_routed=False):
    """Validate the optimizer steps in each complete journaled rollout batch."""
    steps, cursor = 0, 0
    while cursor < len(rows):
        size = rows[cursor].get("rollout_batch_size")
        if (type(size) is not int or not 1 <= size <= batch_size or cursor + size > len(rows)
                or cursor % image_count + size > image_count):
            raise ValueError("Invalid or incomplete rollout batch in sealed history")
        batch = rows[cursor:cursor + size]
        if per_sample_routed:
            successful = [row for row in batch if not row["skipped"]]
            advanced = len(successful)
            if (any(row.get("update_branch") not in {"correction", "retention"}
                    or row.get("routed_optimizer_step") != steps + i
                    for i, row in enumerate(successful, 1))
                    or any("routed_optimizer_step" in row for row in batch if row["skipped"])):
                raise ValueError("Per-sample optimizer substep history changed")
        elif split_routed:
            corrections = [row for row in batch if not row["skipped"] and row["update_branch"] == "correction"]
            retention = [row for row in batch if not row["skipped"] and row["update_branch"] == "retention"]
            advanced = len(corrections) + bool(retention)
            if (any(row.get("routed_optimizer_step") != steps + i for i, row in enumerate(corrections, 1))
                    or any(row.get("routed_optimizer_step") != steps + advanced for row in retention)
                    or any("routed_optimizer_step" in row for row in batch if row["skipped"])):
                raise ValueError("Routed optimizer substep history changed")
        else:
            advanced = int(any(not row["skipped"] for row in batch))
        steps += advanced
        for index, row in enumerate(batch):
            last = index == size - 1
            if (row.get("rollout_batch_first_attempt") != cursor + 1
                    or row.get("rollout_batch_size") != size or row.get("optimizer_step") != steps
                    or row.get("actor_update") != steps - advanced
                    or row.get("optimizer_step_advanced") is not bool(advanced and last)
                    or ((split_routed or per_sample_routed)
                        and row.get("optimizer_step_advanced_count") != (advanced if last else 0))):
                raise ValueError("Rollout batch optimizer history changed")
        cursor += size
    return steps


def _load_checkpoint(path, *, plan_hash, signature, records, seed, optimizer_settings=None):
    import torch
    path = Path(path).resolve()
    state = json.loads((path / "online_state.json").read_text(encoding="utf-8"))
    protocol = OPTIMIZER_PROTOCOL if optimizer_settings is not None else PROTOCOL
    if state.get("schema") != protocol or state.get("plan_sha256") != plan_hash:
        raise ValueError("Online resume requires the same input, feedback protocol and training settings")
    if state.get("signature") != signature:
        raise ValueError("Online checkpoint backend signature changed")
    files = state.get("files", {})
    if "history.jsonl" not in files or "rng_state.pt" not in files:
        raise ValueError("Online checkpoint lacks sealed history/RNG")
    if optimizer_settings is not None:
        if "optimizer_state.pt" not in files or state.get("optimizer") != optimizer_settings:
            raise ValueError("Online checkpoint lacks matching sealed optimizer state")
    for name, expected in files.items():
        item = (path / name).resolve()
        if path not in item.parents or not item.is_file() or _sha(item) != expected:
            raise ValueError(f"Checkpoint file changed or is unsafe: {name}")
    history = (path / "history.jsonl").read_bytes()
    rows = [json.loads(line) for line in history.splitlines()]
    counts = state.get("counts", {})
    batch_size = signature.get("rollout_batch_size", 1)
    count_keys = {"attempted", "updated", "skipped"}
    if batch_size > 1:
        count_keys.add("optimizer_steps")
    if set(counts) != count_keys or any(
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
    split_routed = signature.get("batch_update_schedule") == "split_routed"
    per_sample_routed = signature.get("batch_update_schedule") == "per_sample_routed"
    if (batch_size > 1 and _batch_history_steps(rows, batch_size, len(records),
            split_routed=split_routed, per_sample_routed=per_sample_routed)
            != counts["optimizer_steps"]):
        raise ValueError("Online checkpoint optimizer-step count differs from sealed batches")
    if signature.get("feedback_routing") == "split_nll_kl" and state.get("routing_counts") != _routing_counts(rows):
        raise ValueError("Routed checkpoint counters differ from the sealed history")
    optimizer_state = (torch.load(path / "optimizer_state.pt", map_location="cpu", weights_only=True)
                       if optimizer_settings is not None else None)
    return state, history, torch.load(path / "rng_state.pt", map_location="cpu", weights_only=True), optimizer_state


def _continuation_semantics(plan):
    """Only cumulative budget and recorded source revisions may be different."""
    result = copy.deepcopy(plan)
    result.pop("continuation", None)
    result.pop("routing_windows", None)
    result.get("settings", {}).pop("target_attempts", None)
    result.get("config", {}).pop("source_sha256", None)
    return result


def _prepare_continuation(checkpoint, plan, *, records, seed, optimizer_settings,
                          max_attempts, checkpoint_every):
    """Validate a sealed completed parent without modifying its experiment."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    parent_root = checkpoint.parent
    parent_plan_path = parent_root / "plan.json"
    parent_plan = json.loads(parent_plan_path.read_text(encoding="utf-8"))
    parent_hash = _digest(parent_plan)
    if (plan["settings"].get("budget_unit") != "attempts"
            or parent_plan.get("settings", {}).get("budget_unit") != "attempts"):
        raise ValueError("Continuation requires a cumulative image-attempt budget")
    # The initial zero-step adapter remains part of the lineage, but must never
    # replace the parent's trained adapter or reset counters on continuation.
    previous_initial = parent_plan.get("settings", {}).get("initial_checkpoint")
    if previous_initial is not None and "initial_checkpoint" not in plan["settings"]:
        plan["settings"]["initial_checkpoint"] = copy.deepcopy(previous_initial)
    if _continuation_semantics(parent_plan) != _continuation_semantics(plan):
        raise ValueError("Continuation training semantics changed; only a larger budget and source hashes are allowed")
    parent_manifest = json.loads((parent_root / "manifest.json").read_text(encoding="utf-8"))
    if parent_manifest.get("plan_sha256") != parent_hash or parent_manifest.get("checkpoint_every") != checkpoint_every:
        raise ValueError("Continuation parent manifest or checkpoint interval changed")
    loaded = _load_checkpoint(checkpoint, plan_hash=parent_hash, signature=plan["signature"],
        records=records, seed=seed, optimizer_settings=optimizer_settings)
    state = loaded[0]
    old_target = parent_plan["settings"].get("target_attempts")
    if (type(old_target) is not int or state["counts"]["attempted"] != old_target
            or max_attempts <= old_target):
        raise ValueError("Continuation must extend a completed sealed attempt budget")
    old_sources = parent_plan.get("config", {}).get("source_sha256", {})
    new_sources = plan.get("config", {}).get("source_sha256", {})
    if not isinstance(old_sources, dict) or not isinstance(new_sources, dict):
        raise ValueError("Continuation source hashes must be objects")
    info = {
        "schema": "sealed_online_attempt_continuation_v1",
        "parent_checkpoint": str(checkpoint),
        "parent_state_sha256": _sha(checkpoint / "online_state.json"),
        "parent_plan": str(parent_plan_path), "parent_plan_sha256": parent_hash,
        "parent_source_sha256": copy.deepcopy(old_sources),
        "source_sha256": copy.deepcopy(new_sources),
        "source_changes": {name: {"parent": old_sources.get(name), "current": new_sources.get(name)}
                           for name in sorted(old_sources.keys() | new_sources.keys())
                           if old_sources.get(name) != new_sources.get(name)},
        "start_counts": dict(state["counts"]),
        "parent_target_attempts": old_target, "target_attempts": max_attempts,
        "checkpoint_every": checkpoint_every,
        "restored": ["adapter", "shared_optimizer_moments_and_step", "rng", "history", "cumulative_image_cursor"],
        "parent_artifacts": "remain_in_parent_directory_not_copied",
    }
    if state.get("routing_counts") is not None:
        info["start_routing_counts"] = dict(state["routing_counts"])
    plan["continuation"] = info
    return checkpoint, loaded


def _initial_checkpoint(path):
    """Bind a new experiment to an intact zero-update starting snapshot."""
    checkpoint = Path(path).expanduser().resolve()
    state_path = checkpoint / "online_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    zero_counts = {"attempted": 0, "updated": 0, "skipped": 0}
    if (state.get("schema") not in (PROTOCOL, OPTIMIZER_PROTOCOL)
            or state.get("counts") not in (zero_counts, dict(zero_counts, optimizer_steps=0))):
        raise ValueError("Initial checkpoint must be a sealed zero-update online snapshot")
    files = state.get("files", {})
    if not isinstance(files, dict) or not {"history.jsonl", "rng_state.pt"} <= files.keys():
        raise ValueError("Initial checkpoint lacks sealed files")
    adapter_weights = [name for name in ("adapter_model.bin", "adapter_model.safetensors")
                       if (checkpoint / name).is_file()]
    if adapter_weights:
        required = {"adapter_config.json", *adapter_weights}
        if not required <= files.keys() or not (checkpoint / "adapter_config.json").is_file():
            raise ValueError("Initial adapter weights/configuration must all be sealed")
    else:
        weight_files = {p.name for p in checkpoint.glob("*.pt")} - {"rng_state.pt", "optimizer_state.pt"}
        if not weight_files or not weight_files <= files.keys():
            raise ValueError("Initial checkpoint model weights must be sealed")
    for name, expected in files.items():
        if not isinstance(name, str) or "\\" in name or ":" in name:
            raise ValueError("Initial checkpoint file changed or is unsafe")
        item = (checkpoint / name).resolve()
        if checkpoint not in item.parents or not item.is_file() or _sha(item) != expected:
            raise ValueError("Initial checkpoint file changed or is unsafe")
    if (checkpoint / "history.jsonl").read_bytes().strip():
        raise ValueError("Initial checkpoint history must be empty")
    return {"path": str(checkpoint), "state_sha256": _sha(state_path), "files_sha256": files}


def _optimizer_settings(name, lr, betas, eps, weight_decay):
    if name not in ("sgd", "adamw"):
        raise ValueError("optimizer_name must be sgd or adamw")
    if name == "sgd":
        return None
    if (not isinstance(betas, (tuple, list)) or len(betas) != 2
            or any(isinstance(b, bool) or not isinstance(b, (int, float))
                   or not math.isfinite(b) or not 0 <= b < 1 for b in betas)):
        raise ValueError("AdamW betas must be two finite values in [0,1)")
    if isinstance(eps, bool) or not isinstance(eps, (float, int)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("AdamW eps must be finite and positive")
    if (isinstance(weight_decay, bool) or not isinstance(weight_decay, (float, int))
            or not math.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("AdamW weight decay must be finite and nonnegative")
    return {"name": "adamw", "lr": float(lr), "betas": [float(b) for b in betas],
            "eps": float(eps), "weight_decay": float(weight_decay),
            "update_policy": "modulated_gradient_adamw_actual_delta_projection"}


def _check_optimizer_state(payload, settings, parameters, updates):
    """Do not let load_state_dict silently replace the requested hyperparameters."""
    import torch
    if not isinstance(payload, dict) or not isinstance(payload.get("state"), dict):
        raise ValueError("Invalid AdamW state")
    groups = payload.get("param_groups")
    if not isinstance(groups, list) or len(groups) != 1:
        raise ValueError("AdamW checkpoint must have one parameter group")
    group = groups[0]
    if any(group.get(key) != settings[key] for key in ("lr", "eps", "weight_decay")) or list(group.get("betas", [])) != settings["betas"]:
        raise ValueError("AdamW checkpoint hyperparameters differ")
    ids = group.get("params")
    if (not isinstance(ids, list) or len(ids) != len(parameters) or len(set(ids)) != len(ids)
            or any(type(index) is not int for index in ids)):
        raise ValueError("AdamW checkpoint parameter group differs")
    states = payload["state"]
    if updates == 0:
        if states:
            raise ValueError("Zero-update AdamW checkpoint must have empty moments")
        return
    if set(states) != set(ids):
        raise ValueError("AdamW checkpoint moment coverage differs")
    for index, parameter in zip(ids, parameters):
        item = states[index]
        if not isinstance(item, dict) or not {"step", "exp_avg", "exp_avg_sq"} <= item.keys():
            raise ValueError("Incomplete AdamW moments")
        step = item["step"]
        if not isinstance(step, torch.Tensor) or step.numel() != 1 or not torch.isfinite(step).all() or float(step) != updates:
            raise ValueError("AdamW step count differs from successful updates")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = item[key]
            if not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape or not torch.isfinite(tensor).all():
                raise ValueError("Invalid AdamW moment tensor")


def train_online(backend, records, feedback_fn, output_dir, *, max_updates=5000,
                 max_attempts=100000, checkpoint_every=500, seed=42,
                 lr=1e-3, alpha=1.0, beta=1.0, max_update_norm=1e-3,
                 max_new_tokens=256, temperature=0.7, top_p=0.9,
                 image_root=".", resume=None, config=None, tensorboard=False,
                 audit_loss_change=False, log_every=1, optimizer_name="sgd",
                 optimizer_betas=(0.9, 0.999), optimizer_eps=1e-8,
                 weight_decay=0.0, init_checkpoint=None, budget_unit="updates",
                 checkpoint_every_attempts=None, positive_objective="nll",
                 feedback_routing="legacy", retention_kl_coefficient=0.1,
                 retention_objective=None,
                 continue_from=None, routing_window_start=None, routing_window_size=100,
                 rollout_batch_size=1, batch_update_schedule="shared",
                 skip_fully_positive=False, sentence_correction=False):
    """Generate text with the current actor before each rollout batch.

    ``feedback_fn`` must return the same sampled text/IDs with source-anchored
    claim labels. FaithScore gives claim labels rather than error-word labels:
    whole-claim negative anchors are an explicit protocol choice here. Any
    positive/negative shared tokens are removed by the existing alignment code.

    ``budget_unit='attempts'`` finishes after ``max_attempts`` committed image
    generations, including skipped responses; ``max_updates`` is not its goal.
    Recoverable atomic-decomposition failures also consume one such generation
    and are recorded without visual labels. The default update-budget protocol
    remains unchanged. Optional attempt snapshots limit work lost to a crash.

    ``positive_objective='reference_kl'`` replaces supported-token NLL with
    full-vocabulary KL(original frozen base || student) at the same positive
    anchors. Unsupported anchors retain their NLL-increasing correction. This
    is a regularizer and local direction guard, not a finite-step KL bound.

    ``feedback_routing='split_nll_kl'`` instead retains the original mixed-answer
    NLL correction and uses KL only for fully supported, safely aligned answers.
    Its coefficient scales both the KL objective and the actual parameter-delta
    cap. Both branches share optimizer moments; routing counters distinguish
    correction updates from retention updates and are sealed with the journal.

    With a larger rollout batch, generate with one actor snapshot, route and
    modulate each response independently. The shared schedule uses one AdamW
    step. The split schedule takes a protected step per correction response,
    then one separate step on the mean KL objective at the updated parameters.
    Image-level counts track participation; optimizer steps are counted separately.
    The per_sample_routed schedule instead updates each valid answer in original
    rollout order. With ``retention_objective='reference_kl'``, supported answers
    each take their own pure reference-KL step. Omitting this option preserves
    the earlier per-sample protocol: NLL plus reference KL after removing the KL
    component opposing the current NLL gradient. The retention coefficient
    scales the KL objective and the whole retention cap in either protocol.
    """
    import torch
    if continue_from and resume not in (None, "auto"):
        raise ValueError("continue_from permits only resume=auto for subsequent recovery")
    if routing_window_start is not None and (type(routing_window_start) is not int or routing_window_start < 0):
        raise ValueError("routing_window_start must be a nonnegative attempt number")
    if type(routing_window_size) is not int or routing_window_size < 1:
        raise ValueError("routing_window_size must be a positive integer")
    if type(rollout_batch_size) is not int or rollout_batch_size < 1:
        raise ValueError("rollout_batch_size must be a positive integer")
    batched = rollout_batch_size > 1
    if batch_update_schedule not in ("shared", "split_routed", "per_sample_routed"):
        raise ValueError("batch_update_schedule must be shared, split_routed or per_sample_routed")
    split_routed = batch_update_schedule == "split_routed"
    per_sample_routed = batch_update_schedule == "per_sample_routed"
    independent_updates = split_routed or per_sample_routed
    if independent_updates and not batched:
        raise ValueError(f"{batch_update_schedule} requires rollout_batch_size > 1")
    if batched:
        if feedback_routing != "split_nll_kl" or budget_unit != "attempts" or optimizer_name != "adamw":
            raise ValueError("Batched rollouts require routed feedback, an attempt budget and AdamW")
        if not callable(getattr(backend, "generate_batch", None)) or not callable(getattr(feedback_fn, "feedback_batch", None)):
            raise ValueError("Batched rollouts require backend.generate_batch and feedback_fn.feedback_batch")
        from .optimization import commit_response_batch, response_direction
    if feedback_routing not in ("legacy", "split_nll_kl"):
        raise ValueError("feedback_routing must be legacy or split_nll_kl")
    routed = feedback_routing == "split_nll_kl"
    if type(skip_fully_positive) is not bool:
        raise ValueError("skip_fully_positive must be a bool")
    if skip_fully_positive and not routed:
        raise ValueError("skip_fully_positive requires split_nll_kl feedback routing")
    if sentence_correction and (not routed or skip_fully_positive):
        raise ValueError("Sentence correction requires the full correction/KL routing policy")
    if retention_objective not in (None, "reference_kl", "nll_protected_kl"):
        raise ValueError("retention_objective must be reference_kl or nll_protected_kl")
    if retention_objective is not None and not routed:
        raise ValueError("retention_objective requires split_nll_kl feedback routing")
    if retention_objective == "nll_protected_kl" and not per_sample_routed:
        raise ValueError("nll_protected_kl requires per_sample_routed updates")
    # Keep the original settings/signatures unchanged unless the new pure-KL
    # per-sample variant is explicitly selected; old sealed runs remain distinct.
    nll_protected_retention = per_sample_routed and retention_objective != "reference_kl"
    if routed:
        if positive_objective != "nll":
            raise ValueError("split_nll_kl requires positive_objective=nll for correction")
        if (isinstance(retention_kl_coefficient, bool)
                or not isinstance(retention_kl_coefficient, (float, int))
                or not math.isfinite(retention_kl_coefficient)
                or not 0 < retention_kl_coefficient <= 1):
            raise ValueError("retention_kl_coefficient must be in (0,1]")
    if positive_objective not in ("nll", "reference_kl"):
        raise ValueError("positive_objective must be nll or reference_kl")
    if (positive_objective == "reference_kl" or routed) and not callable(getattr(backend, "token_nll_and_reference_kl", None)):
        raise ValueError("reference_kl requires backend.token_nll_and_reference_kl")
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
    if budget_unit not in ("updates", "attempts"):
        raise ValueError("budget_unit must be updates or attempts")
    if checkpoint_every_attempts is not None and (
            type(checkpoint_every_attempts) is not int or checkpoint_every_attempts < 1):
        raise ValueError("checkpoint_every_attempts must be a positive integer or None")
    optimizer_settings = _optimizer_settings(optimizer_name, lr, optimizer_betas, optimizer_eps, weight_decay)
    cfc = os.environ.get("MVPG_CFC") == "1"
    project_only = os.environ.get("MVPG_PROJECT_ONLY") == "1"
    if cfc and project_only:
        raise ValueError("Choose only one correction mode")
    correction_mode = "project_only" if project_only else "cfc" if cfc else "modulated"
    if cfc or project_only:
        if not per_sample_routed or nll_protected_retention or optimizer_name != "adamw" or alpha != 1 or beta != 1:
            raise ValueError("CFC requires per-sample AdamW and independent pure KL with unit coefficients")
        optimizer_settings["update_policy"] = ("project_only_or_reference_kl_v1"
            if project_only else "cfc_aggregate_or_reference_kl_v1")
    elif per_sample_routed:
        optimizer_settings["update_policy"] = ("per_sample_correction_or_nll_protected_kl_v1"
            if nll_protected_retention else "per_sample_correction_or_reference_kl_v1")
    elif split_routed:
        optimizer_settings["update_policy"] = "separate_projected_correction_steps_then_guarded_mean_kl_step"
    elif batched:
        optimizer_settings["update_policy"] = "samplewise_modulation_mean_adamw_batch_actual_delta_cap"
    protocol = OPTIMIZER_PROTOCOL if optimizer_settings is not None else PROTOCOL
    initial = _initial_checkpoint(init_checkpoint) if init_checkpoint else None
    records = [validate_record(r) for r in records]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Input images must have unique IDs and cannot be empty")
    if any(r["response"] or r["claims"] or r.get("response_ids") for r in records):
        raise ValueError("Online input must contain images/prompts, not frozen responses or feedback")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(mode=correction_mode, lr=lr, alpha=alpha, beta=beta,
        max_update_norm=max_update_norm, seed=seed, image_root=str(Path(image_root).resolve()),
        max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
        allow_whole_claim_negative=True, skip_no_negative=True,
        audit_loss_change=audit_loss_change)
    if optimizer_settings is not None:
        settings.update(optimizer=optimizer_settings, audit_forward_mode="grad_enabled_before_and_after")
    if initial is not None:
        settings["initial_checkpoint"] = initial
    if budget_unit == "attempts":
        settings.update(budget_unit="attempts", target_attempts=max_attempts,
                        recoverable_decomposition_failure="committed_skip_without_labels")
    if checkpoint_every_attempts is not None:
        settings["checkpoint_every_attempts"] = checkpoint_every_attempts
    if batched:
        settings.update(rollout_batch_size=rollout_batch_size, checkpoint_every_optimizer_steps=checkpoint_every,
                        batch_update="mean_of_valid_samplewise_modulated_directions_then_one_adamw",
                        batch_audit="samplewise_dots_with_shared_actual_update",
                        batch_cap_policy="full_cap_for_correction_or_mixed_scaled_cap_for_retention_only",
                        updated_image_count="responses_contributing_to_successful_batch_steps")
    if split_routed:
        settings.update(batch_update_schedule=batch_update_schedule,
                        batch_update="sequential_protected_correction_then_mean_kl_adamw",
                        batch_audit="actual_correction_step_and_end_of_batch_nll",
                        batch_cap_policy="full_cap_for_each_correction_and_scaled_cap_for_separate_retention_step")
    if per_sample_routed:
        settings.update(batch_update_schedule=batch_update_schedule,
                        batch_update="sequential_original_order_one_adamw_per_valid_response",
                        batch_audit="individual_actual_step_and_end_of_batch_nll_and_kl",
                        batch_cap_policy=("full_cap_per_correction_scaled_cap_per_nll_protected_kl"
                            if nll_protected_retention else "full_cap_per_correction_scaled_cap_per_reference_kl"))
    if positive_objective == "reference_kl":
        settings.update(positive_objective=positive_objective,
                        positive_reference_kl=dict(REFERENCE_KL_SETTINGS))
    routing_settings = None
    if routed:
        routing_settings = dict(
            correction_objective="positive_nll_and_negative_nll_ascent_with_modulation",
            retention_reference_kl=dict(REFERENCE_KL_SETTINGS),
            retention_kl_coefficient=float(retention_kl_coefficient),
            retention_max_update_norm=max_update_norm * retention_kl_coefficient,
            retention_coefficient_policy=("multiply_KL_and_scale_retention_only_batch_delta_cap"
                if batched and not independent_updates else "multiply_KL_and_scale_actual_delta_cap"),
            optimizer_state=("shared_original_optimizer_moments" if optimizer_settings is not None
                             else "manual_sgd_no_moments"),
            gate="nonempty_all_supported_positive_weight_no_rejected_or_unresolved_claims",
            retention_alignment="no_boundary_crossing_truncated_or_unresolved_claims",
        )
        if nll_protected_retention:
            routing_settings.update(
                retention_objective="supported_nll_plus_conflict_projected_reference_kl_v1",
                retention_nll_coefficient=1.0,
                retention_projection="remove_opposing_kl_component_against_current_supported_nll_gradient",
                retention_actual_delta_guard="supported_nll_first_order_nonincrease",
                retention_coefficient_policy="multiply_KL_only_and_scale_whole_retention_actual_delta_cap")
        elif per_sample_routed:
            routing_settings.update(
                retention_objective="reference_kl_only",
                retention_nll_coefficient=0.0,
                retention_projection="none_against_student_nll",
                retention_actual_delta_guard="reference_kl_first_order_nonincrease")
        if sentence_correction:
            routing_settings["correction_scope"] = "source_sentence"
        if skip_fully_positive:
            routing_settings.update(fully_positive_action="skip_all_positive_ablation",
                                    retention_objective="disabled_by_routing_ablation")
            settings["skip_fully_positive"] = True
        settings.update(feedback_routing=feedback_routing, answer_routing=routing_settings,
                        retention_kl_coefficient=float(retention_kl_coefficient),
                        retention_max_update_norm=routing_settings["retention_max_update_norm"],
                        skip_no_negative=skip_fully_positive)
    signature = backend_signature(backend, config)
    if positive_objective == "reference_kl":
        signature.update(positive_objective=positive_objective,
                         positive_reference_kl=dict(REFERENCE_KL_SETTINGS))
    if routed:
        signature.update(feedback_routing=feedback_routing, answer_routing=routing_settings)
    if batched:
        signature["rollout_batch_size"] = rollout_batch_size
    if independent_updates:
        signature["batch_update_schedule"] = batch_update_schedule
    plan = {"schema": protocol, "records_sha256": _digest(records),
            "image_count": len(records), "settings": settings, "signature": signature,
            "feedback": getattr(feedback_fn, "protocol", None), "config": config or {}}
    plan_path = root / "plan.json"
    saved_plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None
    continuation_loaded, continuation_checkpoint = None, None
    if saved_plan and saved_plan.get("continuation"):
        if not resume:
            raise ValueError("Existing online output requires --resume and an unchanged protocol")
        plan["continuation"] = copy.deepcopy(saved_plan["continuation"])
        if checkpoint_every != plan["continuation"]["checkpoint_every"]:
            raise ValueError("Continuation checkpoint interval must remain unchanged on recovery")
        if continue_from and str(Path(continue_from).expanduser().resolve()) != plan["continuation"]["parent_checkpoint"]:
            raise ValueError("Continuation parent differs from the existing output lineage")
        if initial is None and saved_plan["settings"].get("initial_checkpoint") is not None:
            settings["initial_checkpoint"] = copy.deepcopy(saved_plan["settings"]["initial_checkpoint"])
    elif continue_from:
        if saved_plan is not None:
            raise ValueError("Continuation requires a new output directory")
        continuation_checkpoint, continuation_loaded = _prepare_continuation(continue_from, plan,
            records=records, seed=seed, optimizer_settings=optimizer_settings,
            max_attempts=max_attempts, checkpoint_every=checkpoint_every)
    continuation = plan.get("continuation")
    if (continuation and continuation_loaded is None and resume == "auto"
            and not (root / "latest_checkpoint.json").exists()):
        # A process can die after publishing its new plan but before publishing
        # the local inherited snapshot. Revalidate its pinned parent instead of
        # silently initializing a zero-step student on the next supervisor run.
        expected_continuation = copy.deepcopy(continuation)
        continuation_checkpoint, continuation_loaded = _prepare_continuation(
            continuation["parent_checkpoint"], plan, records=records, seed=seed,
            optimizer_settings=optimizer_settings, max_attempts=max_attempts,
            checkpoint_every=checkpoint_every)
        if plan["continuation"] != expected_continuation:
            raise ValueError("Continuation parent provenance changed before local recovery")
        existing_history = root / "steps.jsonl"
        if existing_history.exists() and existing_history.read_bytes() != continuation_loaded[1]:
            raise ValueError("Continuation history has no matching locally sealed checkpoint")
    if routing_window_start is None:
        if continuation:
            routing_window_start = continuation["start_counts"]["attempted"]
        elif saved_plan and saved_plan.get("routing_windows"):
            routing_window_start = saved_plan["routing_windows"]["start_attempt"]
        elif not saved_plan and routed and budget_unit == "attempts":
            routing_window_start = 0
    if routing_window_start is not None:
        if not routed or budget_unit != "attempts":
            if saved_plan:
                raise ValueError("Existing online output requires --resume and an unchanged protocol (routing windows differ)")
            raise ValueError("Routing windows require split_nll_kl and an attempt budget")
        if continuation and routing_window_start != continuation["start_counts"]["attempted"]:
            raise ValueError("Continuation routing windows must begin after the parent attempt count")
        plan["routing_windows"] = dict(start_attempt=routing_window_start,
            window_size=routing_window_size, scope="new_committed_attempts_only_no_parent_backfill")
    plan_hash = _digest(plan)
    if plan_path.exists():
        if not resume or saved_plan != plan:
            raise ValueError("Existing online output requires --resume and an unchanged protocol")
    else:
        if any(root.iterdir()):
            raise ValueError("New online run requires an empty output directory")
        write_json(plan_path, plan)

    counts, reasons = Counter(attempted=0, updated=0, skipped=0), Counter()
    if batched:
        counts["optimizer_steps"] = 0
    history = b""
    resumed, rng_state, checkpoint, optimizer_state = None, None, None, None
    if continuation_loaded is not None:
        checkpoint = continuation_checkpoint
        resumed, history, rng_state, optimizer_state = continuation_loaded
        backend.load_checkpoint(checkpoint)
        counts.update(resumed["counts"])
        reasons.update(resumed["reasons"])
    elif resume:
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
            resumed, history, rng_state, optimizer_state = _load_checkpoint(checkpoint, plan_hash=plan_hash,
                signature=signature, records=records, seed=seed, optimizer_settings=optimizer_settings)
            backend.load_checkpoint(checkpoint)
            counts.update(resumed["counts"])
            reasons.update(resumed["reasons"])
    if checkpoint is None and initial is not None:
        backend.load_checkpoint(Path(initial["path"]))
    parameters = [parameter for parameter in backend.model.parameters() if parameter.requires_grad]
    optimizer = (torch.optim.AdamW(parameters, lr=lr, betas=tuple(optimizer_settings["betas"]),
                    eps=optimizer_settings["eps"], weight_decay=optimizer_settings["weight_decay"])
                 if optimizer_settings is not None else None)
    if optimizer_state is not None:
        _check_optimizer_state(optimizer_state, optimizer_settings, parameters,
                               counts["optimizer_steps"] if batched else counts["updated"])
        optimizer.load_state_dict(optimizer_state)
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    for name in ("steps.jsonl", "metrics.jsonl", "train.log", "manifest.json", "training_metrics_summary.json"):
        source = root / name
        if source.exists():
            archive = root / "recoveries" / session
            archive.mkdir(parents=True, exist_ok=True)
            source.replace(archive / name)
    artifacts = root / "details" / "sessions" / session
    artifacts.mkdir(parents=True, exist_ok=False)
    steps_path = root / "steps.jsonl"
    steps_path.write_bytes(history)
    feedback_status_counts = Counter(json.loads(line).get("feedback_status", "unknown")
                                     for line in history.splitlines()) if budget_unit == "attempts" else Counter()
    routing_counts = _routing_counts(json.loads(line) for line in history.splitlines()) if routed else None
    if routed and resumed is not None and resumed.get("routing_counts") != routing_counts:
        raise ValueError("Routed checkpoint counters differ from the sealed history")
    manifest = {"status": "running", "started_utc": _now(), "updated_utc": _now(),
        "protocol": protocol, "plan_sha256": plan_hash, "settings": settings,
        "target_updates": max_updates if budget_unit == "updates" else None, "max_attempts": max_attempts,
        "checkpoint_every": checkpoint_every, "checkpoint_step_unit": "successful_updates",
        "image_count": len(records), "counts": dict(counts), "reasons": dict(reasons),
        "resume_from": str(checkpoint) if checkpoint else None, "session": session,
        "negative_scope": "whole_atomic_claim_source_anchors_not_verified_error_words",
        "optimizer_state": ("sealed AdamW moments and step count; projected/capped actual update"
                            if optimizer is not None else "none: manual SGD without momentum or scheduler"),
        "provenance": provenance()}
    if budget_unit == "attempts":
        manifest.update(budget_unit="attempts", target_attempts=max_attempts,
                        feedback_status_counts=dict(feedback_status_counts))
    if checkpoint_every_attempts is not None:
        manifest["checkpoint_every_attempts"] = checkpoint_every_attempts
    if batched:
        manifest.update(rollout_batch_size=rollout_batch_size,
                        checkpoint_step_unit="successful_optimizer_steps",
                        optimizer_state="sealed AdamW moments; samplewise modulation and shared capped actual update")
    if split_routed:
        manifest.update(batch_update_schedule=batch_update_schedule,
                        optimizer_state="sealed AdamW moments; protected correction steps and separate capped KL step")
    if per_sample_routed:
        manifest.update(batch_update_schedule=batch_update_schedule,
                        optimizer_state=("sealed AdamW moments; individually guarded correction and NLL-protected KL steps"
                            if nll_protected_retention else
                            "sealed AdamW moments; individual correction and pure reference KL steps"))
    if positive_objective == "reference_kl":
        manifest.update(positive_objective=positive_objective,
                        positive_reference_kl=dict(REFERENCE_KL_SETTINGS))
    if routed:
        manifest.update(feedback_routing=feedback_routing, answer_routing=routing_settings,
                        retention_kl_coefficient=float(retention_kl_coefficient),
                        retention_max_update_norm=routing_settings["retention_max_update_norm"],
                        routing_counts=dict(routing_counts))
    if continuation:
        manifest["continuation"] = copy.deepcopy(continuation)
    if plan.get("routing_windows"):
        manifest["routing_windows"] = dict(plan["routing_windows"])
    write_json(root / "manifest.json", manifest)

    def state():
        payload = {"plan_sha256": plan_hash, "signature": signature,
                   "counts": dict(counts), "reasons": dict(reasons), "session": session}
        if optimizer_settings is not None:
            payload["optimizer"] = optimizer_settings
        if budget_unit == "attempts":
            payload.update(budget_unit="attempts", target_attempts=max_attempts,
                           feedback_status_counts=dict(feedback_status_counts))
        if routed:
            payload.update(feedback_routing=feedback_routing, answer_routing=routing_settings,
                           routing_counts=dict(routing_counts))
        if continuation:
            payload["continuation"] = copy.deepcopy(continuation)
        if plan.get("routing_windows"):
            payload["routing_windows"] = dict(plan["routing_windows"])
        return payload

    def status(stage, **extra):
        manifest.update(status="running", stage=stage, updated_utc=_now(),
                        counts=dict(counts), reasons=dict(reasons), **extra)
        if budget_unit == "attempts":
            manifest["feedback_status_counts"] = dict(feedback_status_counts)
        if routed:
            manifest["routing_counts"] = dict(routing_counts)
        write_json(root / "manifest.json", manifest)

    if rng_state is not None:
        restore_rng_state(rng_state)
    else:
        seed_everything(seed)
    if continuation_loaded is not None:
        checkpoint = _save_checkpoint(backend, root,
            f"checkpoint-{counts['updated']:06d}-continuation-attempt-{counts['attempted']:08d}",
            steps_path, state(), optimizer)
    elif checkpoint is None:
        checkpoint = _save_checkpoint(backend, root, "checkpoint-000000", steps_path, state(), optimizer)
    routing_windows = None
    if plan.get("routing_windows"):
        from .routing_windows import RoutingWindowRecorder
        routing_windows = RoutingWindowRecorder(root, start_attempt=routing_window_start, window_size=routing_window_size)
        routing_windows.rebuild(json.loads(line) for line in history.splitlines())
    metrics = TrainingMetrics(root, tensorboard=tensorboard)
    for line in history.splitlines():
        item = json.loads(line)
        metrics.record(item, record_index=item["record_index"])
    if callable(getattr(feedback_fn, "set_stage_callback", None)):
        feedback_fn.set_stage_callback(lambda stage: status(stage))
    cuda_devices = sorted({p.device.index for p in backend.model.parameters() if p.is_cuda})

    def objectives(record, ids, units, branch=None):
        if positive_objective == "reference_kl" or branch == "retention":
            nll, token_kl = backend.token_nll_and_reference_kl(record, ids, image_root=image_root)
            return masked_objectives(nll, units, positive_token_loss=token_kl)
        return masked_objectives(backend.token_nll(record, ids, image_root=image_root), units)

    def retention_objectives(record, ids, units):
        nll, token_kl = backend.token_nll_and_reference_kl(record, ids, image_root=image_root)
        positive_nll, negative_nll, stats = masked_objectives(nll, units)
        positive_kl, _, _ = masked_objectives(nll, units, positive_token_loss=token_kl)
        if negative_nll is not None:
            raise ValueError("A retention answer cannot contain aligned negative tokens")
        return positive_nll, positive_kl, stats

    def apply_update(row, feedback, ids, units, branch, *, proposal_only=False):
        if nll_protected_retention and branch == "retention":
            pos, kl, stats = retention_objectives(feedback, ids, units)
            row["objectives"] = stats
            cap = max_update_norm * retention_kl_coefficient
            row["effective_max_update_norm"] = cap
            row.update(retention_step(backend.model, pos, kl, optimizer=optimizer, lr=lr,
                kl_coefficient=retention_kl_coefficient, max_update_norm=cap))
            del pos, kl
            audit_update(row, feedback, ids, units, branch)
            return
        pos, neg, stats = objectives(feedback, ids, units, branch)
        row["objectives"] = stats
        coefficient = retention_kl_coefficient if branch == "retention" else 1.0
        cap = max_update_norm * coefficient
        raw_kl = float(pos.detach()) if pos is not None and branch == "retention" else None
        if branch == "retention":
            if neg is not None:
                raise ValueError("A retention answer cannot contain aligned negative tokens")
            row.update(retention_kl_coefficient=float(coefficient), positive_reference_kl=raw_kl)
            pos = coefficient * pos if pos is not None else None
        if routed:
            row["effective_max_update_norm"] = cap
        if proposal_only:
            proposal = response_direction(backend.model, pos, neg,
                mode="modulated", alpha=alpha, beta=beta)
            row.update(proposal.stats)
            return proposal
        options = {"optimizer": optimizer} if optimizer is not None else {}
        row.update(response_step(backend.model, pos, neg,
            mode=correction_mode if branch == "correction" else "modulated",
            lr=lr, alpha=alpha, beta=beta, max_update_norm=cap, **options))
        if positive_objective == "reference_kl":
            row["positive_reference_kl"] = row["positive_loss"]
        del pos, neg
        audit_update(row, feedback, ids, units, branch)

    def audit_update(row, feedback, ids, units, branch, *, suffix="after"):
        if audit_loss_change and not row["skipped"]:
            if nll_protected_retention and branch == "retention":
                with torch.enable_grad():
                    p_after, kl_after, _ = retention_objectives(feedback, ids, units)
                row["positive_loss_" + suffix] = float(p_after.detach())
                row["positive_reference_kl_" + suffix] = float(kl_after.detach())
                row["weighted_reference_kl_" + suffix] = retention_kl_coefficient * float(kl_after.detach())
                row["negative_loss_" + suffix] = None
                row["audit_forward_mode"] = "grad_enabled_before_and_after"
                return
            coefficient = retention_kl_coefficient if branch == "retention" else 1.0
            with (torch.enable_grad() if optimizer is not None else torch.no_grad()):
                p_after, n_after, _ = objectives(feedback, ids, units, branch)
            positive_after = float(p_after.detach()) if p_after is not None else None
            row["positive_loss_" + suffix] = coefficient * positive_after if positive_after is not None else None
            row["negative_loss_" + suffix] = float(n_after.detach()) if n_after is not None else None
            if positive_objective == "reference_kl" or branch == "retention":
                row["positive_reference_kl_" + suffix] = positive_after
            if optimizer is not None:
                row["audit_forward_mode"] = "grad_enabled_before_and_after"
            del p_after, n_after

    def commit_batch(ready, *, protect_mean_positive=False):
        caps = [row["effective_max_update_norm"] for row, _, _, _, proposal in ready
                if proposal.direction is not None]
        if not caps:
            return False
        cap = max(caps)
        result = commit_response_batch(backend.model, [entry[-1] for entry in ready],
            optimizer=optimizer, lr=lr, max_update_norm=cap, protect_mean_positive=protect_mean_positive)
        for index, (row, feedback, ids, units, proposal) in enumerate(ready):
            if proposal.direction is None:
                continue
            row.update(skipped=result["skipped"], reason=result["reason"],
                       actual_update_norm=result["actual_update_norm"], effective_max_update_norm=cap)
            if not result["skipped"]:
                row.update(result["sample_audits"][index])
                if protect_mean_positive:
                    row.update(retention_mean_actual_positive_dot=result["actual_positive_dot"],
                               retention_mean_guard_satisfied=result["positive_guard_satisfied"])
                audit_update(row, feedback, ids, units, row["update_branch"])
        return not result["skipped"]

    def apply_split_routed_batch(ready, actor_step):
        step = actor_step
        corrections, retention = [], []
        for entry in ready:
            row = entry[0]
            if row["update_branch"] == "retention":
                retention.append(entry)
                continue
            apply_update(*entry, "correction")
            if not row["skipped"]:
                step += 1
                row["routed_optimizer_step"] = step
                corrections.append(entry)

        # Recompute KL at the model left by the last correction substep. Only
        # same-route proposals are combined, and their graphs are freed per row.
        proposals = [(*entry, apply_update(*entry, "retention", proposal_only=True))
                     for entry in retention]
        if commit_batch(proposals, protect_mean_positive=True):
            step += 1
            for row, _, _, _ in retention:
                if not row["skipped"]:
                    row["routed_optimizer_step"] = step
            # The last correction was audited at precisely the pre-KL state.
            if corrections and audit_loss_change:
                last_correction = corrections[-1][0]
                for label in ("positive", "negative"):
                    last_correction[label + "_loss_before_retention"] = last_correction[label + "_loss_after"]

        if audit_loss_change:
            for row, feedback, ids, units in corrections:
                if row["routed_optimizer_step"] == step:
                    for label in ("positive", "negative"):
                        row[label + "_loss_after_batch"] = row[label + "_loss_after"]
                else:
                    audit_update(row, feedback, ids, units, "correction", suffix="after_batch")
        return step - actor_step

    def apply_per_sample_batch(ready, actor_step):
        step = actor_step
        for row, feedback, ids, units in ready:
            apply_update(row, feedback, ids, units, row["update_branch"])
            if not row["skipped"]:
                step += 1
                row["routed_optimizer_step"] = step
        if audit_loss_change:
            for row, feedback, ids, units in ready:
                if row["skipped"]:
                    continue
                if row["routed_optimizer_step"] == step:
                    for key in ("positive_loss", "negative_loss", "positive_reference_kl", "weighted_reference_kl"):
                        if key + "_after" in row:
                            row[key + "_after_batch"] = row[key + "_after"]
                else:
                    audit_update(row, feedback, ids, units, row["update_branch"], suffix="after_batch")
        return step - actor_step

    cached_epoch, order = None, None
    try:
        with steps_path.open("a", encoding="utf-8", newline="\n") as log:
            while counts["attempted"] < max_attempts and (
                    budget_unit == "attempts" or counts["updated"] < max_updates):
                epoch, offset = divmod(counts["attempted"], len(records))
                if epoch != cached_epoch:
                    order, cached_epoch = image_order(len(records), seed, epoch), epoch
                first = counts["attempted"] + 1
                size = min(rollout_batch_size, len(records) - offset, max_attempts - counts["attempted"])
                if checkpoint_every_attempts is not None:
                    size = min(size, checkpoint_every_attempts - counts["attempted"] % checkpoint_every_attempts)
                indices = order[offset:offset + size]
                sources = [records[index] for index in indices]
                paths = [artifacts / f"attempt-{attempt:08d}.json" for attempt in range(first, first + size)]
                actor_step = counts["optimizer_steps"] if batched else counts["updated"]
                status("generation", attempt=first, epoch=epoch, record_index=indices[0],
                       record_id=sources[0]["id"], actor_update=actor_step)
                started = time.perf_counter()
                for device in cuda_devices:
                    torch.cuda.reset_peak_memory_stats(device)
                generation_options = dict(image_root=image_root, max_new_tokens=max_new_tokens,
                                          temperature=temperature, top_p=top_p)
                if batched:
                    generated_batch = backend.generate_batch(sources, **generation_options)
                else:
                    generated_batch = [backend.generate(sources[0], **generation_options)]
                if len(generated_batch) != size:
                    raise ValueError("Actor returned a different number of rollouts")
                generated_batch = [validate_record(row) for row in generated_batch]
                for j, (generated, source, path) in enumerate(zip(generated_batch, sources, paths)):
                    if any(generated[k] != source[k] for k in ("id", "image", "question")):
                        raise ValueError("Actor generation rewrote the image/prompt identity")
                    write_json(path, {"attempt": first + j, "actor_update": actor_step,
                                      "generated": generated, "stage": "generated"})
                generation_seconds = (time.perf_counter() - started) / size
                status("faithscore_feedback")
                feedback_started = time.perf_counter()
                if batched:
                    feedback_batch = feedback_fn.feedback_batch(generated_batch)
                else:
                    try:
                        feedback_batch = [feedback_fn(generated_batch[0])]
                    except RuntimeError as exc:
                        # Exhausted parser retries consume one attempt. Other
                        # API/verification failures remain fatal.
                        if budget_unit != "attempts" or str(exc) != "atomic decomposition failed after bounded retries":
                            raise
                        feedback_batch = [None]
                if len(feedback_batch) != size:
                    raise ValueError("Feedback returned a different number of rollouts")
                feedback_batch = [validate_record(row) if row is not None else None for row in feedback_batch]
                for generated, feedback in zip(generated_batch, feedback_batch):
                    if feedback is not None and any(feedback[k] != generated[k]
                            for k in ("id", "image", "question", "response", "response_ids")):
                        raise ValueError("Feedback changed the sampled response or token IDs")
                feedback_seconds = (time.perf_counter() - feedback_started) / size
                ready, rows = [], []
                for j, (index, source, path, generated, feedback) in enumerate(
                        zip(indices, sources, paths, generated_batch, feedback_batch)):
                    attempt = first + j
                    feedback_error = None
                    if feedback is None:
                        feedback_error = {"type": "RuntimeError", "message": "atomic decomposition failed after bounded retries"}
                        write_json(path, {"attempt": attempt, "actor_update": actor_step,
                                          "generated": generated, "stage": "feedback_failed", "error": feedback_error})
                    else:
                        write_json(path, {"attempt": attempt, "actor_update": actor_step,
                                          "feedback": feedback, "stage": "verified"})
                    if not batched or j == 0:
                        status("token_alignment_and_update")
                    labels = Counter(c["label"] for c in feedback["claims"]) if feedback is not None else Counter()
                    row = {"attempt": attempt, "epoch": epoch, "record_index": index,
                        "record_id": source["id"], "actor_update": actor_step, "lr": lr,
                        "positive_claims": labels["+"], "negative_claims": labels["-"],
                        "uncertain_claims": labels["?"], "generation_seconds": generation_seconds,
                        "feedback_seconds": feedback_seconds,
                        "response_words": len(generated["response"].split()),
                        "response_characters": len(generated["response"]),
                        "rejected_candidate_count": (len(feedback.get("metadata", {}).get("decomposition", {}).get("rejected") or [])
                                                      if feedback is not None else None),
                        "artifact": str(path.relative_to(root))}
                    if positive_objective == "reference_kl":
                        row["positive_objective"] = positive_objective
                    update_branch, route_reason = None, None
                    if routed:
                        update_branch, route_reason = (_answer_route(feedback, skip_fully_positive=skip_fully_positive) if feedback is not None
                                                      else ("skip", "feedback_failed"))
                        row.update(feedback_routing=feedback_routing, update_branch=update_branch,
                                   positive_objective="reference_kl" if update_branch == "retention" else "nll")
                        if nll_protected_retention and update_branch == "retention":
                            row["positive_objective"] = "nll_protected_kl"
                    if budget_unit == "attempts":
                        feedback_status = ("feedback_failed" if feedback_error is not None else
                            "no_verifiable_claims" if not feedback["claims"] else
                            "has_negative_claims" if labels["-"] else
                            "all_claims_supported" if labels["+"] == len(feedback["claims"]) else
                            "unresolved_without_negative")
                        row["feedback_status"] = feedback_status
                        feedback_status_counts[feedback_status] += 1
                    if feedback_error is not None:
                        row.update(skipped=True, reason="feedback_failed", feedback_error=feedback_error)
                    elif routed and update_branch == "skip":
                        row.update(skipped=True, reason=route_reason)
                    elif not routed and not labels["-"]:
                        row.update(skipped=True, reason="no_negative_claims")
                    else:
                        try:
                            ids, offsets = response_tokens(backend.tokenizer, feedback)
                        except ValueError as exc:
                            row.update(skipped=True, reason="unalignable_response", detail=str(exc))
                        else:
                            units, alignment = align_claims(feedback, offsets, allow_whole_claim_negative=True)
                            if sentence_correction and update_branch == "correction":
                                from .sentence_supervision import sentence_correction_units
                                units, alignment = sentence_correction_units(feedback, offsets, units, alignment)
                            row.update(units=units, alignment=alignment)
                            if update_branch == "retention" and any(alignment[key] for key in (
                                    "n_boundary_crossing_claims", "n_truncated_claims", "n_unresolved_claims")):
                                row.update(skipped=True, reason="unresolved_retention_alignment")
                            elif update_branch == "retention" and not any(
                                    u["label"] == "+" and u["weight"] > 0 and u["token_indices"] for u in units):
                                row.update(skipped=True, reason="no_aligned_positive_tokens")
                            elif update_branch != "retention" and not any(u["label"] == "-" and u["weight"] > 0 and u["token_indices"] for u in units):
                                row.update(skipped=True, reason="no_aligned_negative_tokens")
                            else:
                                entry = (row, feedback, ids, units)
                                if independent_updates:
                                    ready.append(entry)
                                elif batched:
                                    ready.append((*entry, apply_update(*entry, update_branch, proposal_only=True)))
                                else:
                                    apply_update(*entry, update_branch)
                    rows.append(row)
                if per_sample_routed:
                    step_advanced = apply_per_sample_batch(ready, actor_step)
                    counts["optimizer_steps"] += step_advanced
                elif split_routed:
                    step_advanced = apply_split_routed_batch(ready, actor_step)
                    counts["optimizer_steps"] += step_advanced
                elif batched:
                    step_advanced = commit_batch(ready)
                    counts["optimizer_steps"] += step_advanced
                else:
                    step_advanced = not rows[0]["skipped"]
                elapsed = (time.perf_counter() - started) / size
                for j, row in enumerate(rows):
                    counts["attempted"] += 1
                    counts["skipped" if row["skipped"] else "updated"] += 1
                    reasons[row["reason"]] += 1
                    row["global_step"] = counts["updated"]
                    if batched:
                        row.update(rollout_batch_first_attempt=first, rollout_batch_size=size,
                                   optimizer_step=counts["optimizer_steps"],
                                   optimizer_step_advanced=bool(step_advanced and j == size - 1))
                    if independent_updates:
                        row["optimizer_step_advanced_count"] = step_advanced if j == size - 1 else 0
                    if routed:
                        _record_routing(routing_counts, row)
                    row["elapsed_seconds"] = elapsed
                    if cuda_devices:
                        row["gpu_peak_allocated_bytes"] = sum(torch.cuda.max_memory_allocated(d) for d in cuda_devices)
                    _append(log, row)
                    if routing_windows is not None:
                        routing_windows.record(row)
                    metrics.record(row, record_index=row["record_index"])
                    if counts["attempted"] % log_every == 0:
                        from .training_diagnostics import named_training_scalars
                        progress = {"attempt": row["attempt"], "updated": counts["updated"],
                            "skipped": counts["skipped"], "reason": row["reason"],
                            "update_branch": row.get("update_branch"),
                            "losses": named_training_scalars(row),
                            "negative_claims": row["negative_claims"], "elapsed_seconds": elapsed}
                        if batched:
                            progress.update(optimizer_step=counts["optimizer_steps"],
                                            optimizer_step_advanced=row["optimizer_step_advanced"])
                        print(json.dumps(progress), flush=True)
                write_json(root / "training_metrics_summary.json", metrics.summary())
                status("batch_committed" if batched else "attempt_committed", attempt=counts["attempted"],
                       record_index=indices[-1], record_id=sources[-1]["id"])
                step = counts["optimizer_steps"] if batched else counts["updated"]
                update_checkpoint_due = step // checkpoint_every > actor_step // checkpoint_every
                attempt_checkpoint_due = (checkpoint_every_attempts is not None
                                          and counts["attempted"] % checkpoint_every_attempts == 0)
                if update_checkpoint_due or attempt_checkpoint_due:
                    status("checkpoint")
                    suffix = "" if update_checkpoint_due else f"-attempt-{counts['attempted']:08d}"
                    checkpoint = _save_checkpoint(backend, root, f"checkpoint-{step:06d}{suffix}",
                        steps_path, state(), optimizer)
        # Seal even when the finite attempt budget ends short of the target.
        latest = json.loads((checkpoint / "online_state.json").read_text(encoding="utf-8"))
        if latest["counts"] != dict(counts):
            step = counts["optimizer_steps"] if batched else counts["updated"]
            checkpoint = _save_checkpoint(backend, root,
                f"checkpoint-{step:06d}-attempt-{counts['attempted']:08d}", steps_path, state(), optimizer)
        complete = (counts["attempted"] >= max_attempts if budget_unit == "attempts"
                    else counts["updated"] >= max_updates)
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
