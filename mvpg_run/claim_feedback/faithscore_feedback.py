"""Adapt frozen FaithScore fact judgments to source-preserving training records.

FaithScore verifies an entire atomic claim. It does not identify the particular
word that made a claim false. Negative feedback here therefore has *whole claim
source anchor* scope: no precise ``error_spans`` are invented. Callers must opt
in to ``align_claims(..., allow_whole_claim_negative=True)``; that existing
aligner removes tokens shared by positive and negative claims before training.

This module does not decompose responses, train a verifier, guess source spans,
or use a sequence-level score as a token-level target. Binary yes/no labels are
fallible pseudo-labels, not calibrated confidence values or ground truth.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

from .data import validate_record
from .faithscore_verifier import PROTOCOL as VERIFIER_PROTOCOL


PROTOCOL = "faithscore_source_anchored_claim_feedback_v1"
NEGATIVE_SCOPE = "whole_claim_source_anchor"
_UNRESOLVED = frozenset({"ambiguous", "unresolved", "failed", "unknown"})


def _weight(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return result


def _eligible(claim: Mapping[str, Any]) -> bool:
    return bool(
        claim["source_spans"]
        and not claim.get("ambiguous")
        and not claim.get("ambiguous_binding")
        and claim.get("alignment_status") not in _UNRESOLVED
        and claim.get("alignment_confidence", 1.0) > 0
    )


def _checked_prediction(raw: Any, claim: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("FaithScore predictions must be objects")
    result = copy.deepcopy(dict(raw))
    for key in ("claim_id", "id"):
        if key in result and result[key] != claim["id"]:
            raise ValueError("FaithScore prediction claim ID differs from source claim")
    for key in ("claim_text", "text"):
        if key in result and result[key] != claim["text"]:
            raise ValueError("FaithScore prediction text differs from source claim")
    if "label" not in result or result["label"] not in ("supported", "unsupported", None):
        raise ValueError("FaithScore label must be supported, unsupported, or null")
    if "protocol" in result and result["protocol"] != VERIFIER_PROTOCOL["name"]:
        raise ValueError("Prediction is not from the configured FaithScore verifier protocol")
    if "truncated" in result and not isinstance(result["truncated"], bool):
        raise ValueError("FaithScore truncated flag must be boolean")
    # A cached label must never override evidence that its generation failed.
    if result.get("truncated") or result.get("error"):
        result["label"] = None
    result["claim_id"] = claim["id"]
    result["claim_text"] = claim["text"]
    return result


def apply_faithscore_feedback(
    record: Mapping[str, Any],
    predictions: Mapping[str, Mapping[str, Any]],
    *,
    positive_weight: float = 1.0,
    negative_weight: float = 1.0,
) -> dict[str, Any]:
    """Attach complete, explicitly ID-keyed fact judgments to a response.

    ``record`` uses :func:`data.validate_record`'s schema. Each eligible claim
    needs a prediction under its exact ID. A prediction is the result returned
    by ``FaithScoreVerifier(image, question, claim_text)``. Extra/missing IDs and
    mismatched claim text fail before any feedback can be used. Unaligned claims
    remain unresolved, even if a caller supplied a yes/no prediction for them.

    Original inputs are never mutated, and stale labels/error spans are cleared.
    ``has_accepted_negative`` describes labels before token alignment; callers
    must additionally skip if alignment leaves no usable negative tokens.
    """
    positive_weight = _weight(positive_weight, "positive_weight")
    negative_weight = _weight(negative_weight, "negative_weight")
    if not isinstance(predictions, Mapping):
        raise ValueError("FaithScore predictions must map exact claim IDs to outputs")
    out = validate_record(record)
    claims = out["claims"]
    by_id = {claim["id"]: claim for claim in claims}
    if any(not isinstance(key, str) or key not in by_id for key in predictions):
        raise ValueError("FaithScore predictions contain unknown claim IDs")
    eligible = {claim["id"] for claim in claims if _eligible(claim)}
    if eligible - predictions.keys():
        raise ValueError("FaithScore predictions are missing eligible claim IDs")
    checked = {
        cid: _checked_prediction(prediction, by_id[cid])
        for cid, prediction in predictions.items()
    }
    counts = {"supported": 0, "unsupported": 0, "unresolved": 0,
              "source_alignment_unresolved": 0}
    for claim in claims:
        cid = claim["id"]
        claim.update(label="?", weight=0.0, support_score=None,
                     feedback_protocol=PROTOCOL)
        # This run's verifier supplies no word-level diagnosis. Even stale
        # previously hand/AI-produced error spans must not masquerade as one.
        claim.pop("error_spans", None)
        claim.pop("negative_scope", None)
        claim.pop("faithscore_prediction", None)
        prediction = checked.get(cid)
        if prediction is not None:
            claim["faithscore_prediction"] = prediction
        if cid not in eligible:
            claim["feedback_reason"] = "source_alignment_unresolved"
            counts["source_alignment_unresolved"] += 1
            counts["unresolved"] += 1
            continue
        label = prediction["label"]
        if label is None:
            claim["feedback_reason"] = "faithscore_verifier_abstained"
            counts["unresolved"] += 1
        elif label == "supported":
            claim.update(label="+", weight=positive_weight,
                         feedback_reason="faithscore_supported_claim")
            counts["supported"] += 1
        else:
            claim.update(label="-", weight=negative_weight,
                         feedback_reason="faithscore_unsupported_whole_claim",
                         negative_scope=NEGATIVE_SCOPE)
            counts["unsupported"] += 1
    has_negative = any(c["label"] == "-" and c["weight"] > 0 for c in claims)
    all_supported = bool(claims) and all(c["label"] == "+" for c in claims)
    feedback = {
        "protocol": PROTOCOL,
        "verifier_protocol": VERIFIER_PROTOCOL["name"],
        "negative_scope": NEGATIVE_SCOPE,
        "allow_whole_claim_negative": True,
        "precise_error_spans_available": False,
        "labels_are_pseudo_labels": True,
        "weights_are_not_calibrated_probabilities": True,
        "positive_weight": positive_weight,
        "negative_weight": negative_weight,
        "counts": counts,
        "has_accepted_negative": has_negative,
        "all_claims_supported": all_supported,
        "skip_reason": None if has_negative else (
            "all_claims_supported" if all_supported else "no_accepted_negative_claim"),
    }
    out.setdefault("metadata", {})["faithscore_feedback"] = feedback
    return validate_record(out)


def verify_record(
    record: Mapping[str, Any],
    verifier,
    *,
    image_root: str | Path = ".",
    positive_weight: float = 1.0,
    negative_weight: float = 1.0,
) -> dict[str, Any]:
    """Verify every source-aligned claim with one frozen verifier instance.

    Only the image, question and standalone fact text enter the callable. Old
    judgments, model outputs for other claims and labels are never supplied.
    The verifier owns image decoding; infrastructure failures propagate so the
    caller can journal/retry rather than cache a false negative or clean label.
    No image is opened when a record contains no eligible claims.
    """
    item = validate_record(record)
    positive_weight = _weight(positive_weight, "positive_weight")
    negative_weight = _weight(negative_weight, "negative_weight")
    path = Path(item["image"])
    if not path.is_absolute():
        path = Path(image_root) / path
    predictions = {}
    for claim in item["claims"]:
        if _eligible(claim):
            predictions[claim["id"]] = verifier(str(path), item["question"], claim["text"])
    return apply_faithscore_feedback(
        item, predictions, positive_weight=positive_weight,
        negative_weight=negative_weight,
    )


def verify_records(records, verifier, *, batch_size, image_root=".",
                   positive_weight=1.0, negative_weight=1.0):
    """Batch the eligible image/claim pairs and restore their per-answer order."""
    items = [validate_record(record) if record is not None else None for record in records]
    queries, locations = [], []
    predictions = [{} for _ in items]
    for index, item in enumerate(items):
        if item is None:
            continue
        path = Path(item["image"])
        if not path.is_absolute():
            path = Path(image_root) / path
        for claim in item["claims"]:
            if _eligible(claim):
                queries.append((str(path), item["question"], claim["text"]))
                locations.append((index, claim["id"]))
    if queries:
        if batch_size == 1:
            results = [verifier(*query) for query in queries]
        else:
            results = list(verifier.verify_batch(queries, batch_size=batch_size))
        if len(results) != len(locations):
            raise ValueError("FaithScore batch did not return one verdict per query")
        for (index, claim_id), result in zip(locations, results):
            predictions[index][claim_id] = result
    return [None if item is None else apply_faithscore_feedback(
        item, verdicts, positive_weight=positive_weight, negative_weight=negative_weight)
        for item, verdicts in zip(items, predictions)]
