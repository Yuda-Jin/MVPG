"""FaithScore feedback integration must not fabricate localization or truth."""
import copy
import math

import pytest

from mvpg_run.claim_feedback.data import align_claims
from mvpg_run.claim_feedback.faithscore_feedback import (
    NEGATIVE_SCOPE,
    apply_faithscore_feedback,
    verify_record,
)
from mvpg_run.claim_feedback.faithscore_verifier import PROTOCOL


def record():
    return {
        "id": "image-1", "image": "one.jpg", "question": "Describe the image.",
        "response": "A red dog sits.", "response_ids": list(range(15)),
        "claims": [
            {"id": "exists", "text": "A dog is visible.", "kind": "existence",
             "source_spans": [[6, 9]], "label": "?", "weight": 0.0},
            {"id": "color", "text": "The dog is red.", "kind": "attribute",
             "source_spans": [[2, 9]], "label": "?", "weight": 0.0},
            {"id": "action", "text": "The dog sits.", "kind": "relation",
             "source_spans": [[6, 9], [10, 14]], "label": "?", "weight": 0.0},
        ],
    }


def predictions():
    return {
        "exists": {"label": "supported", "raw_answer": "Yes"},
        "color": {"label": "unsupported", "raw_answer": "No"},
        "action": {"label": "supported", "raw_answer": "Yes"},
    }


def test_weak_negative_uses_claim_anchor_without_fabricated_error_span():
    original = record()
    original["claims"][1]["error_spans"] = [[2, 5]]
    snapshot, labels = copy.deepcopy(original), predictions()
    result = apply_faithscore_feedback(original, labels)
    negative = result["claims"][1]
    assert negative["label"] == "-"
    assert negative["negative_scope"] == NEGATIVE_SCOPE
    assert "error_spans" not in negative
    assert negative["source_spans"] == [[2, 9]]
    assert result["response_ids"] == original["response_ids"]
    assert original == snapshot
    assert "claim_text" not in labels["color"]
    audit = result["metadata"]["faithscore_feedback"]
    assert audit["has_accepted_negative"]
    assert audit["precise_error_spans_available"] is False
    assert audit["counts"] == {"supported": 2, "unsupported": 1, "unresolved": 0,
                               "source_alignment_unresolved": 0}


def test_existing_aligner_requires_explicit_whole_claim_opt_in_and_protects_shared_tokens():
    item = apply_faithscore_feedback(record(), predictions())
    offsets = [[i, i + 1] for i in range(len(item["response"]))]
    conservative, _ = align_claims(item, offsets)
    assert all(unit["label"] == "+" for unit in conservative)
    units, stats = align_claims(item, offsets, allow_whole_claim_negative=True)
    negative_indices = {i for unit in units if unit["label"] == "-"
                        for i in unit["token_indices"]}
    assert negative_indices == {2, 3, 4}  # "red", dog tokens overlap support.
    assert stats["n_conflict_tokens"] == 3
    assert stats["n_negative_tokens"] == 3


@pytest.mark.parametrize("failure", [{"truncated": True}, {"error": "invalid_answer"}])
def test_failed_generation_cannot_reuse_a_cached_yes_or_no_label(failure):
    labels = predictions()
    labels["color"].update(failure)
    item = apply_faithscore_feedback(record(), labels)
    assert item["claims"][1]["label"] == "?"
    assert item["claims"][1]["weight"] == 0
    assert not item["metadata"]["faithscore_feedback"]["has_accepted_negative"]


def test_all_supported_and_no_usable_negative_have_distinct_skip_reasons():
    labels = {cid: {"label": "supported"} for cid in predictions()}
    item = apply_faithscore_feedback(record(), labels)
    audit = item["metadata"]["faithscore_feedback"]
    assert audit["all_claims_supported"]
    assert audit["skip_reason"] == "all_claims_supported"
    labels["action"]["label"] = None
    item = apply_faithscore_feedback(record(), labels)
    assert item["metadata"]["faithscore_feedback"]["skip_reason"] == "no_accepted_negative_claim"


def test_uncertain_and_unaligned_claims_never_become_positive():
    item = record()
    item["claims"][1]["alignment_status"] = "ambiguous"
    item["claims"][1]["error_spans"] = [[2, 5]]
    labels = predictions()
    labels["action"]["label"] = None
    item = apply_faithscore_feedback(item, labels)
    assert [claim["label"] for claim in item["claims"]] == ["+", "?", "?"]
    assert "error_spans" not in item["claims"][1]
    assert item["claims"][1]["faithscore_prediction"]["label"] == "unsupported"


@pytest.mark.parametrize("mutate", [
    lambda p: p.pop("color"),
    lambda p: p.update(other={"label": "supported"}),
    lambda p: p["color"].update(claim_id="other"),
    lambda p: p["color"].update(claim_text="A cat exists."),
    lambda p: p["color"].update(label="false"),
    lambda p: p["color"].update(protocol="spancalib"),
    lambda p: p["color"].update(truncated="false"),
])
def test_mismatched_or_incomplete_predictions_fail_before_training(mutate):
    labels = predictions()
    mutate(labels)
    with pytest.raises(ValueError):
        apply_faithscore_feedback(record(), labels)


@pytest.mark.parametrize("weight", [True, -0.1, 1.1, math.nan, math.inf, "1"])
def test_weights_must_be_explicit_valid_scalars(weight):
    with pytest.raises(ValueError):
        apply_faithscore_feedback(record(), predictions(), negative_weight=weight)


def test_verifier_only_sees_image_question_and_fact_not_old_labels(tmp_path):
    source = record()
    source["claims"][1]["alignment_confidence"] = 0
    calls = []

    def verifier(image, question, text):
        calls.append((image, question, text))
        return {"label": "supported", "protocol": PROTOCOL["name"],
                "model_name": "frozen-13b", "raw_answer": "Yes"}

    result = verify_record(source, verifier, image_root=tmp_path)
    assert calls == [(str(tmp_path / "one.jpg"), source["question"], source["claims"][0]["text"]),
                     (str(tmp_path / "one.jpg"), source["question"], source["claims"][2]["text"])]
    assert result["claims"][1]["label"] == "?"
    assert result["claims"][0]["faithscore_prediction"]["model_name"] == "frozen-13b"


def test_empty_record_does_not_call_verifier_or_require_an_image_file():
    source = record()
    source["claims"] = []
    def forbidden(*args):
        raise AssertionError("No claim should be queried")
    result = verify_record(source, forbidden)
    assert result["metadata"]["faithscore_feedback"]["skip_reason"] == "no_accepted_negative_claim"


def test_infrastructure_failure_propagates_and_never_creates_a_label():
    def broken(*args):
        raise OSError("Verifier unavailable")
    with pytest.raises(OSError, match="Verifier unavailable"):
        verify_record(record(), broken)


def test_zero_negative_weight_cannot_trigger_a_training_step():
    result = apply_faithscore_feedback(record(), predictions(), negative_weight=0)
    assert result["claims"][1]["label"] == "-"
    assert result["metadata"]["faithscore_feedback"]["has_accepted_negative"] is False
