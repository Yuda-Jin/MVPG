"""Exercise the main parser's exact source anchors and the ablation's expanded labels."""
import json
import re

import pytest

from mvpg_run.claim_feedback.data import align_claims
from mvpg_run.claim_feedback.faithscore_runtime import parse_facts
from mvpg_run.claim_feedback.sentence_supervision import sentence_correction_units


TEXT = "A blue tram is on the road. Passengers are visible inside."


def example(extra=(), labels=("-", "+", "+", "+")):
    quotes = [(0, "blue"), (0, "tram"), (0, "on the road"), (1, "Passengers")]
    facts = [dict(text=q, kind="attribute", sentence_id=s, quotes=[q]) for s, q in quotes]
    feedback = parse_facts(json.dumps(dict(facts=facts + list(extra))),
                           dict(id="x", image="tram.jpg", question="Describe.", response=TEXT))
    for claim, label in zip(feedback["claims"], labels):
        claim.update(label=label, weight=float(label != "?"))
    offsets = [m.span() for m in re.finditer(r"\w+|[^\w\s]", TEXT)] + [(0, 0)]
    anchors, stats = align_claims(feedback, offsets, allow_whole_claim_negative=True)
    units, diagnostic = sentence_correction_units(feedback, offsets, anchors, stats)
    return {u["label"]: [TEXT[slice(*offsets[i])] for i in u["token_indices"]] for u in units}, diagnostic


def test_mixed_sentence_covers_right_words_and_excludes_eos():
    labels, stats = example()
    assert labels == {"-": ["A", "blue", "tram", "is", "on", "the", "road", "."],
                      "+": ["Passengers", "are", "visible", "inside", "."]}
    assert stats["original_positive_tokens_now_negative"] == 4
    assert stats["original_negative_tokens"] == 1


@pytest.mark.parametrize("sid,has_positive", [(0, True), (1, False), (None, False)])
def test_rejected_candidate_only_blocks_a_possible_positive(sid, has_positive):
    labels, _ = example([dict(sentence_id=sid, kind="attribute", text="missing", quotes=["no quote"])])
    assert "-" in labels and ("+" in labels) == has_positive


def test_unresolved_and_absent_positive_claims():
    labels, _ = example(labels=("-", "+", "+", "?"))
    assert set(labels) == {"-"}
    labels, _ = example([dict(text="inside", kind="relation", sentence_id=1, quotes=["inside"])])
    assert set(labels) == {"-"}  # supported passenger and unresolved location


def test_fully_conflicting_negative_anchor_cannot_seed_a_sentence():
    labels, _ = example([dict(text="blue color", kind="attribute", sentence_id=0, quotes=["blue"])],
                        labels=("-", "+", "+", "+", "+"))
    assert set(labels) == {"+"}


def test_retention_update_matches_token_control_exactly(tmp_path):
    import torch
    from test_routing_ablation import BatchBackend, read_rows, run

    control, sentence = BatchBackend(), BatchBackend()
    all_supported = {"0", "1", "2", "3"}
    run(control, tmp_path / "control", all_supported)
    run(sentence, tmp_path / "sentence", all_supported, sentence_correction=True)
    assert torch.equal(control.model.weight, sentence.model.weight)
    for a, b in zip(read_rows(tmp_path / "control"), read_rows(tmp_path / "sentence")):
        assert a["update_branch"] == b["update_branch"] == "retention"
        assert a["units"] == b["units"] and a["actual_update_norm"] == b["actual_update_norm"]
