"""Canonical grounding must not exempt uncertain content or invent source words."""
import copy
import json
from types import SimpleNamespace

import pytest

from mvpg_run.claim_feedback.data import align_claims
from mvpg_run.claim_feedback.faithscore_feedback import verify_record
from mvpg_run.claim_feedback.faithscore_runtime import (
    CANONICAL_DECOMPOSITION_PROMPT,
    CANONICAL_PROTOCOL,
    DECOMPOSITION_PROMPT,
    PROTOCOL,
    FaithScoreOnlineFeedback,
    parse_facts,
)


def generated(text):
    return {"id": "x", "image": "image.jpg", "question": "Describe.",
            "response": text, "response_ids": list(text.encode()), "claims": []}


def fact(text, quote, *, kind="attribute", **extra):
    return {"text": text, "quotes": [quote], "kind": kind, "sentence_id": 0, **extra}


def parse(text, facts, **kwargs):
    return parse_facts(json.dumps({"facts": facts}), generated(text),
                       canonicalize_uncertainty=True, **kwargs)


@pytest.mark.parametrize("source", [
    "A dog is possibly black.", "A dog may be black.", "A dog looks like a black dog.",
    "A dog is potentially black.", "I think a dog is black.", "A dog appears black.",
])
def test_uncertain_source_can_supply_definite_grounding_candidate(source):
    record = parse(source, [fact("The dog is black.", "black")])
    assert len(record["claims"]) == 1
    claim = record["claims"][0]
    assert claim["text"] == "The dog is black."
    assert claim["source_spans"] == [[source.index("black"), source.index("black") + 5]]
    assert claim["canonicalization"]["source_sentence_uncertainty"]
    assert claim["canonicalization"]["original_source_sentence"] == source
    assert claim["canonicalization"]["source_was_certain"] is None
    assert record["metadata"]["decomposition"]["protocol"] == CANONICAL_PROTOCOL["name"]


def test_uncertain_same_sentence_does_not_remove_independent_existence_fact():
    record = parse("A dog is present, possibly playing with a ball.",
                   [fact("A dog is present.", "dog", kind="existence")])
    assert [c["text"] for c in record["claims"]] == ["A dog is present."]


@pytest.mark.parametrize("candidate", ["The dog might be black.", "The dog is maybe black.",
    "The dog is potentially black.", "I think the dog is black."])
def test_residual_uncertainty_is_not_misrepresented_as_a_definite_candidate(candidate):
    record = parse("A dog is possibly black.", [fact(candidate, "black")])
    assert not record["claims"]
    assert record["metadata"]["decomposition"]["rejected"][0]["reason"] == "canonical_candidate_still_contains_uncertainty"


def test_polarity_is_preserved_in_candidate_and_original_anchor():
    source = "The man may not be wearing a red hat."
    record = parse(source, [fact("The man is not wearing a red hat.", "not be wearing a red hat")])
    assert len(record["claims"]) == 1
    claim = record["claims"][0]
    assert claim["canonicalization"]["candidate_polarity"] == "negative"
    assert "not" in " ".join(source[a:b] for a, b in claim["source_spans"])
    assert claim["label"] == "?"  # grammatical negation is not a negative visual label


@pytest.mark.parametrize("candidate,quote", [
    ("A dog is present.", "dog"),
    ("No dog is present.", "dog"),
    ("A dog is present.", "no dog"),
])
def test_negated_source_cannot_target_the_positive_entity_by_dropping_polarity(candidate, quote):
    record = parse("There is no dog in the image.", [fact(candidate, quote, kind="existence")])
    assert not record["claims"]
    assert record["metadata"]["decomposition"]["rejected"]


def test_anchored_negative_must_exist_in_the_source_not_only_the_rewritten_text():
    record = parse("A dog is possibly black.", [fact("The dog is not black.", "black")])
    assert not record["claims"]


def test_negated_uncertainty_is_not_blindly_converted_into_factual_negation():
    record = parse("The animal is not likely a dog.",
                   [fact("The animal is not a dog.", "not likely a dog", kind="existence")])
    assert not record["claims"]
    assert record["metadata"]["decomposition"]["rejected"][0]["reason"] == "negated_uncertainty_scope_unresolved"


def test_ambiguous_alternatives_can_abstain_without_inventing_an_entity():
    record = parse("The animal could be a dog or cat.",
                   [fact("A dog is present.", "dog", kind="existence", ambiguous=True)])
    assert not record["claims"]
    assert record["metadata"]["decomposition"]["rejected"][0]["reason"] == "canonical_candidate_polarity_or_binding_unresolved"


def test_original_text_ids_quotes_and_metadata_are_preserved():
    source = generated("A dog is possibly black.")
    source["metadata"] = {"actor_update": 7}
    snapshot = copy.deepcopy(source)
    item = fact("The dog is black.", "possibly black")
    result = parse_facts(json.dumps({"facts": [item]}), source, canonicalize_uncertainty=True)
    assert source == snapshot
    assert result["response"] == source["response"] and result["response_ids"] == source["response_ids"]
    assert result["metadata"]["actor_update"] == 7
    claim = result["claims"][0]
    assert claim["source_quotes"] == ["possibly black"]
    content = "".join(source["response"][a:b] for a, b in claim["source_spans"]).strip()
    assert content == "black"


def test_supported_and_unsupported_candidates_reach_verifier_and_original_token_masks():
    text = "A dog is possibly black."
    record = parse(text, [fact("A dog is present.", "dog", kind="existence"),
                          fact("The dog is black.", "possibly black")])
    calls = []

    def verifier(image, question, candidate):
        calls.append(candidate)
        return {"label": "supported" if candidate == "A dog is present." else "unsupported"}

    labeled = verify_record(record, verifier)
    assert calls == ["A dog is present.", "The dog is black."]
    assert [c["label"] for c in labeled["claims"]] == ["+", "-"]
    units, stats = align_claims(labeled, [[i, i+1] for i in range(len(text))],
                               allow_whole_claim_negative=True)
    selected = {unit["label"]: {i for i in unit["token_indices"]} for unit in units}
    assert selected["+"] == set(range(text.index("dog"), text.index("dog")+3))
    assert selected["-"] == set(range(text.index("black"), text.index("black")+5))
    assert not (set(range(text.index("possibly"), text.index("possibly")+8)) & (selected["+"] | selected["-"]))
    assert stats["n_negative_tokens"] == 5


def test_quote_matching_is_not_weakened_by_canonicalization():
    record = parse("A dog is possibly black.", [fact("The dog is black.", "BLACK")])
    assert not record["claims"]
    assert record["metadata"]["decomposition"]["rejected"][0]["reason"] == "source quote missing or ambiguous"


def test_protocol_and_prompt_change_only_when_explicitly_requested(monkeypatch, tmp_path):
    from mvpg_run.claim_feedback import faithscore_verifier
    monkeypatch.setenv("GPT_MODEL", "fixture-decomposer")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(faithscore_verifier, "FaithScoreVerifier", lambda *a, **kw: SimpleNamespace(max_new_tokens=64))
    base = dict(env_file=None, decomposer_model=None, verifier_model="/fixture/13b",
                verifier_device="cpu", precision="bf16", output_dir=str(tmp_path))
    old = FaithScoreOnlineFeedback(SimpleNamespace(**base))
    new = FaithScoreOnlineFeedback(SimpleNamespace(**base, canonicalize_uncertainty=True))
    assert old.protocol["name"] == PROTOCOL["name"]
    assert old.decomposition_prompt == DECOMPOSITION_PROMPT
    assert new.protocol["name"] == CANONICAL_PROTOCOL["name"]
    assert new.decomposition_prompt == CANONICAL_DECOMPOSITION_PROMPT
