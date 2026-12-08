import json

import pytest

from mvpg_run.claim_feedback.faithscore_runtime import (
    CANONICAL_DECOMPOSITION_PROMPT, decomposition_messages, parse_fact_batch, parse_facts, source_sentences,
)


def record(text):
    return {"id": "x", "image": "image.jpg", "question": "Describe.", "response": text,
            "response_ids": [1, 2], "claims": []}


def fact(text="The dog is black.", quote="black", sid=0, kind="attribute"):
    return {"text": text, "quotes": [quote], "sentence_id": sid, "kind": kind}


def parse(text, facts):
    return parse_facts(json.dumps({"facts": facts}), record(text))


def test_exact_quote_positions_and_original_ids_preserved():
    result = parse("A black dog runs. A white cat sits.", [fact(), fact("The cat is white.", "white", 1)])
    assert result["response_ids"] == [1, 2]
    assert [c["source_spans"] for c in result["claims"]] == [[[2, 7]], [[20, 25]]]
    assert all(c["label"] == "?" and "error_spans" not in c for c in result["claims"])


@pytest.mark.parametrize("quote", ["red", "dog", "black", "invented", ""])
def test_missing_repeated_or_partial_word_quotes_are_rejected(quote):
    result = parse("A hundred BLACK dog and another dog.", [fact(quote=quote)])
    assert result["claims"] == []
    assert result["metadata"]["decomposition"]["rejected"]


def test_repeated_quote_across_sentences_is_disambiguated():
    result = parse("A dog runs. A dog sits.", [fact("A dog sits.", "dog", 1, "existence")])
    assert result["claims"][0]["source_spans"] == [[14, 17]]


def test_duplicate_facts_are_not_double_weighted():
    result = parse("A black dog.", [fact(), fact()])
    assert len(result["claims"]) == 1


def test_empty_atomic_output_is_valid_and_malformed_schema_fails():
    assert parse("Nothing to verify.", [])["claims"] == []
    with pytest.raises(ValueError):
        parse_facts('{"facts":[],"supported":true}', record("A dog."))


def test_source_offsets_preserve_whitespace_and_unicode():
    text = "\n  A café.\nA dog!"
    rows = source_sentences(text)
    assert all(text[r["start"]:r["end"]] == r["text"] for r in rows)


def test_batched_responses_keep_local_sentence_ids_and_exact_anchors():
    records = [record("A black dog."), dict(record("A white cat."), id="y")]
    messages = decomposition_messages(records, CANONICAL_DECOMPOSITION_PROMPT)
    assert json.loads(messages[-1]["content"]) == {"responses": [
        {"id": 0, "sentences": [{"id": 0, "text": "A black dog."}]},
        {"id": 1, "sentences": [{"id": 0, "text": "A white cat."}]},
    ]}
    results = parse_fact_batch(json.dumps({"responses": [
        {"id": 1, "facts": [fact("The cat is white.", "white"), fact()]},
        {"id": 0, "facts": [fact()]},
    ]}), records, canonicalize_uncertainty=True)
    assert [r["id"] for r in results] == ["x", "y"]
    assert [r["claims"][0]["source_quotes"] for r in results] == [["black"], ["white"]]
    assert results[1]["metadata"]["decomposition"]["rejected"][0]["reason"] == "source quote missing or ambiguous"


@pytest.mark.parametrize("ids", [[0], [0, 0], [0, 2], [0, True]])
def test_batched_decomposition_rejects_missing_duplicate_and_unknown_ids(ids):
    result = json.dumps({"responses": [{"id": i, "facts": []} for i in ids]})
    with pytest.raises(ValueError, match="response ID"):
        parse_fact_batch(result, [record("A dog."), record("A cat.")])


@pytest.mark.parametrize("source,text", [
    ("A dog is not black.", "The dog is not black."),
    ("A dog is not black.", "The dog is black."),
    ("A dog appears black.", "The dog is black."),
    ("A black dog.", "The dog might be black."),
])
def test_negation_or_uncertainty_cannot_be_lost_in_short_anchor(source,text):
    result = parse(source,[fact(text)])
    assert not result["claims"]
    assert result["metadata"]["decomposition"]["rejected"][0]["reason"].startswith("negated_or_hedged")


def test_shared_verifier_injection_records_allocation_without_changing_protocol(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from mvpg_run.claim_feedback import faithscore_verifier
    from mvpg_run.claim_feedback.faithscore_runtime import make_feedback

    monkeypatch.setenv("GPT_MODEL", "fixture-decomposer")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    loaded = []

    def load_verifier(*args, **kwargs):
        loaded.append(kwargs)
        return SimpleNamespace(max_new_tokens=64)

    monkeypatch.setattr(faithscore_verifier, "FaithScoreVerifier", load_verifier)
    options = dict(env_file=None, decomposer_model=None, verifier_model="/fixture/13b",
                   verifier_device="cpu", precision="bf16", output_dir=str(tmp_path),
                   canonicalize_uncertainty=True)
    separate = make_feedback(SimpleNamespace(**options))
    shared = make_feedback(SimpleNamespace(**options, share_verifier_backbone=True),
                           verifier=separate.verifier)
    assert len(loaded) == 1
    assert shared.verifier is separate.verifier
    assert shared.decomposition_prompt == separate.decomposition_prompt
    shared_protocol = dict(shared.protocol)
    assert shared_protocol.pop("verifier_execution") == "shared_frozen_base_with_student_lora_disabled_v1"
    assert shared_protocol == separate.protocol
    with pytest.raises(ValueError, match="requires an injected"):
        make_feedback(SimpleNamespace(**options, share_verifier_backbone=True))
