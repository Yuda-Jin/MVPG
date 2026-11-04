import json

import pytest

from mvpg_run.claim_feedback.faithscore_runtime import parse_facts, source_sentences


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
