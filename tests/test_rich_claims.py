"""Source provenance and strict text-only rich-claim rewrite contracts."""
import copy

import pytest

from mvpg_run.claim_feedback.rich_claims import (
    REWRITE_PROMPT, rewrite_input, source_sentences, validate_rewrite,
)


def record(text="Two red cars are parked beside a tree. Three more cars are further away."):
    return {"id": "sample", "response": text,
            "disco_graph": {"triples": [["cars", "is", "2"], ["cars", "beside", "tree"]]}}


def fact(kind="count", text="Two cars are parked beside the tree.",
         query="two cars beside the tree", source_ids=None):
    return {"type": kind, "text": text, "query": query,
            "source_ids": source_ids or ["s1"]}


def test_sentence_slices_are_exact_in_original_coordinates():
    text = '  A red car is here.\n\n Three cars are further away!  A driver says "hello."\r\n'
    result = source_sentences(text)
    assert [s["id"] for s in result] == ["s1", "s2", "s3"]
    assert [s["text"] for s in result] == [
        "A red car is here.", "Three cars are further away!", 'A driver says "hello."',
    ]
    for sentence in result:
        assert text[sentence["start"]:sentence["end"]] == sentence["text"]


def test_sentence_splitter_keeps_common_abbreviations_and_decimals():
    assert [s["text"] for s in source_sentences("Dr. Lee holds a 2.5 cm ruler. Two people watch.")] == [
        "Dr. Lee holds a 2.5 cm ruler.", "Two people watch.",
    ]
    assert source_sentences(" \n ") == []


def test_rewrite_input_preserves_sources_and_fallible_graph_without_mutation():
    item = record("Each bird has a yellow tag attached to its leg.")
    item["disco_graph"]["triples"] = [["bird", "is", "yellow"]]
    before = copy.deepcopy(item)
    value = rewrite_input(item)
    assert value == {"sentences": [["s1", item["response"]]],
                     "graph_hints": [["bird", "is", "yellow"]]}
    assert "yellow tag" in value["sentences"][0][1]
    assert item == before
    value["graph_hints"][0][0] = "changed"
    assert item == before
    assert "Sentences override fallible graph hints" in REWRITE_PROMPT


def test_rich_attribute_count_relation_and_query_are_not_stripped_to_objects():
    item = record()
    payload = {"claims": [
        fact("attribute", "The two cars are red.", "two red cars"),
        fact(),
        fact("relation", "The cars are parked beside a tree.", "cars parked beside a tree"),
        fact("count", "Three more cars are further away.", "three additional cars further away", ["s2"]),
    ]}
    before = copy.deepcopy(payload)
    result = validate_rewrite(payload, item)
    assert payload == before
    assert [c["kind"] for c in result["claims"]] == ["attribute", "count", "relation", "count"]
    for original, normalized in zip(payload["claims"], result["claims"]):
        assert normalized["claim_text"] == original["text"]
        assert normalized["query_text"] == original["query"]
        assert "label" not in normalized and "source_spans" not in normalized
        for source in normalized["source_sentences"]:
            assert item["response"][source["start"]:source["end"]] == source["text"]
    assert result["claims"][-1]["source_ids"] == ["s2"]
    assert "more" in result["claims"][-1]["claim_text"]


def test_identifiers_stable_order_independent_and_source_sensitive():
    a, b = fact(), fact("attribute", "The cars are red.", "red cars")
    item = record()
    first = validate_rewrite({"claims": [a, b]}, item)["claims"]
    reordered = validate_rewrite({"claims": [b, a]}, item)["claims"]
    assert first[0] == reordered[1] and first[1] == reordered[0]
    other_id = validate_rewrite({"claims": [a]}, dict(item, id="another"))["claims"][0]
    assert first[0]["case_id"] != other_id["case_id"]
    other_text = validate_rewrite({"claims": [a]}, record(item["response"] + " A person stands nearby."))["claims"][0]
    assert first[0]["case_id"] != other_text["case_id"]
    other_query = validate_rewrite({"claims": [dict(a, query="two parked cars beside tree")]}, item)["claims"][0]
    assert first[0]["case_id"] != other_query["case_id"]


def test_source_reference_order_is_canonical_but_exact_text_preserved():
    result = validate_rewrite({"claims": [fact(source_ids=["s2", "s1"])]}, record())
    assert result["claims"][0]["source_ids"] == ["s1", "s2"]
    assert result["claims"][0]["source_sentences"] == result["source_sentences"]


@pytest.mark.parametrize("ids", [["s3"], ["s1", "s1"], [], "s1", [1]])
def test_unknown_missing_duplicate_or_non_string_source_ids_fail(ids):
    row = fact()
    row["source_ids"] = ids
    with pytest.raises(ValueError, match="source_ids"):
        validate_rewrite({"claims": [row]}, record())


@pytest.mark.parametrize("changes", [
    {"type": "color"}, {"type": []}, {"text": ""}, {"query": "  "},
    {"query": "word " * 26}, {"text": "word " * 61}, {"label": "supported"},
])
def test_bad_schema_or_overlong_fields_fail(changes):
    with pytest.raises(ValueError):
        validate_rewrite({"claims": [dict(fact(), **changes)]}, record())


def test_duplicate_propositions_fail_even_if_query_or_case_differs():
    a = fact()
    b = dict(a, text=a["text"].lower().rstrip("."), query="different query")
    with pytest.raises(ValueError, match="duplicate"):
        validate_rewrite({"claims": [a, b]}, record())


def test_no_visual_claims_is_a_valid_rewrite_without_inventing_any():
    assert validate_rewrite({"claims": []}, record("This suggests a sense of safety."))["claims"] == []


def test_extra_top_level_fields_and_non_lists_fail():
    for payload in [{"claims": [], "judge_label": "supported"}, {"claims": {}}, [], None]:
        with pytest.raises(ValueError):
            validate_rewrite(payload, record())


def test_structural_validation_does_not_claim_to_prove_source_entailment():
    # The model may still attach a source property to the wrong entity. Retaining
    # the source permits the separate semantic audit to find such a mistake.
    item = record("Each bird has a yellow tag.")
    normalized = validate_rewrite({"claims": [fact("attribute", "The bird is yellow.", "yellow bird")]}, item)
    assert normalized["claims"][0]["source_sentences"][0]["text"] == item["response"]
    assert "label" not in normalized["claims"][0]
