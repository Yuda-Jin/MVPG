"""Strict source-bound span parsing and released SpanCalib fusion behavior."""
import copy
import json

import pytest

from mvpg_run.claim_feedback import spancalib_verifier as verifier


def prediction(text="blue", label="mischaracterization", probability=.9):
    return {"text": text, "label": label, "prob": probability}


def test_valid_empty_is_clean_but_empty_output_is_invalid():
    assert verifier.parse_generative_output("[]", "A blue car.") == []
    for raw in ("", " ", "null", "{}", "No hallucination."):
        with pytest.raises(ValueError):
            verifier.parse_generative_output(raw, "A blue car.")


def test_transport_wrappers_do_not_parse_thinking_as_the_answer():
    raw = '<think>I considered [{"text":"bad"}].</think>\n```json\n[]\n```'
    assert verifier.parse_generative_output(raw, "A blue car.") == []
    for raw in ("<think>[]", "```json\n[]", "```json\n[]\n``` extra", "Some text []"):
        with pytest.raises(ValueError):
            verifier.parse_generative_output(raw, "A blue car.")
    with pytest.raises(ValueError, match="Truncated"):
        verifier.parse_generative_output("[]", "A blue car.", truncated=True)


def test_case_sensitive_source_quotes_repeated_and_overlapping_are_explicit():
    source = "blue cat and blue cat"
    raw = json.dumps([prediction(), prediction()])
    rows = verifier.parse_generative_output(raw, source)
    assert [(r["start"], r["end"]) for r in rows] == [(0, 4), (13, 17), (0, 4), (13, 17)]
    assert [r["prediction_index"] for r in rows] == [0, 0, 1, 1]
    assert all(r["occurrences"] == 2 for r in rows)
    assert all(source[r["start"]:r["end"]] == r["text"] for r in rows)
    overlap = verifier.parse_generative_output(json.dumps([prediction("aa")]), "aaa")
    assert [(r["start"], r["end"]) for r in overlap] == [(0, 2), (1, 3)]
    assert verifier.spans_to_char_probabilities(overlap, 3) == [.9, .9, .9]
    with pytest.raises(ValueError, match="absent"):
        verifier.parse_generative_output(json.dumps([prediction("Blue")]), source)


@pytest.mark.parametrize("row", [
    {"text": "blue", "label": "other", "prob": .9},
    {"text": "blue", "label": "ocr", "prob": .9},
    {"text": "blue", "label": "invention", "prob": True},
    {"text": "blue", "label": "invention", "prob": "0.9"},
    {"text": "blue", "label": "invention", "prob": float("nan")},
    {"text": "blue", "label": "invention", "prob": float("inf")},
    {"text": "blue", "label": "invention", "prob": -.1},
    {"text": "blue", "label": "invention", "prob": 1.1},
    {"text": "", "label": "invention", "prob": .9},
    {"text": " ", "label": "invention", "prob": .9},
    {"text": "blue", "label": "invention"},
    {"text": "blue", "label": "invention", "prob": .9, "start": 0},
    ["blue", "invention", .9],
])
def test_malformed_span_never_silently_becomes_clean(row):
    with pytest.raises(ValueError):
        verifier.parse_generative_output(json.dumps([row]), "blue car")


def test_character_expansion_rejects_nonfinite_or_out_of_bounds_scores():
    for row in ({"start": -1, "end": 2, "prob": .9},
                {"start": 0, "end": 4, "prob": .9},
                {"start": 0, "end": 2, "prob": float("nan")}):
        with pytest.raises(ValueError):
            verifier.spans_to_char_probabilities([row], 3)


def test_tagger_projection_matches_threshold_then_contiguous_mean_rounding():
    rows = verifier.reconstruct_tagger_spans([.6, .8, .4999], [1, 2, 4],
                                            [[0, 2], [2, 4], [5, 7]], "abcdefg")
    assert rows == [{"start": 0, "end": 4, "label": "invention", "prob": .7}]
    assert verifier.spans_to_char_probabilities(rows, 7) == [.7, .7, .7, .7, 0., 0., 0.]
    # Low-token values and raw token gradients must not leak into released fusion.
    rows = verifier.reconstruct_tagger_spans([.6666667], [3], [[1, 4]], "abcde")
    assert rows == [{"start": 1, "end": 4, "label": "OCR", "prob": .6667}]
    for probabilities, categories, offsets in [([float("nan")], [0], [[0, 1]]),
                                              ([.5], [9], [[0, 1]]),
                                              ([.5], [1], [[0, 9]]),
                                              ([.5], [], [[0, 1]])]:
        with pytest.raises(ValueError):
            verifier.reconstruct_tagger_spans(probabilities, categories, offsets, "abc")


def test_released_union_fusion_is_not_the_paper_weighted_equation():
    spans = [{"start": 1, "end": 3, "prob": .01}]
    actual = verifier.fuse_char_probabilities([.9, .1, .8, .7], spans, 4)
    assert actual == pytest.approx([.315, .45, .8, .245])
    assert verifier.contiguous_spans(actual) == [{"start": 1, "end": 3, "label": "invention", "prob": .625}]
    assert actual != pytest.approx([.55 * .9, .55 * .1 + .45, .55 * .8 + .45, .55 * .7])


def test_default_binary_union_equals_positive_probability_generative_locations():
    probabilities = [0., .15, .5, .75, 1., .6]
    spans = [{"start": 1, "end": 3, "prob": .9}, {"start": 4, "end": 6, "prob": 0.}]
    fused = verifier.fuse_char_probabilities(probabilities, spans, len(probabilities))
    assert [p >= .4 for p in fused] == [False, True, True, False, False, False]
    # A confident tagger alone is suppressed by the released-code default.
    assert not verifier.contiguous_spans(verifier.fuse_char_probabilities([1., 1.], [], 2))


class FakeGenerator:
    def __init__(self, raw, *, truncated=False):
        self.raw, self.truncated, self.calls = raw, truncated, []

    def __call__(self, path, question, response):
        self.calls.append((path, question, response))
        return {"raw_answer": self.raw, "truncated": self.truncated, "generated_tokens": 3}


class FakeTagger:
    def __init__(self):
        self.calls = []

    def __call__(self, path, question, response):
        self.calls.append((path, question, response))
        return {"char_probabilities": [.9] * len(response), "spans": []}


@pytest.mark.parametrize("raw,truncated", [("not json", False), ("[]", True),
                                          ('[{"text":"missing","label":"invention","prob":.9}]', False)])
def test_full_adapter_abstains_on_invalid_generation_instead_of_using_tagger_alone(raw, truncated):
    generator, tagger = FakeGenerator(raw, truncated=truncated), FakeTagger()
    model = verifier.SpanCalibVerifier(generator=generator, tagger=tagger)
    row = model("image.jpg", "Describe.", "blue car")
    assert row["label"] is None and row["error"]
    assert row["fused_char_probabilities"] is None and row["fused_spans"] is None
    assert generator.calls == tagger.calls == [("image.jpg", "Describe.", "blue car")]


def test_adapter_preserves_raw_response_and_full_source_binding_without_labels():
    raw = json.dumps([prediction()])
    generator, tagger = FakeGenerator(raw), FakeTagger()
    model = verifier.SpanCalibVerifier(generator=generator, tagger=tagger)
    row = model("image.jpg", "Describe.", "blue car")
    assert row["label"] == "unsupported" and row["error"] is None
    assert row["raw_answer"] == raw
    assert row["generator"]["spans"][0]["text"] == "blue"
    assert row["fused_spans"][0]["start"] == 0 and row["fused_spans"][0]["end"] == 4
    assert generator.calls == [("image.jpg", "Describe.", "blue car")]
    clean = verifier.SpanCalibVerifier(generator=FakeGenerator("[]"), tagger=FakeTagger())
    assert clean("image.jpg", "Describe.", "blue car")["label"] == "supported"


def test_prompts_keep_question_and_response_distinct_and_contain_no_reference_field():
    prompt = verifier.build_user_prompt("What color?", "The car is blue.")
    assert "IMAGE QUESTION: What color?\n\nRESPONSE TO CHECK: The car is blue." in prompt
    assert "gold" not in prompt and "judge_label" not in prompt
    with pytest.raises(ValueError):
        verifier.build_user_prompt("Describe.", " ")


def test_network_builds_from_configs_without_fetching_backbone_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    text, vision = tmp_path / "text", tmp_path / "vision"
    transformers.XLMRobertaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=32).save_pretrained(text)
    transformers.SiglipVisionConfig(hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, image_size=16, patch_size=8).save_pretrained(vision)
    def forbidden(*a, **kw):
        raise AssertionError("Pretrained backbone weights must not be downloaded")
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", forbidden)
    monkeypatch.setattr(transformers.SiglipVisionModel, "from_pretrained", forbidden)
    network = verifier._network(str(text), str(vision)).eval()
    result = network(torch.tensor([[1, 4, 5, 2]]), torch.ones(1, 4, dtype=torch.long), torch.zeros(1, 3, 16, 16))
    assert result["pred_probs"].shape == (1, 4)
    assert result["span_logits"].shape == (1, 4) and result["cat_logits"].shape == (1, 4, 5)
    assert "vision_fusion.cross_attn.in_proj_weight" in network.state_dict()
    assert "head.prob_calibrator.3.weight" in network.state_dict()
    assert torch.isfinite(result["pred_probs"]).all()
