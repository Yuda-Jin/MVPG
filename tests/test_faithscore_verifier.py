"""FaithScore baseline invalid output handling and original image processing."""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mvpg_run.claim_feedback.faithscore_verifier import FaithScoreVerifier, STATEMENT_TEMPLATE, parse_answer


@pytest.mark.parametrize("raw,label", [("Yes", "supported"), (" yes. ", "supported"),
    ("No, the object is absent.", "unsupported"), ("NO", "unsupported")])
def test_explicit_first_yes_no_answer(raw, label):
    assert parse_answer(raw)["label"] == label


@pytest.mark.parametrize("raw", ["", "maybe", "I cannot determine.", "The answer is yes.",
    "Yes and no", "No or yes", "Yes/no", "not yes"])
def test_invalid_or_ambiguous_output_is_not_a_strict_negative(raw):
    result = parse_answer(raw)
    assert result["label"] is None and result["error"]
    assert result["paper_legacy_label"] in ("supported", "unsupported")


def test_truncated_yes_and_legacy_substring_disagreement_are_explicit():
    result = parse_answer("Yes", truncated=True)
    assert result["label"] is None and result["paper_legacy_label"] == "supported"
    result = parse_answer("No, yesterday is not a visible object.")
    assert result["label"] == "unsupported" and result["paper_legacy_label"] == "supported"


def fake_verifier(*, bad_prefix=False, eos=True):
    verifier = object.__new__(FaithScoreVerifier)
    verifier.torch, verifier.device, verifier.dtype = torch, "cpu", torch.float32
    verifier.max_new_tokens, verifier.model_name = 32, "frozen-base"
    seen = []
    def preprocess(image, **kw):
        seen.append(image.size)
        return {"pixel_values": torch.zeros(1, 3, 4, 4)}
    def generate(**kw):
        ids = kw["input_ids"].clone()
        if bad_prefix:
            ids[0, 0] = 999
        suffix = torch.tensor([[89, 101, 115] + ([2] if eos else [])])
        return torch.cat([ids, suffix], 1)
    def decode(ids, **kw):
        assert kw == {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        return "".join(chr(i) for i in ids if i != 2)
    verifier.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0, decode=decode)
    verifier.query_ids = lambda statement: torch.tensor([1, 3, 9])
    verifier.image_processor = SimpleNamespace(preprocess=preprocess)
    verifier.model = SimpleNamespace(config=SimpleNamespace(), generate=generate)
    return verifier, seen


def test_original_non_square_image_is_not_padded_and_source_prefix_checked(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (20, 10)).save(path)
    verifier, seen = fake_verifier()
    result = verifier(path, "Describe.", "A blue car.")
    assert seen == [(20, 10)]
    assert result["label"] == "supported" and result["raw_answer"] == "Yes"
    assert result["response_ids"] == [89, 101, 115, 2]
    assert STATEMENT_TEMPLATE.format(claim="A blue car.").startswith("Statement: A blue car.")
    verifier, _ = fake_verifier(bad_prefix=True)
    with pytest.raises(ValueError, match="prefix"):
        verifier(path, "Describe.", "A blue car.")


def test_no_eos_is_an_abstention_instead_of_using_partial_answer(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (20, 10)).save(path)
    verifier, _ = fake_verifier(eos=False)
    result = verifier(path, "Describe.", "A blue car.")
    assert result["label"] is None and result["error"] == "truncated"
