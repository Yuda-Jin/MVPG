"""The rich-phrase wrapper must fingerprint itself and leave v1 untouched."""
import copy

import pytest

from run import score_grounding_dino as dino
from run import score_rich_grounding_dino as rich


def test_wrapper_freezes_rich_text_contract_and_preserves_frozen_backend(monkeypatch):
    original = dino.PROTOCOL
    snapshot = copy.deepcopy(original)
    seen = []
    def main(argv):
        seen.append((argv, copy.deepcopy(dino.PROTOCOL)))
        return "complete"
    monkeypatch.setattr(dino, "main", main)
    assert rich.main(["--input", "cases.jsonl"]) == "complete"
    argv, protocol = seen[0]
    assert argv == ["--input", "cases.jsonl"]
    assert protocol["text_form"] == "single_rich_fact_phrase_lowercase_with_final_period"
    assert protocol["wrapper_implementation_sha256"] == dino.sha(rich.__file__)
    for key in ("backend", "reference_model", "content_tokens", "query_selection",
                "image_preprocessing", "precision", "dino_max", "dino_mean", "dino_min"):
        assert protocol[key] == snapshot[key]
    assert "one content token" in protocol["interpretation"]
    assert dino.PROTOCOL is original and original == snapshot


def test_wrapper_restores_v1_protocol_when_scoring_is_interrupted(monkeypatch):
    original = dino.PROTOCOL
    def interrupted(argv):
        raise KeyboardInterrupt()
    monkeypatch.setattr(dino, "main", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rich.main([])
    assert dino.PROTOCOL is original
