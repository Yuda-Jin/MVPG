import pytest

from run.select_visual_verifier import conservative_agreement, metrics


def test_disagreement_and_abstention_never_become_supported_or_negative():
    assert conservative_agreement("unsupported", "unsupported") == "unsupported"
    assert conservative_agreement("supported", "unsupported") == "uncertain"
    assert conservative_agreement("invalid", "invalid") == "uncertain"
    assert conservative_agreement("supported", "supported") == "supported"


def test_abstained_negative_counts_as_a_miss_and_ids_must_match():
    gold = {"a": {"gold_label": "unsupported"}, "b": {"gold_label": "unsupported"},
            "c": {"gold_label": "supported"}}
    measured = metrics(gold, {"a": "unsupported", "b": "uncertain", "c": "unsupported"})
    assert measured["negative_precision"] == measured["negative_recall"] == .5
    assert measured["coverage"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="identical"):
        metrics(gold, {"a": "supported"})
