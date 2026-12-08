import copy

import pytest

from run.run_visual_verifier import inference_cases, read_journal


def case():
    return {"case_id": "c1", "claim_id": "f1", "record_id": "r1", "image": "x.jpg",
            "image_group": "sha256:" + "a" * 64, "split": "test", "analysis_role": "formal",
            "question": "Describe the image.", "claim_text": "The dog is black.", "kind": "attribute",
            "response": "A secret full reference answer.", "gold_label": "unsupported",
            "source_annotations": [{"source_answer": "A secret reference."}],
            "judge_label": "unsupported", "scores": {"dino": 0.91},
            "source_spans": [[2, 5]], "context": "A dog lies by a red chair."}


def test_inference_only_uses_claim_and_explicit_context():
    source = case()
    old = copy.deepcopy(source)
    row, = inference_cases([source])
    assert source == old
    assert row["response"] == row["claim_text"]
    assert row["source_spans"] == [[0, len(row["claim_text"])]]
    assert row["context"] == source["context"]
    assert row["judge_label"] is None and row["scores"] == {}
    assert "gold_label" not in row and "source_annotations" not in row
    assert "secret" not in str(row)


def test_duplicate_cases_rejected_before_inference():
    with pytest.raises(ValueError):
        inference_cases([case(), case()])


def test_optional_context_absent_is_not_inferred_from_answer():
    source = case()
    del source["context"]
    row, = inference_cases([source])
    assert "context" not in row
    assert row["response"] == "The dog is black."


def test_interrupted_journal_tail_preserved_and_completed_records_recover(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(b'{"case_id":"a"}\n{"case_id":"par')
    assert read_journal(path) == [{"case_id": "a"}]
    assert path.read_bytes() == b'{"case_id":"a"}\n'
    backups = list(tmp_path.glob("*.interrupted-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == b'{"case_id":"par'


def test_complete_journal_without_last_newline_retained(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(b'{"case_id":"a"}')
    assert read_journal(path) == [{"case_id": "a"}]
    assert path.read_bytes().endswith(b"\n")


def test_invalid_middle_journal_line_rejected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(b'{"case_id":broken}\n{"case_id":"b"}\n')
    with pytest.raises(ValueError):
        read_journal(path)
