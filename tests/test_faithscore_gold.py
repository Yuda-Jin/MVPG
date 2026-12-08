"""Interpret released fact labels without manufacturing rater consensus or GT."""
import copy
import json

import pytest

from run import prepare_faithscore_gold as gold


def annotation(image="000000000001", facts=None, answer="The image contains a red cup."):
    return {"id": image, "answer": answer, "stage 1": {answer: 1},
            "stage 2": facts if facts is not None else {"There is a cup.": 1, "The cup is red.": 0}}


def image(root, image_id="000000000001"):
    path = root / f"COCO_val2014_{image_id}.jpg"
    path.write_bytes(b"\xff\xd8\xff" + image_id.encode())
    return path


def test_gold_polarity_is_explicit_and_does_not_leak_into_inference_cases(tmp_path):
    image(tmp_path)
    cases, labeled, manifest = gold.prepare([annotation()], tmp_path, one_means="supported")
    assert {row["claim_text"]: row["gold_label"] for row in labeled} == {
        "There is a cup.": "supported", "The cup is red.": "unsupported"}
    assert all("gold_label" not in row and "gold_provenance" not in row and row["judge_label"] is None for row in cases)
    assert all(row["split"] == "test" and row["kind"] == "untyped_author_fact" for row in cases)
    assert all(row["response"] == row["claim_text"] for row in cases)
    assert manifest["rater_metadata_available"] is False
    assert manifest["one_means_selected_explicitly"] is True
    assert {row["claim_text"]: row["gold_label"] for row in gold.prepare(
        [annotation()], tmp_path, one_means="unsupported")[1]} == {
        "There is a cup.": "unsupported", "The cup is red.": "supported"}


def test_dedup_is_not_majority_vote_and_all_conflicts_are_excluded(tmp_path):
    image(tmp_path)
    rows = [annotation(facts={"There is a cup.": 1, "The cup is red.": 0}),
            annotation(facts={"There is a cup.": 1, "The cup is red.": 0}, answer="Another description."),
            annotation(facts={"The cup is red.": 1}, answer="A third description.")]
    snapshot = copy.deepcopy(rows)
    cases, labeled, manifest = gold.prepare(rows, tmp_path, one_means="supported")
    assert [row["claim_text"] for row in cases] == ["There is a cup."]
    assert len(labeled[0]["gold_provenance"]["source_annotations"]) == 2
    assert manifest["conflicting_unique_facts"] == 1
    assert manifest["conflicting_raw_fact_entries"] == 3
    assert manifest["conflicts"][0]["resolution"] == "exclude_all_conflicting_entries_no_vote"
    assert rows == snapshot


def test_exact_text_variants_remain_distinct_and_source_order_does_not_change_case_ids(tmp_path):
    image(tmp_path)
    rows = [annotation(facts={"There is a cup.": 1}), annotation(facts={"There is a cup": 1})]
    forward = gold.prepare(rows, tmp_path, one_means="supported")[0]
    reverse = gold.prepare(list(reversed(rows)), tmp_path, one_means="supported")[0]
    assert len(forward) == 2
    assert [row["case_id"] for row in forward] == [row["case_id"] for row in reverse]
    assert len({row["case_id"] for row in forward}) == 2


def test_missing_images_are_not_silently_dropped(tmp_path):
    image(tmp_path)
    rows = [annotation(), annotation("000000000002")]
    with pytest.raises(FileNotFoundError, match="000000000002"):
        gold.prepare(rows, tmp_path, one_means="supported")
    cases, labeled, manifest = gold.prepare(rows, tmp_path, one_means="supported", allow_missing_images=True)
    assert len(cases) == len(labeled) == 2
    assert manifest["source_images"] == 2 and manifest["available_images"] == 1
    assert manifest["missing_image_ids"] == ["000000000002"]
    assert manifest["missing_label_consistent_unique_facts"] == 2


def test_image_overlap_accounting_does_not_select_or_remove_examples(tmp_path):
    image(tmp_path)
    row = annotation()
    cases, _, manifest = gold.prepare([row], tmp_path, one_means="supported", reference_cases=[
        {"image": "/some/old/COCO_val2014_000000000001.jpg"},
        {"image": "/other/COCO_val2014_000000999999.jpg"}])
    assert len(cases) == 2
    assert manifest["reference_case_image_overlap"] == ["000000000001"]


@pytest.mark.parametrize("bad", [True, False, 2, -1, 1.0, "1", None])
def test_nonliteral_binary_labels_are_rejected(bad):
    row = annotation(facts={"There is a cup.": bad})
    with pytest.raises(ValueError, match="literal integer"):
        gold.validate_annotations([row])


@pytest.mark.parametrize("bad", ["../unsafe", "1", 1, "00000000000A"])
def test_invalid_image_ids_cannot_select_arbitrary_paths(bad):
    with pytest.raises(ValueError, match="twelve-digit"):
        gold.validate_annotations([annotation(bad)])


def test_empty_fact_records_are_allowed_but_not_a_fabricated_fact(tmp_path):
    image(tmp_path)
    cases, _, manifest = gold.prepare([annotation(facts={}), annotation()], tmp_path, one_means="supported")
    assert len(cases) == 2 and manifest["source_records"] == 2
    assert manifest["source_raw_fact_entries"] == 2


def test_cli_preserves_released_values_and_will_not_overwrite_outputs(tmp_path):
    image(tmp_path)
    source = tmp_path / "annotation.jsonl"
    source.write_text(json.dumps(annotation()) + "\n", encoding="utf-8")
    output = tmp_path / "prepared"
    args = ["--annotations", str(source), "--image-root", str(tmp_path),
            "--output-dir", str(output), "--one-means", "supported"]
    gold.main(args)
    cases = [json.loads(line) for line in (output / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    labeled = [json.loads(line) for line in (output / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("gold_label" not in row for row in cases)
    assert {row["gold_released_value"] for row in labeled} == {0, 1}
    assert all(row["gold_provenance"]["source_sha256"] == gold.file_sha(source) for row in labeled)
    with pytest.raises(FileExistsError):
        gold.main(args)


def test_all_conflicting_facts_do_not_produce_a_successful_empty_benchmark(tmp_path):
    image(tmp_path)
    with pytest.raises(ValueError, match="No locally available"):
        gold.prepare([annotation(facts={"There is a cup.": 0}), annotation(facts={"There is a cup.": 1})],
                     tmp_path, one_means="supported")
