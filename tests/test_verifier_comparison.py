"""Paired-judge comparison must not confuse agreement with ground truth."""
from copy import deepcopy
import json

import pytest

from mvpg_run.claim_feedback.verifier_comparison import build_report, render_report, write_outputs


def record(cid, label, *, kind="attribute", image_group=None, **extra):
    return {"case_id": cid, "claim_text": f"Fact {cid}.",
            "image_group": image_group or f"sha256:{cid}", "kind": kind,
            "label": label, **extra}


def test_without_gold_reports_agreement_and_separate_abstentions_only():
    report = build_report({"a": "S", "b": "F", "c": None, "d": "U"},
                          {"d": "F", "c": "U", "b": "S", "a": "S"})
    assert report["reference_mode"] == "method_agreement_only"
    assert "gold_evaluation" not in report
    assert all("gold_evaluation" not in item for item in report["by_type"].values())
    counts = report["agreement"]["label_counts"]
    assert counts["verifier_a"] == {"supported": 1, "unsupported": 1, "uncertain": 1, "invalid": 1}
    assert counts["verifier_b"] == {"supported": 2, "unsupported": 1, "uncertain": 1, "invalid": 0}
    paired = report["agreement"]["both_answered_binary"]
    assert paired == {"n_cases": 2, "coverage": .5, "agreements": 1, "disagreements": 1, "agreement_rate": .5}
    cross = report["agreement"]["cross_tab_a_rows_b_columns"]
    assert cross["invalid"]["uncertain"] == 1
    assert cross["uncertain"]["unsupported"] == 1
    assert report["agreement"]["b_negative_cases_a_labels"]["unsupported"] == 0
    assert report["agreement"]["b_negative_cases_a_labels"]["uncertain"] == 1
    assert report["input_identity_checks"]["both_with_matching_input_identity"] == 0
    assert [row["case_id"] for row in report["case_results"]] == ["a", "b", "c", "d"]
    markdown = render_report(report)
    assert "不报告准确率" in markdown
    assert "不把 B 的标签当作真值" in markdown


def test_results_align_by_id_not_row_order_and_preserve_inputs():
    a = [record("a", "F"), record("b", "S")]
    b = [record("b", "S"), record("a", "S")]
    original = deepcopy((a, b))
    report = build_report(a, b)
    assert [item["case_id"] for item in report["case_results"]] == ["a", "b"]
    assert report["case_results"][0]["verifier_b_label"] == "supported"
    assert report["case_results"][0]["comparison_flags"] == ["binary_disagreement"]
    assert report["input_identity_checks"]["both_with_matching_input_identity"] == 2
    assert (a, b) == original


@pytest.mark.parametrize("a,b", [
    ({"a": "S"}, {"b": "S"}), ({}, {}),
    ([{"case_id": "a", "label": "S"}, {"case_id": "a", "label": "F"}], {"a": "S"}),
    ({"a": {"case_id": "b", "label": "S"}}, {"a": "S"}),
    ({"": "S"}, {"": "S"}),
])
def test_rejects_missing_extra_duplicate_or_invalid_case_ids(a, b):
    with pytest.raises(ValueError):
        build_report(a, b)


@pytest.mark.parametrize("field,value", [
    ("claim_text", "A different fact."), ("image_group", "sha256:other"),
    ("kind", "count"), ("split", "test"), ("source_sentences", ["Changed context."]),
    ("question", "A different question?"),
])
def test_rejects_changed_claim_image_or_shared_immutable_context(field, value):
    a = record("a", "S", split="dev", source_sentences=["Original context."], question="Describe image.")
    b = dict(a, label="F", **{field: value})
    with pytest.raises(ValueError, match=field):
        build_report([a], [b])


def test_matching_image_hash_allows_different_local_and_cloud_paths():
    report = build_report([record("a", "S", image="C:/data/1.jpg")],
                          [record("a", "S", image="/root/data/1.jpg")])
    assert report["n_image_groups_with_metadata"] == 1
    assert report["case_results"][0]["image"] == "C:/data/1.jpg"
    with pytest.raises(ValueError, match="image differs"):
        build_report([{"case_id": "a", "label": "S", "image": "1.jpg"}],
                     [{"case_id": "a", "label": "S", "image": "2.jpg"}])


@pytest.mark.parametrize("row", [
    {"case_id": "a", "label": "S", "claim_text": "Fact."},
    {"case_id": "a", "label": "S", "image_group": "sha256:a"},
    {"case_id": "a", "label": "S", "claim_text": "", "image_group": "sha256:a"},
])
def test_partial_or_empty_input_identity_is_not_claimed_as_verified(row):
    with pytest.raises(ValueError, match="identity metadata"):
        build_report([row], {"a": "S"})


def test_nested_result_takes_precedence_over_retained_old_judge_labels():
    a = record("a", "S", judge_label="S", verifier_result={"label": None, "raw_answer": "unparseable"})
    b = record("a", "F", judge_evidence="No matching object.")
    report = build_report([a], [b])
    result = report["case_results"][0]
    assert result["verifier_a_label"] is None
    assert result["verifier_a_evidence"] == "unparseable"
    assert result["verifier_b_evidence"] == "No matching object."
    assert result["comparison_flags"] == ["verifier_a_invalid"]
    assert report["agreement"]["both_answered_binary"]["n_cases"] == 0
    for bad in ({}, None, "F"):
        a["verifier_result"] = bad
        with pytest.raises(ValueError, match="explicit label"):
            build_report([a], [b])


@pytest.mark.parametrize("label", [0, 1, True, False, "yes", "no", "unknown", "f", " S"])
def test_rejects_unresolved_or_ambiguous_label_polarity(label):
    with pytest.raises(ValueError, match="Labels must"):
        build_report({"a": label}, {"a": "S"})


@pytest.mark.parametrize("gold_label", [None, "U", "uncertain", 0, 1, "yes"])
def test_gold_must_be_explicit_binary_labels(gold_label):
    with pytest.raises(ValueError):
        build_report({"a": "S"}, {"a": "S"}, {"a": gold_label})


def test_gold_accuracy_and_hallucination_recall_include_abstention_correctly():
    a = dict(zip("abcdef", ["F", "F", "S", "U", None, "S"]))
    b = dict(zip("abcdef", ["F", "S", "U", "S", "F", None]))
    gold = dict(zip("abcdef", ["F", "S", "F", "S", "F", "S"]))
    report = build_report(a, b, gold, gold_reference="Human fact annotations")
    assert report["reference_mode"] == "external_gold"
    metrics = report["gold_evaluation"]
    left, right = metrics["verifier_a"], metrics["verifier_b"]
    assert left["confusion"] == {"tp": 1, "fp": 1, "tn": 1, "fn_answered": 1,
        "abstained_unsupported": 1, "abstained_supported": 1, "fn_including_abstention": 2}
    assert left["coverage"] == pytest.approx(4 / 6)
    assert left["accuracy_on_answered"] == .5
    assert left["correct_over_all"] == pytest.approx(2 / 6)
    assert left["precision_unsupported"] == .5
    assert left["recall_unsupported"] == pytest.approx(1 / 3)
    assert left["recall_unsupported_answered_only"] == .5
    assert left["f1_unsupported"] == .4
    assert right["accuracy_on_answered"] == 1
    assert right["correct_over_all"] == pytest.approx(4 / 6)
    assert right["precision_unsupported"] == 1
    assert right["recall_unsupported"] == pytest.approx(2 / 3)
    assert right["f1_unsupported"] == .8
    joint = metrics["both_answered_binary"]
    assert joint["n_cases"] == 2
    assert joint["verifier_a"]["accuracy_on_answered"] == .5
    assert joint["verifier_b"]["accuracy_on_answered"] == 1
    assert joint["paired_correctness"] == {"both_correct": 1, "both_wrong": 0,
        "a_correct_b_wrong": 0, "a_wrong_b_correct": 1}
    assert "Human fact annotations" in render_report(report)


def test_partial_gold_has_its_own_denominator_and_type_coverage():
    a = [record("a", "S", kind="entity"), record("b", "F", kind="attribute")]
    b = [record("a", "F", kind="entity"), record("b", "F", kind="attribute")]
    report = build_report(a, b, [{**a[0], "gold_label": "F"}])
    gold = report["gold_evaluation"]
    assert (gold["n_with_gold"], gold["n_without_gold"]) == (1, 1)
    assert gold["verifier_a"]["accuracy_on_answered"] == 0
    assert gold["verifier_b"]["accuracy_on_answered"] == 1
    assert "gold_evaluation" in report["by_type"]["entity"]
    assert "gold_evaluation" not in report["by_type"]["attribute"]
    for bad_gold in ({}, {"extra": "S"}):
        with pytest.raises(ValueError, match="nonempty subset"):
            build_report(a, b, bad_gold)
    wrong_text = {**a[0], "gold_label": "S", "claim_text": "Changed fact."}
    with pytest.raises(ValueError, match="claim_text"):
        build_report(a, b, [wrong_text])


def test_all_abstention_yields_no_answered_accuracy_or_precision():
    report = build_report({"a": "U", "b": None}, {"a": None, "b": "U"}, {"a": "F", "b": "S"})
    for method in ("verifier_a", "verifier_b"):
        metrics = report["gold_evaluation"][method]
        assert metrics["coverage"] == 0
        assert metrics["accuracy_on_answered"] is None
        assert metrics["precision_unsupported"] is None
        assert metrics["correct_over_all"] == 0
        assert metrics["recall_unsupported"] == 0
        assert metrics["f1_unsupported"] == 0
    joint = report["gold_evaluation"]["both_answered_binary"]
    assert joint["n_cases"] == 0
    assert joint["verifier_a"]["accuracy_on_answered"] is None
    assert joint["verifier_b"]["coverage"] is None


def test_absent_gold_negative_class_is_not_reported_as_perfect_recall():
    report = build_report({"a": "S"}, {"a": "F"}, {"a": "S"})
    assert report["gold_evaluation"]["verifier_a"]["recall_unsupported"] is None
    assert report["gold_evaluation"]["verifier_a"]["f1_unsupported"] is None
    assert report["gold_evaluation"]["verifier_b"]["precision_unsupported"] == 0


def test_matching_model_errors_against_external_gold_remain_auditable(tmp_path):
    report = build_report({"a": "S"}, {"a": "S"}, {"a": "F"})
    assert report["case_results"][0]["comparison_flags"] == [
        "verifier_a_differs_from_gold", "verifier_b_differs_from_gold"]
    write_outputs(tmp_path, report)
    differences = (tmp_path / "details/disagreements.jsonl").read_text(encoding="utf-8")
    assert json.loads(differences)["case_id"] == "a"


def test_canonical_metadata_does_not_overstate_input_checks():
    cases = [record("a", "S", kind="count")]
    report = build_report({"a": "S"}, {"a": "F"}, cases=cases)
    assert report["case_results"][0]["kind"] == "count"
    assert report["input_identity_checks"] == {
        "verifier_a_with_input_identity": 0, "verifier_b_with_input_identity": 0,
        "both_with_matching_input_identity": 0, "canonical_metadata_available": 1}
    assert report["n_image_groups_with_metadata"] == 1
    with pytest.raises(ValueError, match="full compared"):
        build_report({"a": "S"}, {"a": "F"}, cases=cases + [record("b", "F")])
    with pytest.raises(ValueError, match="claim_text"):
        build_report([record("a", "S")], [record("a", "F")],
                     cases=[dict(cases[0], claim_text="Different fact.")])


@pytest.mark.parametrize("kind", [None, 0, ""])
def test_invalid_type_metadata_is_rejected(kind):
    with pytest.raises(ValueError, match="kind must"):
        build_report([record("a", "S", kind=kind)], {"a": "S"})


@pytest.mark.parametrize("notes", ["One note", 42, [None]])
def test_comparison_notes_are_explicit_text_sequence(notes):
    with pytest.raises(ValueError, match="comparison_notes"):
        build_report({"a": "S"}, {"a": "S"}, comparison_notes=notes)


def test_output_summary_remains_compact_and_audits_stay_in_details(tmp_path):
    a = [record("a", "S"), record("b", "F"), record("c", None), record("d", "U")]
    b = [record("a", "S"), record("b", "S"), record("c", "S"), record("d", "U")]
    report = build_report(a, b, verifier_a_name="公开核验器", verifier_b_name="现用裁判",
                          comparison_notes=["提示词与上下文不同，不能归因于模型本身。"])
    original = deepcopy(report)
    result = write_outputs(tmp_path, report)
    assert result["n_cases"] == 4
    assert report == original
    assert {path.name for path in tmp_path.iterdir()} == {"results.md", "results.json", "details"}
    summary = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert "case_results" not in summary
    assert summary["artifacts"]["case_results"] == "details/case_comparisons.jsonl"
    case_rows = [json.loads(line) for line in (tmp_path / "details/case_comparisons.jsonl").read_text(encoding="utf-8").splitlines()]
    differences = [json.loads(line) for line in (tmp_path / "details/disagreements.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(case_rows) == 4
    assert [row["case_id"] for row in differences] == ["b", "c", "d"]
    markdown = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "公开核验器" in markdown
    assert "不能归因于模型本身" in markdown
    assert "不提供按事实独立假设计算的置信区间" in markdown
    write_outputs(tmp_path, build_report({"a": "S"}, {"a": "S"}))
    assert (tmp_path / "details/disagreements.jsonl").read_text(encoding="utf-8") == ""
