"""Rich facts, exact joins, cache integrity and all-attempt usage accounting."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from run import run_rich_claim_calibration as runner


def fixture_record(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    return {
        "id": "record-1", "image": str(image),
        "question": "Describe the image.",
        "response": "Two red cars are parked beside a tree.",
        "metadata": {"image_group": "sha256:" + runner.sha(image), "split": "dev"},
    }


def fixture_rewrite(record):
    sentence = {"id": "s1", "text": record["response"], "start": 0,
                "end": len(record["response"])}
    facts = [
        ("count", "There are two cars.", "two cars"),
        ("attribute", "The two cars are red.", "two red cars"),
        ("relation", "The cars are parked beside a tree.", "cars parked beside a tree"),
    ]
    return {"claims": [{
        "case_id": f"case-{i}", "id": f"fact-{i}", "kind": kind,
        "claim_text": text, "query_text": query, "source_ids": ["s1"],
        "source_sentences": [copy.deepcopy(sentence)],
    } for i, (kind, text, query) in enumerate(facts)]}


def fixture_cases(tmp_path):
    record = fixture_record(tmp_path)
    return runner.make_cases(record, fixture_rewrite(record))


def fixture_judged_scored(cases):
    labels = [dict(copy.deepcopy(case), judge_label="supported", judge_error=None,
                   judge_evidence="Two red cars stand beside a tree.") for case in cases]
    scored = runner.dino_inputs(copy.deepcopy(cases))
    for row in scored:
        row.update(scores={"dino_max": 0.8, "dino_mean": 0.5, "dino_min": 0.2},
                   score_provenance={"dino_max": {"protocol_sha256": "frozen"}},
                   detection_evidence={"caption": row["query_text"] + "."})
    return labels, scored


def test_make_cases_preserves_full_fact_types_and_whole_source_sentences(tmp_path):
    record = fixture_record(tmp_path)
    rewritten = fixture_rewrite(record)
    snapshot = copy.deepcopy(rewritten)
    cases = runner.make_cases(record, rewritten)
    assert [case["kind"] for case in cases] == ["count", "attribute", "relation"]
    assert [case["claim_text"] for case in cases] == [fact["claim_text"] for fact in rewritten["claims"]]
    assert [case["query_text"] for case in cases] == [fact["query_text"] for fact in rewritten["claims"]]
    for case in cases:
        assert case["source_spans"] == [[0, len(record["response"])]]
        assert case["context"] == record["response"]
        assert case["source_span_scope"] == "whole_source_sentences_not_token_alignment"
        assert case["split"] == "dev" and case["image_group"] == record["metadata"]["image_group"]
        assert case["judge_label"] is None and case["scores"] == {}
    assert rewritten == snapshot


def test_dino_copy_uses_rich_query_and_retains_complete_judged_fact(tmp_path):
    cases = fixture_cases(tmp_path)
    snapshot = copy.deepcopy(cases)
    inputs = runner.dino_inputs(cases)
    assert [case["claim_text"] for case in inputs] == [case["query_text"] for case in cases]
    assert [case["fact_text"] for case in inputs] == [case["claim_text"] for case in cases]
    for original, detector in zip(cases, inputs):
        assert detector["case_id"] == original["case_id"]
        assert detector["claim_id"] == original["claim_id"]
        assert detector["source_spans"] == original["source_spans"]
        assert detector["dino_text_form"] == "rich_fact_query_v2"
    assert cases == snapshot


def test_join_retains_full_fact_labels_and_associates_exact_query_scores(tmp_path):
    cases = fixture_cases(tmp_path)
    judged, scored = fixture_judged_scored(cases)
    joined = runner.join_results(cases, judged, scored)
    for original, result, detector in zip(cases, joined, scored):
        assert result["claim_text"] == original["claim_text"]
        assert result["query_text"] == result["dino_query_text"] == detector["claim_text"]
        assert result["judge_label"] == "supported"
        assert result["judge_evidence"] == judged[0]["judge_evidence"]
        assert result["scores"] == detector["scores"]
        assert result["source_spans"] == original["source_spans"]
    assert all(case["scores"] == {} for case in cases)


@pytest.mark.parametrize("mutation", ["order", "case_id", "query", "fact", "context", "split"])
def test_join_rejects_detector_result_identity_or_source_drift(tmp_path, mutation):
    cases = fixture_cases(tmp_path)
    judged, scored = fixture_judged_scored(cases)
    if mutation == "order":
        scored = scored[::-1]
    elif mutation == "case_id":
        scored[0]["case_id"] = "different"
    else:
        key = {"query": "claim_text", "fact": "fact_text", "context": "context", "split": "split"}[mutation]
        scored[0][key] = "changed"
    with pytest.raises(ValueError, match="IDs/order|frozen rich fact/query"):
        runner.join_results(cases, judged, scored)


@pytest.mark.parametrize("mutation", ["order", "text", "source", "label", "missing"])
def test_join_rejects_judge_rewriting_or_missing_reference_labels(tmp_path, mutation):
    cases = fixture_cases(tmp_path)
    judged, scored = fixture_judged_scored(cases)
    if mutation == "order":
        judged = judged[::-1]
    elif mutation == "missing":
        judged.pop()
    elif mutation == "text":
        judged[0]["claim_text"] = "There are cars."
    elif mutation == "source":
        judged[0]["source_ids"] = ["different-sentence"]
    else:
        judged[0]["judge_label"] = None
    with pytest.raises(ValueError, match="IDs/order|rewrote|successful visual"):
        runner.join_results(cases, judged, scored)


def test_cache_reuses_only_matching_input_and_verified_payload(tmp_path):
    path = tmp_path / "rewrite.json"
    payload = {"claims": [{"id": "c1", "claim_text": "The car is red."}]}
    assert runner.shard_load(path, "input-hash") is None
    runner.shard_save(path, "input-hash", payload)
    assert runner.shard_load(path, "input-hash") == payload
    with pytest.raises(ValueError, match="input/checksum"):
        runner.shard_load(path, "different-input-hash")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["payload"]["claims"][0]["claim_text"] = "The car is blue."
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="input/checksum"):
        runner.shard_load(path, "input-hash")


def test_summary_counts_all_attempt_usage_once_including_failed_parse(tmp_path):
    cases = fixture_cases(tmp_path)
    judged, _ = fixture_judged_scored(cases)
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.root = tmp_path / "result"
    experiment.details = experiment.root / "details"
    (experiment.details / "attempts").mkdir(parents=True)
    (experiment.details / "judge").mkdir()
    (experiment.details / "judge/000000.json").write_text("{}", encoding="utf-8")
    experiment.records = [fixture_record(tmp_path)]
    rewrite_entries = [
        {"usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}, "error": "ValueError"},
        {"usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15}, "error": None},
    ]
    judge_entries = [{
        "judge_usage": {"total_tokens": 999},  # not an additional billable attempt
        "judge_attempt_log": [
            {"judge_usage": {"total_tokens": 30}, "judge_error": "ValueError"},
            {"judge_usage": {"total_tokens": 40}, "judge_error": None},
        ],
    }]
    for stage, entries in [("rewrite", rewrite_entries), ("judge", judge_entries)]:
        path = experiment.details / "attempts" / f"000000-{stage}.jsonl"
        path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    experiment.make_summary(judged)
    summary = json.loads((experiment.root / "summary.json").read_text(encoding="utf-8"))
    assert summary["api_attempts"] == {"rewrite": 2, "judge": 2}
    assert summary["api_usage_all_attempts"]["rewrite"]["total_tokens"] == 25
    assert summary["api_usage_all_attempts"]["judge"]["total_tokens"] == 70
    assert summary["by_type"]["count"]["claims"] == 1
    assert summary["by_type"]["attribute"]["claims"] == 1
    assert summary["by_type"]["relation"]["claims"] == 1


def test_permanent_api_error_stops_new_dispatch_and_remaining_passes():
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.args = SimpleNamespace(max_images=None, workers=1, max_passes=3)
    experiment.records = [{"metadata": {"split": "dev"}} for _ in range(5)]
    experiment.errors = {}
    events, invocations = [], []
    experiment.status = lambda **event: events.append(event)
    def process(index):
        invocations.append(index)
        raise runner.PermanentAPIError("HTTP 401")
    experiment.process = process
    with pytest.raises(runner.PermanentAPIError, match="401"):
        experiment.api_stages()
    assert invocations == [0]
    assert [event["pass_number"] for event in events] == [1]


def test_transient_image_failure_retries_only_failed_work_and_reuses_cache(tmp_path):
    cases = fixture_cases(tmp_path)
    experiment = runner.Experiment.__new__(runner.Experiment)
    experiment.args = SimpleNamespace(max_images=None, workers=1, max_passes=3)
    experiment.records = [{"metadata": {"split": "dev"}} for _ in range(3)]
    experiment.details = tmp_path / "transient-details"
    experiment.details.mkdir()
    experiment.errors = {}
    experiment.status = lambda **event: None
    experiment.make_summary = lambda labels: None
    cache, work = {}, []
    def process(index):
        if index in cache:
            return copy.deepcopy(cache[index])
        work.append(index)
        if index == 1 and work.count(1) == 1:
            raise RuntimeError("temporary service failure")
        case = dict(copy.deepcopy(cases[index]), case_id=f"case-image-{index}", record_id=f"image-{index}")
        cache[index] = ([case], [dict(case, judge_label="supported")])
        return copy.deepcopy(cache[index])
    experiment.process = process
    output_cases, labels = experiment.api_stages()
    assert work == [0, 1, 2, 1]
    assert experiment.errors == {}
    assert [row["case_id"] for row in output_cases] == [f"case-image-{i}" for i in range(3)]
    assert len(labels) == 3
    assert (experiment.details / "dino_inputs.jsonl").is_file()
