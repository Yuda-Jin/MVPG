"""Continuation windows count committed attempts, not only optimizer updates."""
import copy
import json

import pytest

from mvpg_run.claim_feedback.routing_windows import RoutingWindowRecorder


def row(attempt, branch="correction", *, skipped=False, **kwargs):
    result = dict(attempt=attempt, feedback_routing="split_nll_kl", update_branch=branch,
        skipped=skipped, reason="applied" if not skipped else "unalignable_response",
        feedback_status="has_negative_claims" if branch == "correction" else "all_claims_supported",
        positive_claims=2, negative_claims=2 if branch == "correction" else 0, uncertain_claims=0,
        response_words=20, response_characters=100, rejected_candidate_count=0)
    result.update(kwargs)
    return result


def prefix(last=1000):
    # Parent history must be excluded, including its labels and word counts.
    return [dict(attempt=index, negative_claims=99999, response_words=99999)
            for index in range(1, last + 1)]


def test_complete_window_separates_route_choice_from_successful_update(tmp_path):
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(prefix())
    rows = [row(i) for i in range(1001, 1051)]
    rows += [row(i, skipped=True, reason="no_aligned_negative_tokens") for i in range(1051, 1061)]
    rows += [row(i, "retention") for i in range(1061, 1091)]
    rows += [row(i, "retention", skipped=True, reason="unresolved_retention_alignment",
                alignment=dict(n_unresolved_claims=1)) for i in range(1091, 1096)]
    rows += [row(i, "skip", skipped=True, reason="feedback_failed", feedback_status="feedback_failed",
                 positive_claims=0, negative_claims=0, rejected_candidate_count=None) for i in (1096, 1097)]
    rows += [row(1098, "skip", skipped=True, reason="unresolved_without_negative",
                 feedback_status="unresolved_without_negative", uncertain_claims=2)]
    rows += [row(1099, "skip", skipped=True, reason="unverified_rejected_claims",
                 rejected_candidate_count=3)]
    rows += [row(1100, "skip", skipped=True, reason="no_verifiable_claims",
                 feedback_status="no_verifiable_claims", positive_claims=0)]
    for item in rows:
        recorder.record(item)
    summary = recorder.summary()
    window = summary["complete_windows"][0]
    assert summary["recorded_attempts"] == 100 and summary["partial_window"] is None
    assert (window["first_attempt"], window["last_attempt"]) == (1001, 1100)
    c = window["counts"]
    assert c == dict(attempted=100, correction_updates=50, retention_updates=30, skipped=20,
        correction_attempts=60, retention_attempts=35, skipped_feedback_attempts=5,
        correction_skipped=10, retention_skipped=5)
    assert sum(window["proportions"]["successful_updates_and_skips"].values()) == pytest.approx(1)
    assert sum(window["proportions"]["feedback_routes"].values()) == pytest.approx(1)
    assert c["skipped"] == c["correction_skipped"] + c["retention_skipped"] + c["skipped_feedback_attempts"]
    d = window["diagnostics"]
    assert d["negative_claims"] == 120 and d["answers_with_negative_claims"] == 60
    assert d["claim_statistics_available_attempts"] == 98
    assert d["claim_statistics_unavailable_attempts"] == d["feedback_failed_attempts"] == 2
    assert d["unverified_rejected_claims_attempts"] == 1
    assert window["proportions"]["observed_negative_answer_share"] == .6
    assert window["observed_negative_claims_per_100_attempts"] == 120
    assert d["rejected_candidate_count_sum"] == 3
    assert d["rejected_candidate_count_observed_attempts"] == 98
    assert window["rejected_candidate_answer_share_of_observed"] == 1 / 98
    assert window["alignment_counts"]["n_unresolved_claims"] == 5
    assert window["feedback_status_counts"]["all_claims_supported"] == 36  # includes rejected route skip
    assert window["skip_reason_counts"]["no_aligned_negative_tokens"] == 10
    saved = json.loads((tmp_path / "routing_windows.json").read_text(encoding="utf-8"))
    assert saved == summary
    text = (tmp_path / "routing_windows.md").read_text(encoding="utf-8")
    assert "50.0%" in text and "1001–1100" in text and "解析失败" in text


def test_partial_window_uses_actual_denominator_and_has_no_formal_percentage(tmp_path):
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(prefix() + [row(i, "retention") for i in range(1001, 1026)])
    summary = recorder.summary()
    partial = summary["partial_window"]
    assert summary["complete_windows"] == [] and summary["complete_window_count"] == 0
    assert partial["denominator"] == 25 and partial["window_size"] == 100
    assert partial["proportions"] is None
    assert partial["observed_negative_claims_per_100_attempts"] is None
    assert partial["partial_proportions"]["successful_updates_and_skips"]["retention_updates"] == 1
    assert summary["descriptive_trends"]["complete_windows_used"] == 0
    text = (tmp_path / "routing_windows.md").read_text(encoding="utf-8")
    assert "实际分母为 **25**" in text and "只列当前计数" in text


def test_final_4000_attempts_form_40_windows_with_fixed_early_late_and_tail_groups(tmp_path):
    rows = [row(i, "correction" if i <= 3000 else "retention", response_words=40 if i <= 1500 else 10)
            for i in range(1001, 5001)]
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(prefix() + rows)
    summary = recorder.summary()
    assert summary["recorded_attempts"] == 4000 and summary["last_attempt"] == 5000
    assert summary["complete_window_count"] == 40 and summary["partial_window"] is None
    assert summary["complete_windows"][0]["first_attempt"] == 1001
    assert summary["complete_windows"][-1]["first_attempt"] == 4901
    assert summary["complete_windows"][-1]["last_attempt"] == 5000
    trends = summary["descriptive_trends"]
    assert trends["early_windows"] == [1, 2, 3, 4, 5]
    assert trends["late_windows"] == [36, 37, 38, 39, 40]
    assert trends["trailing_windows"] == list(range(31, 41))
    stats = trends["series"]["correction_updates"]
    assert stats["early"]["mean"] == 1 and stats["late"]["mean"] == 0
    assert stats["late_minus_early_mean"] == -1
    assert stats["all"]["population_stddev"] == .5
    assert stats["trailing_up_to_10"] == dict(observed_windows=10, mean=0., population_stddev=0., min=0., max=0.)
    words = trends["series"]["mean_response_words"]
    assert words["early"]["mean"] == 40 and words["late"]["mean"] == 10


def test_recovery_rebuild_ignores_window_files_and_removes_unsealed_tail(tmp_path):
    recorder = RoutingWindowRecorder(tmp_path)
    history = prefix() + [row(i) for i in range(1001, 1276)]
    recorder.rebuild(history)
    assert recorder.summary()["partial_window"]["denominator"] == 75
    (tmp_path / "routing_windows.json").write_text("corrupted / ahead of sealed state", encoding="utf-8")
    recovered = RoutingWindowRecorder(tmp_path)
    recovered.rebuild(history[:1200])
    assert recovered.summary()["recorded_attempts"] == 200
    assert recovered.summary()["complete_window_count"] == 2 and recovered.summary()["partial_window"] is None
    snapshot = (tmp_path / "routing_windows.json").read_bytes()
    recovered.rebuild(history[:1200])
    assert (tmp_path / "routing_windows.json").read_bytes() == snapshot
    recovered.record(row(1201, "retention"))
    assert recovered.summary()["partial_window"]["counts"]["retention_updates"] == 1
    new_only = RoutingWindowRecorder(tmp_path / "new-only")
    new_only.rebuild(history[1000:1200] + [row(1201, "retention")])
    assert new_only.summary() == recovered.summary()


@pytest.mark.parametrize("damage", ["duplicate", "gap", "route", "skip_update", "bad_label", "bad_length", "bad_rejected"])
def test_invalid_committed_rows_fail_before_count_or_file_mutation(tmp_path, damage):
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(prefix() + [row(1001)])
    before = copy.deepcopy(recorder.summary())
    files = [(tmp_path / name).read_bytes() for name in ("routing_windows.json", "routing_windows.md")]
    candidate = row(1002)
    if damage == "duplicate":
        candidate["attempt"] = 1001
    elif damage == "gap":
        candidate["attempt"] = 1003
    elif damage == "route":
        candidate["feedback_routing"] = "legacy"
    elif damage == "skip_update":
        candidate["update_branch"] = "skip"
    elif damage == "bad_label":
        candidate["negative_claims"] = True
    elif damage == "bad_length":
        candidate["response_words"] = -1
    else:
        candidate["rejected_candidate_count"] = 1.5
    with pytest.raises(ValueError):
        recorder.record(candidate)
    assert recorder.summary() == before
    assert [(tmp_path / name).read_bytes() for name in ("routing_windows.json", "routing_windows.md")] == files


def test_invalid_rebuild_is_transactional_and_requires_a_contiguous_prefix(tmp_path):
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(prefix() + [row(1001)])
    before, payload = recorder.summary(), (tmp_path / "routing_windows.json").read_bytes()
    for history in (prefix(999), prefix() + [row(1002)], prefix() + [row(1001), row(1001)]):
        with pytest.raises(ValueError):
            recorder.rebuild(history)
        assert recorder.summary() == before
        assert (tmp_path / "routing_windows.json").read_bytes() == payload


def test_unknown_label_and_length_statistics_remain_unavailable_not_zero(tmp_path):
    missing = row(1001, "skip", skipped=True, reason="feedback_failed", feedback_status="feedback_failed",
        positive_claims=0, negative_claims=0, uncertain_claims=0, rejected_candidate_count=None)
    for key in ("response_words", "response_characters"):
        missing.pop(key)
    rows = [dict(missing, attempt=i) for i in range(1001, 1101)]
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(rows)
    window = recorder.summary()["complete_windows"][0]
    assert window["negative_answer_share_of_answers_with_claims"] is None
    assert window["diagnostics"]["claim_statistics_available_attempts"] == 0
    assert window["diagnostics"]["claim_statistics_unavailable_attempts"] == 100
    assert window["response_statistics"]["response_words"] == dict(observed_attempts=0, unavailable_attempts=100, mean=None)
    assert window["rejected_candidate_answer_share_of_observed"] is None
    assert recorder.summary()["descriptive_trends"]["series"]["mean_response_words"]["all"]["mean"] is None


def test_empty_response_length_is_an_observed_zero_and_missing_length_is_excluded(tmp_path):
    rows = [row(1001, response_words=0, response_characters=0), row(1002, response_words=10, response_characters=50)]
    last = row(1003)
    last.pop("response_words")
    last.pop("response_characters")
    recorder = RoutingWindowRecorder(tmp_path)
    recorder.rebuild(rows + [last])
    stats = recorder.summary()["partial_window"]["response_statistics"]
    assert stats["response_words"] == dict(observed_attempts=2, unavailable_attempts=1, mean=5)
    assert stats["response_characters"]["mean"] == 25


@pytest.mark.parametrize("start,size", [(True, 100), (-1, 100), (1000, 0), (1000, True)])
def test_invalid_window_settings_do_not_create_output(tmp_path, start, size):
    with pytest.raises(ValueError):
        RoutingWindowRecorder(tmp_path / "not-created", start_attempt=start, window_size=size)
    assert not (tmp_path / "not-created").exists()
