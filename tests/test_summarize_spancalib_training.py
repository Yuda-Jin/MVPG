import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from run.summarize_spancalib_training import (
    main, render_markdown, summarize_training, write_reports,
)


def records(routes, **extra):
    result, step = [], 0
    for attempt, route in enumerate(routes, 1):
        skipped = route == "skip"
        row = dict(attempt=attempt, update_branch=route, skipped=skipped,
            feedback_routing="split_nll_kl", reason="abstention" if skipped else "updated", **extra)
        if not skipped:
            step += 1
            row.update(routed_optimizer_step=step, global_step=step,
                optimizer_step=((step - 1) // 4 + 1) * 4,
                optimizer_step_advanced=False, optimizer_step_advanced_count=0)
        result.append(row)
    return result


def save(tmp_path, rows, tail=b""):
    path = tmp_path / "steps.jsonl"
    path.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows) + tail)
    return path


def test_inference_and_optimizer_windows_have_different_skip_denominators(tmp_path):
    rows = records(["correction"] * 60 + ["skip"] * 20 + ["retention"] * 40)
    save(tmp_path, rows)
    report = summarize_training(tmp_path)
    first, tail = report["inference_windows"]
    assert (first["status"], first["inferences"], first["optimizer_updates"]) == ("complete", 100, 80)
    assert (first["correction_fraction"], first["retention_fraction"], first["skip_fraction"]) == (.6, .2, .2)
    assert tail["status"] == "partial"
    assert tail["retention_denominator"] == 20
    assert tail["retention_fraction"] == 1
    update, = report["optimizer_windows"]
    assert update["status"] == "complete"
    assert (update["inferences"], update["optimizer_updates"]) == (120, 100)
    assert (update["correction_fraction"], update["retention_fraction"]) == (.6, .4)
    assert update["skip_denominator"] == 120
    assert update["skip_fraction"] == pytest.approx(20 / 120)
    assert update["skip_reason_counts"] == {"abstention": 20}
    assert (update["first_optimizer_step"], update["last_optimizer_step"]) == (1, 100)
    assert "20/120 (16.7%)" in render_markdown(report)
    assert "must not be added together" in render_markdown(report)


def test_completed_update_window_preserves_all_skip_tail(tmp_path):
    save(tmp_path, records(["correction"] * 100 + ["skip"] * 7))
    report = summarize_training(tmp_path)
    full, tail = report["optimizer_windows"]
    assert (full["last_attempt"], full["status"]) == (100, "complete")
    assert (tail["first_attempt"], tail["last_attempt"], tail["status"]) == (101, 107, "partial")
    assert tail["optimizer_updates"] == 0
    assert tail["correction_denominator"] == tail["retention_denominator"] == 0
    assert tail["correction_fraction"] is tail["retention_fraction"] is None
    assert tail["skip_denominator"] == 7
    assert tail["skip_fraction"] == 1
    assert "0/0 (N/A)" in render_markdown(report)


@pytest.mark.parametrize("routes,expected_inference,expected_optimizer", [
    (["correction"] * 100, ["complete"], ["complete"]),
    (["retention"] * 101, ["complete", "partial"], ["complete", "partial"]),
    (["skip"] * 100, ["complete"], ["partial"]),
    (["skip"], ["partial"], ["partial"]),
    ([], [], []),
])
def test_exact_and_partial_boundaries(tmp_path, routes, expected_inference, expected_optimizer):
    save(tmp_path, records(routes))
    report = summarize_training(tmp_path)
    assert [row["status"] for row in report["inference_windows"]] == expected_inference
    assert [row["status"] for row in report["optimizer_windows"]] == expected_optimizer
    for name in ("inference_windows", "optimizer_windows"):
        assert sum(row["inferences"] for row in report[name]) == len(routes)
        assert sum(row["optimizer_updates"] for row in report[name]) == len(routes) - routes.count("skip")


def test_partial_updates_use_actual_update_denominator_and_continuation_ids(tmp_path):
    rows = records(["skip", "correction", "skip", "retention", "correction"])
    for row in rows:
        row["attempt"] += 1000
        if not row["skipped"]:
            row["routed_optimizer_step"] += 850
    save(tmp_path, rows)
    report = summarize_training(tmp_path)
    window, = report["optimizer_windows"]
    assert window["status"] == "partial"
    assert (window["first_attempt"], window["last_attempt"]) == (1001, 1005)
    assert (window["first_optimizer_step"], window["last_optimizer_step"]) == (851, 853)
    assert window["correction_fraction"] == pytest.approx(2 / 3)
    assert window["retention_fraction"] == pytest.approx(1 / 3)
    assert window["skip_fraction"] == pytest.approx(2 / 5)
    assert report["totals"]["inferences"] == 5


def test_length_and_losses_include_only_their_observed_populations(tmp_path):
    rows = records(["correction", "correction", "retention", "retention", "skip", "correction"])
    rows[0].update(positive_loss=2., negative_loss=3., response_words=10,
        alignment={"n_response_tokens": 20})
    rows[1].update(positive_loss=4.)
    rows[2].update(positive_objective="reference_kl", positive_loss=.02, positive_reference_kl=.2)
    rows[3].update(positive_objective="nll_protected_kl", positive_loss=1.5,
        weighted_reference_kl=.04, positive_reference_kl=.4)
    rows[4].update(response_words=30)
    # A selected correction route can skip: do not count its loss or route as an update.
    rows[5].update(skipped=True, reason="no_aligned_negative_tokens", positive_loss=1000.)
    save(tmp_path, rows)
    report = summarize_training(tmp_path)
    window, = report["inference_windows"]
    assert (window["correction_updates"], window["retention_updates"], window["skipped"]) == (2, 2, 2)
    assert window["skip_reason_counts"] == {"abstention": 1, "no_aligned_negative_tokens": 1}
    assert window["response_statistics"]["response_words"] == {
        "observed_inferences": 2, "unavailable_inferences": 4, "mean": 20.}
    assert window["response_statistics"]["response_tokens"]["mean"] == 20
    loss = window["loss_statistics"]
    assert loss["correction"]["scalars"]["positive_nll"]["mean"] == 3
    assert loss["correction"]["scalars"]["negative_nll"]["unavailable_updates"] == 1
    assert loss["retention"]["scalars"]["reference_kl"]["mean"] == pytest.approx(.3)
    assert loss["retention"]["scalars"]["weighted_reference_kl"]["mean"] == pytest.approx(.03)
    assert loss["retention"]["scalars"]["positive_nll"]["mean"] == 1.5


@pytest.mark.parametrize("tail", [b'{"attempt":', b'{"attempt":  ', b'{"text":"abc',
    b'{"text":"abc\\', b'{"text":"\\u12', b'{"x":nul', b'{"x":1e+', b'{"x":1.',
    '{"text":"中'.encode()[:-1]])
def test_unfinished_final_record_is_ignored_then_included_after_completion(tmp_path, tail):
    rows = records(["correction", "retention"])
    save(tmp_path, rows[:1], tail)
    report = summarize_training(tmp_path)
    assert report["totals"]["inferences"] == 1
    assert report["source"]["ignored_incomplete_tail_line"] == 2
    # Refreshing uses the newly completed history, without duplicating windows.
    save(tmp_path, rows)
    refreshed = summarize_training(tmp_path)
    assert refreshed["totals"]["inferences"] == 2
    assert refreshed["source"]["ignored_incomplete_tail_line"] is None


def test_valid_final_record_without_newline_is_included(tmp_path):
    rows = records(["correction", "skip"])
    save(tmp_path, rows[:1], json.dumps(rows[1]).encode())
    assert summarize_training(tmp_path)["totals"]["inferences"] == 2


@pytest.mark.parametrize("bad", [b'{"attempt":\n', b'{broken}\n', b'{broken}', b'{"x": nope}',
    b'{"x": 1,}', b'{"x": "bad\\x', b'{"x": NaN}', b'{"x": "\xff"}', b'[]', b'{"x": nul '])
def test_other_bad_rows_are_errors_even_when_last(tmp_path, bad):
    save(tmp_path, records(["skip"]), bad)
    with pytest.raises(ValueError, match=r"steps.jsonl:2:"):
        summarize_training(tmp_path)


def test_broken_middle_row_is_never_silently_dropped(tmp_path):
    rows = records(["correction", "retention"])
    save(tmp_path, rows[:1], b'{"attempt":\n' + json.dumps(rows[1]).encode() + b"\n")
    with pytest.raises(ValueError, match=r"steps.jsonl:2: invalid JSON"):
        summarize_training(tmp_path)


@pytest.mark.parametrize("field,value,message", [
    ("attempt", 1, "consecutive"), ("routed_optimizer_step", 1, "consecutive and unique"),
    ("routed_optimizer_step", 3, "consecutive and unique"), ("skipped", "false", "boolean"),
    ("positive_loss", "bad", "finite"), ("response_words", -1, "nonnegative"),
    ("alignment", [], "object"),
])
def test_invalid_schema_and_shared_optimizer_steps_are_rejected(tmp_path, field, value, message):
    rows = records(["correction", "retention"])
    rows[1][field] = value
    save(tmp_path, rows)
    with pytest.raises(ValueError, match=message):
        summarize_training(tmp_path)


def test_batch_end_counters_cannot_substitute_for_independent_update_ids(tmp_path):
    rows = records(["retention", "retention"])
    for row in rows:
        row.pop("routed_optimizer_step")
        row["optimizer_step"] = 1
    save(tmp_path, rows)
    with pytest.raises(ValueError, match="lacks routed_optimizer_step"):
        summarize_training(tmp_path)


def test_serial_updates_use_global_step_when_no_batch_metadata(tmp_path):
    rows = records(["correction", "skip", "retention"])
    for row in rows:
        row.pop("routed_optimizer_step", None)
        row.pop("optimizer_step", None)
    save(tmp_path, rows)
    report = summarize_training(tmp_path)
    assert report["optimizer_update_identifier"] == "global_step"
    assert report["totals"]["optimizer_updates"] == 2


def test_cli_report_roundtrip_is_read_only_and_preserves_previous_report_on_error(tmp_path):
    train, output = tmp_path / "train", tmp_path / "report"
    train.mkdir()
    path = save(train, records(["correction"] * 100 + ["skip"] * 3))
    original = path.read_bytes()
    script = Path(__file__).resolve().parents[1] / "run" / "summarize_spancalib_training.py"
    result = subprocess.run([sys.executable, str(script), "--train-dir", str(train), "--output-dir", str(output)],
        cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["inferences"] == 103
    assert path.read_bytes() == original
    assert set(p.name for p in output.iterdir()) == {
        "summary.json", "summary.md", "inference_windows.csv", "optimizer_windows.csv"}
    with (output / "optimizer_windows.csv").open(encoding="utf-8", newline="") as stream:
        full, tail = list(csv.DictReader(stream))
    assert full["correction_denominator"] == "100"
    assert tail["skip_denominator"] == "3"
    assert tail["correction_fraction"] == ""
    assert json.loads(tail["skip_reason_counts_json"]) == {"abstention": 3}
    reports = {p.name: p.read_bytes() for p in output.iterdir()}
    path.write_bytes(original + b"{invalid}\n")
    with pytest.raises(SystemExit) as error:
        main(["--train-dir", str(train), "--output-dir", str(output)])
    assert error.value.code == 1
    assert reports == {p.name: p.read_bytes() for p in output.iterdir()}


def test_report_can_wait_for_not_yet_created_training_log(tmp_path):
    train, output = tmp_path / "not_started", tmp_path / "report"
    summary = summarize_training(train)
    assert summary["source"]["status"] == "waiting_for_steps"
    assert summary["totals"]["inferences"] == 0
    write_reports(summary, output)
    assert not train.exists()
    assert "Waiting for steps.jsonl" in (output / "summary.md").read_text(encoding="utf-8")
