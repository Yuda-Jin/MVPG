import json

import pytest

from mvpg_run.claim_feedback.routing_windows import RoutingWindowRecorder
from mvpg_run.claim_feedback.training_diagnostics import named_training_scalars


def event(attempt, route, **values):
    return dict(attempt=attempt, update_branch=route, feedback_routing="split_nll_kl",
                skipped=route == "skip", **values)


def test_loss_windows_are_route_specific_and_do_not_fill_missing_values(tmp_path):
    recorder = RoutingWindowRecorder(tmp_path, start_attempt=1000, window_size=4)
    rows = [event(1001, "correction", positive_loss=2., negative_loss=3.,
                  positive_loss_after=1.5, negative_loss_after=3.5),
            event(1002, "retention", positive_objective="reference_kl", positive_loss=.02,
                  positive_reference_kl=.2, positive_reference_kl_after=.15),
            event(1003, "correction", positive_loss=4.), event(1004, "skip")]
    recorder.rebuild(rows)
    summary = recorder.summary()
    window = summary["complete_windows"][0]
    loss = window["loss_statistics"]
    assert window["counts"]["correction_updates"] == 2
    assert loss["correction"]["scalars"]["positive_nll"]["mean"] == 3.
    assert loss["correction"]["scalars"]["negative_nll"]["observed_updates"] == 1
    assert loss["correction"]["scalars"]["negative_nll"]["unavailable_updates"] == 1
    assert loss["retention"]["scalars"]["reference_kl"]["mean"] == .2
    assert loss["retention"]["scalars"]["weighted_reference_kl"]["mean"] == .02
    assert loss["retention"]["scalars"]["reference_kl_delta"]["mean"] == pytest.approx(-.05)
    assert len((tmp_path / "routing_windows.jsonl").read_text().splitlines()) == 1
    restored = RoutingWindowRecorder(tmp_path, start_attempt=1000, window_size=4)
    assert restored.rebuild(rows) == summary
    restored.record(event(1005, "skip"))
    assert restored.summary()["partial_window"]["denominator"] == 1
    assert len((tmp_path / "routing_windows.jsonl").read_text().splitlines()) == 2


def test_missing_or_nonfinite_loss_is_never_fabricated():
    assert named_training_scalars({}) == {}
    with pytest.raises(ValueError, match="finite"):
        named_training_scalars({"positive_loss": float("nan")})
