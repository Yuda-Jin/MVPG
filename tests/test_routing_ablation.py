"""The routing ablation removes retention without changing mixed-answer updates."""
import json

import pytest
import torch

from mvpg_run.claim_feedback.online_training import train_online
from test_faithscore_online_training import records, read_rows
from test_faithscore_batched_online_training import BatchBackend, CompleteBatchFeedback


class NoKLBackend(BatchBackend):
    def token_nll_and_reference_kl(self, *args, **kwargs):
        raise AssertionError("A skipped answer must never execute a KL forward")


def run(backend, root, positive_ids, **kwargs):
    return train_online(backend, records(4), CompleteBatchFeedback(positive_ids), root,
        max_attempts=8, budget_unit="attempts", checkpoint_every_attempts=4,
        checkpoint_every=100, feedback_routing="split_nll_kl", optimizer_name="adamw",
        rollout_batch_size=4, batch_update_schedule="per_sample_routed",
        retention_objective="reference_kl", lr=.002, max_update_norm=.01,
        audit_loss_change=True, routing_window_size=4, **kwargs)


def optimizer(root):
    pointer = json.loads((root / "latest_checkpoint.json").read_text())
    return torch.load(root / pointer["path"] / "optimizer_state.pt", weights_only=True)


def test_all_positive_has_no_forward_no_parameter_or_moment_update(tmp_path):
    backend = NoKLBackend()
    before = backend.model.weight.detach().clone()
    result = run(backend, tmp_path, {"0", "1", "2", "3"}, skip_fully_positive=True)
    assert result["counts"] == dict(attempted=8, updated=0, skipped=8, optimizer_steps=0)
    assert backend.forward_calls == 0
    assert torch.equal(before, backend.model.weight)
    assert optimizer(tmp_path)["state"] == {}
    assert {r["reason"] for r in read_rows(tmp_path)} == {"all_positive_ablation"}
    windows = json.loads((tmp_path / "routing_windows.json").read_text())["complete_windows"]
    assert len(windows) == 2
    assert all(w["counts"]["skipped"] == 4 for w in windows)


def test_mixed_answers_match_main_modulated_training_exactly(tmp_path):
    main, ablation = BatchBackend(), NoKLBackend()
    run(main, tmp_path / "main", set())
    run(ablation, tmp_path / "ablation", set(), skip_fully_positive=True)
    assert torch.equal(main.model.weight, ablation.model.weight)
    for a, b in zip(read_rows(tmp_path / "main"), read_rows(tmp_path / "ablation")):
        for field in ("mode", "projection_applied", "actual_update_norm", "positive_loss", "negative_loss"):
            assert a[field] == b[field]
        assert b["mode"] == "modulated"


def test_skips_preserve_attempt_budget_and_correction_optimizer_count(tmp_path):
    result = run(NoKLBackend(), tmp_path, {"0", "1", "2"}, skip_fully_positive=True)
    assert result["counts"] == dict(attempted=8, updated=2, skipped=6, optimizer_steps=2)
    assert result["routing_counts"]["retention_updates"] == 0
    assert {float(s["step"]) for s in optimizer(tmp_path)["state"].values()} == {2}


def test_resume_preserves_weights_and_rejects_policy_switch(tmp_path):
    full, interrupted = NoKLBackend(), NoKLBackend(fail_at=6)
    run(full, tmp_path / "full", {"0", "1"}, skip_fully_positive=True)
    with pytest.raises(RuntimeError, match="intentional"):
        run(interrupted, tmp_path / "resume", {"0", "1"}, skip_fully_positive=True)
    resumed = NoKLBackend()
    run(resumed, tmp_path / "resume", {"0", "1"}, skip_fully_positive=True, resume="auto")
    assert torch.equal(full.model.weight, resumed.model.weight)
    assert len(read_rows(tmp_path / "resume")) == 8
    with pytest.raises(ValueError):
        run(BatchBackend(), tmp_path / "resume", {"0", "1"}, resume="auto")
