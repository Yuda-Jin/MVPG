import json
from pathlib import Path

import pytest
import torch

from mvpg_run.claim_feedback.online_training import train_online
from test_faithscore_online_training import Backend, Feedback, read_rows, records


class BatchBackend(Backend):
    def generate_batch(self, sources, **kwargs):
        return [self.generate(source, **kwargs) for source in sources]

    def token_nll_and_reference_kl(self, record, ids, **kwargs):
        nll = self.token_nll(record, ids, **kwargs)
        return nll, self.model.weight[0].square()


class BatchFeedback(Feedback):
    def feedback_batch(self, generated):
        return [self(row) if row["id"] != "3" else None for row in generated]


def train(backend, root, **kwargs):
    return train_online(backend, records(4), BatchFeedback({"0"}), root,
        max_attempts=8, budget_unit="attempts", checkpoint_every_attempts=4,
        feedback_routing="split_nll_kl", optimizer_name="adamw", rollout_batch_size=4,
        lr=.01, max_update_norm=.01, audit_loss_change=True, routing_window_size=4, **kwargs)


def test_batched_online_steps_keep_same_actor_until_all_four_answers(tmp_path):
    backend = BatchBackend()
    manifest = train(backend, tmp_path)
    assert manifest["counts"] == dict(attempted=8, updated=6, skipped=2, optimizer_steps=2)
    assert manifest["routing_counts"]["correction_updates"] == 4
    assert manifest["routing_counts"]["retention_updates"] == 2
    assert all(torch.equal(backend.generated_weights[0], value) for value in backend.generated_weights[:4])
    assert all(torch.equal(backend.generated_weights[4], value) for value in backend.generated_weights[4:])
    assert not torch.equal(backend.generated_weights[0], backend.generated_weights[4])
    rows = read_rows(tmp_path)
    assert [row["actor_update"] for row in rows] == [0] * 4 + [1] * 4
    assert [row["attempt"] for row in rows if row["optimizer_step_advanced"]] == [4, 8]
    assert all("positive_loss_after" in row for row in rows if not row["skipped"])
    final = Path(manifest["final_checkpoint"])
    adamw = torch.load(final / "optimizer_state.pt", weights_only=True)
    assert {float(value["step"]) for value in adamw["state"].values()} == {2}


def test_batched_checkpoint_resume_replays_complete_batch(tmp_path):
    expected, interrupted = BatchBackend(), BatchBackend(fail_at=6)
    train(expected, tmp_path / "full")
    root = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="intentional generation interruption"):
        train(interrupted, root)
    pointer = json.loads((root / "latest_checkpoint.json").read_text())
    assert pointer["attempted"] == 4
    assert pointer["updated"] == 3
    assert pointer["optimizer_steps"] == 1
    recovered = BatchBackend()
    result = train(recovered, root, resume="auto")
    assert result["counts"]["optimizer_steps"] == 2
    assert recovered.generations == expected.generations[4:]
    assert torch.equal(recovered.model.weight, expected.model.weight)
