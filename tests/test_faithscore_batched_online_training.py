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


class SplitBatchBackend(BatchBackend):
    def __init__(self, fail_on_kl_batch=None):
        super().__init__()
        self.fail_on_kl_batch = fail_on_kl_batch
        self.batch_forwards = []

    def generate_batch(self, sources, **kwargs):
        self.batch_forwards.append([])
        return super().generate_batch(sources, **kwargs)

    def _record_forward(self, kind, record):
        self.batch_forwards[-1].append((kind, record["id"], self.model.weight.detach().clone()))

    def token_nll(self, record, ids, **kwargs):
        self._record_forward("correction", record)
        return super().token_nll(record, ids, **kwargs)

    def token_nll_and_reference_kl(self, record, ids, **kwargs):
        self._record_forward("retention", record)
        if len(self.batch_forwards) == self.fail_on_kl_batch:
            raise RuntimeError("intentional interruption after correction")
        nll = Backend.token_nll(self, record, ids, **kwargs)
        return nll, self.model.weight[0].square()


class CompleteBatchFeedback(Feedback):
    def feedback_batch(self, generated):
        return [self(row) for row in generated]


def train_split(backend, root, positive_only_ids, **kwargs):
    return train_online(backend, records(4), CompleteBatchFeedback(positive_only_ids), root,
        max_attempts=8, budget_unit="attempts", checkpoint_every=2,
        feedback_routing="split_nll_kl", optimizer_name="adamw", rollout_batch_size=4,
        batch_update_schedule="split_routed", lr=.01, max_update_norm=.01,
        audit_loss_change=True, routing_window_size=4, **kwargs)


def test_split_routed_schedule_is_opt_in():
    from run.train_faithscore_online import build_parser

    required = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
    parser = build_parser()
    assert parser.parse_args(required).batch_update_schedule == "shared"
    assert parser.parse_args(required + ["--batch-update-schedule", "split_routed"]).batch_update_schedule == "split_routed"
    assert parser.parse_args(required + ["--batch-update-schedule", "per_sample_routed"]).batch_update_schedule == "per_sample_routed"


@pytest.mark.parametrize("positive_only_ids", [{"0", "3"}, {"0", "2", "3"}])
def test_split_routed_corrects_each_answer_before_grouped_kl(tmp_path, positive_only_ids):
    backend = SplitBatchBackend()
    manifest = train_split(backend, tmp_path, positive_only_ids)
    n_corrections = 4 - len(positive_only_ids)
    steps_per_batch = n_corrections + 1
    assert manifest["batch_update_schedule"] == "split_routed"
    assert manifest["counts"] == dict(attempted=8, updated=8, skipped=0,
                                      optimizer_steps=2 * steps_per_batch)
    rows = read_rows(tmp_path)
    for batch_index in range(2):
        start = 4 * batch_index
        step_start = steps_per_batch * batch_index
        batch = rows[start:start + 4]
        corrections = [row for row in batch if row["update_branch"] == "correction"]
        retentions = [row for row in batch if row["update_branch"] == "retention"]
        actor = backend.generated_weights[start]
        assert len(corrections) == n_corrections
        assert len(retentions) == len(positive_only_ids)
        assert all(torch.equal(actor, weights) for weights in backend.generated_weights[start:start + 4])
        assert [row["actor_update"] for row in batch] == [step_start] * 4
        assert [row["routed_optimizer_step"] for row in corrections] == list(
            range(step_start + 1, step_start + n_corrections + 1))
        assert [row["routed_optimizer_step"] for row in retentions] == (
            [step_start + steps_per_batch] * len(retentions))
        assert [row["optimizer_step"] for row in batch] == [step_start + steps_per_batch] * 4
        assert [row["optimizer_step_advanced_count"] for row in batch] == [0, 0, 0, steps_per_batch]

        forwards = backend.batch_forwards[batch_index]
        first_forwards = {}
        for kind, record_id, weights in forwards:
            first_forwards.setdefault((kind, record_id), weights)
        assert list(first_forwards) == [(row["update_branch"], row["record_id"])
                                        for row in corrections + retentions]
        before_kl = first_forwards[("retention", retentions[0]["record_id"])]
        assert not torch.equal(actor, before_kl)
        assert all(torch.equal(before_kl, first_forwards[("retention", row["record_id"])]) for row in retentions)
        after_batch = backend.generated_weights[start + 4] if batch_index == 0 else backend.model.weight.detach()
        assert not torch.equal(after_batch, before_kl)
        previous = actor
        for row in corrections:
            own_start = first_forwards[("correction", row["record_id"])]
            assert torch.equal(own_start, previous)
            next_step = row["routed_optimizer_step"] - step_start
            if next_step < n_corrections:
                previous = first_forwards[("correction", corrections[next_step]["record_id"])]
            else:
                previous = before_kl
            assert not torch.equal(own_start, previous)
            for column, index in (("positive", 0), ("negative", 1)):
                assert row[f"{column}_loss_after"] == pytest.approx(float(previous[0, index] ** 2 + 1))
                before_retention = f"{column}_loss_before_retention"
                if next_step == n_corrections:
                    assert row[before_retention] == pytest.approx(float(before_kl[0, index] ** 2 + 1))
                else:
                    assert before_retention not in row
                assert row[f"{column}_loss_after_batch"] == pytest.approx(float(after_batch[0, index] ** 2 + 1))


def test_split_routed_resume_rolls_back_unsealed_corrections(tmp_path):
    positive_only_ids = {"0", "3"}
    expected = SplitBatchBackend()
    full = tmp_path / "full"
    train_split(expected, full, positive_only_ids)
    interrupted = SplitBatchBackend(fail_on_kl_batch=2)
    root = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="intentional interruption after correction"):
        train_split(interrupted, root, positive_only_ids)

    # The first rollout crossed step two, so its complete three-step boundary was sealed.
    pointer = json.loads((root / "latest_checkpoint.json").read_text())
    assert (pointer["attempted"], pointer["updated"], pointer["optimizer_steps"]) == (4, 4, 3)
    assert len(read_rows(root)) == 4
    assert not torch.equal(interrupted.model.weight.detach(), expected.generated_weights[4])

    recovered = SplitBatchBackend()
    result = train_split(recovered, root, positive_only_ids, resume="auto")
    assert result["counts"]["optimizer_steps"] == 6
    assert recovered.generations == expected.generations[4:]
    assert torch.equal(recovered.model.weight, expected.model.weight)

    def final_optimizer_state(directory):
        pointer = json.loads((directory / "latest_checkpoint.json").read_text())
        return torch.load(directory / pointer["path"] / "optimizer_state.pt", weights_only=True)

    uninterrupted, resumed = final_optimizer_state(full), final_optimizer_state(root)
    assert uninterrupted["param_groups"] == resumed["param_groups"]
    assert uninterrupted["state"].keys() == resumed["state"].keys()
    for index, state in uninterrupted["state"].items():
        assert float(state["step"]) == 6
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key], resumed["state"][index][key])


def train_per_sample(backend, root, **kwargs):
    return train_online(backend, records(4), CompleteBatchFeedback({"0", "3"}), root,
        max_attempts=8, budget_unit="attempts", checkpoint_every=4,
        feedback_routing="split_nll_kl", optimizer_name="adamw", rollout_batch_size=4,
        batch_update_schedule="per_sample_routed", lr=.01, max_update_norm=.01,
        audit_loss_change=True, routing_window_size=4, **kwargs)


def test_per_sample_routed_recomputes_and_updates_each_answer_in_original_order(tmp_path):
    backend = SplitBatchBackend()
    manifest = train_per_sample(backend, tmp_path)
    assert manifest["counts"] == dict(attempted=8, updated=8, skipped=0, optimizer_steps=8)
    assert manifest["batch_update_schedule"] == "per_sample_routed"
    rows = read_rows(tmp_path)
    assert [row["routed_optimizer_step"] for row in rows] == list(range(1, 9))
    assert [row["optimizer_step_advanced_count"] for row in rows] == [0, 0, 0, 4] * 2
    for batch_index in range(2):
        batch = rows[batch_index * 4:batch_index * 4 + 4]
        first_forwards = {}
        for kind, record_id, weights in backend.batch_forwards[batch_index]:
            first_forwards.setdefault((kind, record_id), weights)
        assert list(first_forwards) == [(row["update_branch"], row["record_id"]) for row in batch]
        values = list(first_forwards.values())
        assert all(not torch.equal(left, right) for left, right in zip(values, values[1:]))
    for row in rows:
        assert row["actual_positive_dot"] <= 0
        assert row["positive_loss_after_batch"] is not None
        if row["update_branch"] == "retention":
            assert row["positive_objective"] == "nll_protected_kl"
            assert row["positive_loss"] > row["positive_reference_kl"]
            assert row["weighted_reference_kl"] == pytest.approx(.1 * row["positive_reference_kl"])
            assert row["weighted_reference_kl_after"] == pytest.approx(.1 * row["positive_reference_kl_after"])
            assert row["positive_loss_after"] < row["positive_loss"]
            assert row["effective_max_update_norm"] == .001
            assert row["positive_reference_kl_after_batch"] is not None
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["signature"]["batch_update_schedule"] == "per_sample_routed"
    assert plan["settings"]["answer_routing"]["retention_nll_coefficient"] == 1


@pytest.mark.parametrize("retention_objective", [None, "reference_kl"])
def test_per_sample_resume_replays_interrupted_batch_and_preserves_moments(tmp_path, retention_objective):
    expected = SplitBatchBackend()
    train_per_sample(expected, tmp_path / "full", retention_objective=retention_objective)
    interrupted = SplitBatchBackend(fail_on_kl_batch=2)
    root = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="intentional interruption"):
        train_per_sample(interrupted, root, retention_objective=retention_objective)
    pointer = json.loads((root / "latest_checkpoint.json").read_text())
    assert pointer["attempted"] == pointer["optimizer_steps"] == 4
    recovered = SplitBatchBackend()
    result = train_per_sample(recovered, root, resume="auto", retention_objective=retention_objective)
    assert result["counts"]["optimizer_steps"] == 8
    assert recovered.generations == expected.generations[4:]
    assert torch.equal(recovered.model.weight, expected.model.weight)
    states = []
    for directory in (tmp_path / "full", root):
        pointer = json.loads((directory / "latest_checkpoint.json").read_text())
        states.append(torch.load(directory / pointer["path"] / "optimizer_state.pt", weights_only=True))
    for index, state in states[0]["state"].items():
        assert float(state["step"]) == 8
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key], states[1]["state"][index][key])


def test_per_sample_skips_do_not_advance_optimizer(tmp_path):
    result = train_online(BatchBackend(), records(4), BatchFeedback({"0"}), tmp_path,
        max_attempts=8, budget_unit="attempts", feedback_routing="split_nll_kl",
        optimizer_name="adamw", rollout_batch_size=4, batch_update_schedule="per_sample_routed",
        lr=.01, max_update_norm=.01)
    assert result["counts"] == dict(attempted=8, updated=6, skipped=2, optimizer_steps=6)
    assert [row["routed_optimizer_step"] for row in read_rows(tmp_path) if not row["skipped"]] == list(range(1, 7))


def test_per_sample_reference_kl_uses_no_student_nll_gradient_and_no_grouped_step(tmp_path):
    class PureKLBackend(SplitBatchBackend):
        def token_nll_and_reference_kl(self, record, ids, **kwargs):
            _, kl = super().token_nll_and_reference_kl(record, ids, **kwargs)
            # Make the unused NLL oppose KL. Any NLL backprop would fail here,
            # rather than letting an aligned toy loss hide an unwanted term.
            nll = 10 - self.model.weight[0].square()
            if torch.is_grad_enabled():
                def forbid_nll_gradient(gradient):
                    raise AssertionError("Pure KL must not differentiate student NLL")
                nll.register_hook(forbid_nll_gradient)
            return nll, kl

    backend = PureKLBackend()
    manifest = train_per_sample(backend, tmp_path, retention_objective="reference_kl")
    assert manifest["counts"] == dict(attempted=8, updated=8, skipped=0, optimizer_steps=8)
    rows = read_rows(tmp_path)
    assert [row["routed_optimizer_step"] for row in rows] == list(range(1, 9))
    for batch_index in range(2):
        first_forwards = {}
        for kind, record_id, weights in backend.batch_forwards[batch_index]:
            first_forwards.setdefault((kind, record_id), weights)
        batch = rows[batch_index * 4:batch_index * 4 + 4]
        assert list(first_forwards) == [(row["update_branch"], row["record_id"]) for row in batch]
        weights = list(first_forwards.values())
        assert all(not torch.equal(left, right) for left, right in zip(weights, weights[1:]))
    for row in rows:
        if row["update_branch"] == "retention":
            assert row["positive_objective"] == "reference_kl"
            assert row["negative_loss"] is None
            assert row["positive_loss"] == pytest.approx(.1 * row["positive_reference_kl"])
            assert row["positive_loss_after"] < row["positive_loss"]
            assert row["actual_positive_dot"] <= 0
            assert row["effective_max_update_norm"] == .001
            assert not row["projection_applied"]
            assert "retention_nll_loss" not in row
        else:
            assert row["positive_objective"] == "nll"
            assert row["negative_loss"] is not None
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["settings"]["answer_routing"]["retention_objective"] == "reference_kl_only"
    assert plan["settings"]["answer_routing"]["retention_nll_coefficient"] == 0
    assert plan["settings"]["optimizer"]["update_policy"] == "per_sample_correction_or_reference_kl_v1"


def test_sealed_per_sample_protocol_cannot_switch_retention_objective(tmp_path):
    train_per_sample(SplitBatchBackend(), tmp_path)
    with pytest.raises(ValueError, match="unchanged protocol"):
        train_per_sample(SplitBatchBackend(), tmp_path, resume="auto", retention_objective="reference_kl")


def test_per_sample_reference_kl_audits_preserve_own_step_before_later_answers(tmp_path):
    backend = SplitBatchBackend()
    train_per_sample(backend, tmp_path, retention_objective="reference_kl")
    rows = read_rows(tmp_path)
    different_audits = 0
    for batch_index in range(2):
        batch = rows[batch_index * 4:batch_index * 4 + 4]
        first_forwards = {}
        for kind, record_id, weights in backend.batch_forwards[batch_index]:
            first_forwards.setdefault((kind, record_id), weights)
        before_steps = list(first_forwards.values())
        after_batch = (backend.generated_weights[4] if batch_index == 0
                       else backend.model.weight.detach())
        for index, row in enumerate(batch):
            if row["update_branch"] != "retention":
                continue
            # The next answer's training forward observes this answer's own
            # committed step, before subsequent answers can alter its KL.
            after_own_step = before_steps[index + 1] if index < 3 else after_batch
            expected_own = float(after_own_step[0].square().mean())
            expected_batch = float(after_batch[0].square().mean())
            assert row["positive_reference_kl_after"] == pytest.approx(expected_own, rel=1e-9, abs=1e-9)
            assert row["positive_reference_kl_after_batch"] == pytest.approx(expected_batch, rel=1e-9, abs=1e-9)
            assert row["positive_loss_after"] == pytest.approx(.1 * expected_own)
            assert row["positive_loss_after_batch"] == pytest.approx(.1 * expected_batch)
            different_audits += abs(expected_own - expected_batch) > 1e-7
    assert different_audits > 0, "The fixture must distinguish own-step from later-answer effects"


def test_retention_objective_is_opt_in_and_requires_routed_feedback(tmp_path):
    from run.train_faithscore_online import build_parser
    args = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
    assert build_parser().parse_args(args).retention_objective is None
    assert build_parser().parse_args(args + ["--retention-objective", "reference_kl"]).retention_objective == "reference_kl"
    with pytest.raises(ValueError, match="requires split_nll_kl"):
        train_online(BatchBackend(), records(4), BatchFeedback(), tmp_path, retention_objective="reference_kl")
    with pytest.raises(ValueError, match="requires per_sample_routed"):
        train_online(BatchBackend(), records(4), BatchFeedback(), tmp_path,
                     feedback_routing="split_nll_kl", retention_objective="nll_protected_kl")
