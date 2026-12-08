import pytest
import torch

from mvpg_run.claim_feedback.optimization import commit_response_batch, response_direction


def test_batch_modulates_locally_and_audits_one_shared_adamw_delta():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
    correction = response_direction([parameter], parameter[0], parameter.sum())
    retention = response_direction([parameter], -parameter[0], None)
    skipped = response_direction([parameter], None, None)

    assert correction.stats["projection_applied"]
    assert correction.stats["positive_dot"] <= 0
    assert correction.stats["correction_dot"] > 0
    assert correction.direction[0].tolist() == pytest.approx([-0.5, 1.0])
    assert skipped.direction is None
    assert torch.count_nonzero(parameter).item() == 0
    assert parameter.grad is None
    assert not optimizer.state

    result = commit_response_batch([parameter], [correction, skipped, retention],
        optimizer=optimizer, lr=0.1, max_update_norm=0.01)

    assert result["optimizer_state_advanced"] and not result["skipped"]
    assert result["direction_count"] == 2
    assert optimizer.state[parameter]["step"].item() == 1
    assert optimizer.state[parameter]["exp_avg"].tolist() == pytest.approx([-0.025, -0.05])
    assert 0 < result["actual_update_norm"] <= 0.01
    correction_audit, skipped_audit, retention_audit = result["sample_audits"]
    assert correction_audit["actual_positive_dot"] == pytest.approx(parameter[0].item())
    assert not correction_audit["positive_guard_satisfied"]
    assert correction_audit["actual_correction_sign_ok"]
    assert skipped_audit == {}
    assert retention_audit["positive_guard_satisfied"]


def test_exact_batch_cancellation_does_not_advance_adamw():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
    proposals = [response_direction([parameter], sign * parameter.sum(), None)
                 for sign in (1.0, -1.0)]

    result = commit_response_batch([parameter], proposals,
        optimizer=optimizer, lr=0.1, max_update_norm=0.01)

    assert result["skipped"] and result["reason"] == "zero_direction"
    assert result["sample_audits"] == [{}, {}]
    assert not optimizer.state
    assert parameter.item() == 1.0


def test_retention_batch_projects_momentum_against_mean_kl_gradient():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
    parameter.grad = torch.tensor([-4.0, 4.0], dtype=parameter.dtype)
    optimizer.step()
    original = parameter.detach().clone()
    proposals = [response_direction([parameter], parameter[0] + sign * 2.0 * parameter[1], None)
                 for sign in (-1.0, 1.0)]

    result = commit_response_batch([parameter], proposals, optimizer=optimizer, lr=0.1,
        max_update_norm=0.001, protect_mean_positive=True)

    assert result["optimizer_state_advanced"] and not result["skipped"]
    assert optimizer.state[parameter]["step"].item() == 2
    assert result["optimizer_proposal_positive_dot"] > 0.0
    assert result["optimizer_proposal_projected"] and result["positive_guard_satisfied"]
    delta = (parameter.detach() - original).tolist()
    assert delta[0] <= 0.0
    assert result["actual_positive_dot"] == pytest.approx(delta[0])
    assert 0 < result["actual_update_norm"] <= 0.001
    assert [audit["positive_guard_satisfied"] for audit in result["sample_audits"]] == [False, True]


def test_mean_positive_guard_rejects_correction_directions_before_mutation():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
    proposal = response_direction([parameter], parameter[0], parameter[1])
    assert proposal.direction is not None

    with pytest.raises(ValueError, match="positive-only"):
        commit_response_batch([parameter], [proposal], optimizer=optimizer, lr=0.1,
            max_update_norm=0.001, protect_mean_positive=True)

    assert not optimizer.state
    assert torch.count_nonzero(parameter).item() == 0


@pytest.mark.parametrize("protect_mean_positive", [False, True])
def test_unrepresentable_batch_update_rolls_back_optimizer(protect_mean_positive):
    parameter = torch.nn.Parameter(torch.full((1,), 1e20))
    old_value = parameter.detach().clone()
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
    proposal = response_direction([parameter], parameter.sum(), None)

    result = commit_response_batch([parameter], [proposal],
        optimizer=optimizer, lr=0.1, max_update_norm=0.01, protect_mean_positive=protect_mean_positive)

    assert result["skipped"] and result["reason"] == "zero_actual_update"
    assert not result["optimizer_state_advanced"]
    assert result["sample_audits"] == [{}]
    assert not optimizer.state
    assert torch.equal(parameter, old_value)
