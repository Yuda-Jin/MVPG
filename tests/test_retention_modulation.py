import pytest
import torch

from mvpg_run.claim_feedback.optimization import retention_step


@pytest.mark.parametrize("kl_gradient,expected,projected", [
    ((-2., 3.), (1., .3), True),
    ((2., 3.), (1.2, .3), False),
    ((-2., 0.), (1., 0.), True),
    ((0., 3.), (1., .3), False),
    ((0., 0.), (1., 0.), False),
])
def test_retention_preserves_nll_and_removes_only_conflicting_kl(kl_gradient, expected, projected):
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=0)
    result = retention_step([parameter], parameter[0] + 1,
        (parameter * parameter.new_tensor(kl_gradient)).sum() + 2,
        optimizer=optimizer, lr=.01, kl_coefficient=.1, max_update_norm=.001)
    # AdamW's first moment records the exact modulated gradient, before its
    # coordinatewise preconditioning and actual-displacement guard.
    assert optimizer.state[parameter]["exp_avg"].tolist() == pytest.approx([x * .1 for x in expected])
    assert result["kl_projection_applied"] is projected
    assert not result["skipped"]
    assert result["actual_positive_dot"] <= 0
    assert result["actual_update_norm"] <= .001
    assert result["kl_nll_dot_after"] >= 0
    assert result["positive_loss"] == 1
    assert result["positive_reference_kl"] == 2
    assert result["weighted_reference_kl"] == .2
    assert result["negative_loss"] is None


def test_zero_nll_gradient_preserves_kl():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=0)
    result = retention_step([parameter], parameter.sum() * 0 + 1, parameter[1] + 2,
        optimizer=optimizer, lr=.01, kl_coefficient=.1, max_update_norm=.001)
    assert not result["skipped"]
    assert parameter[0] == 0 and parameter[1] < 0
    assert result["actual_positive_dot"] == 0


def test_adamw_momentum_cannot_overturn_nll_protection():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=0)
    parameter.grad = torch.tensor([-10., 1.], dtype=parameter.dtype)
    optimizer.step()
    old = parameter.detach().clone()
    result = retention_step([parameter], parameter[0] + 1, parameter[1] + 2,
        optimizer=optimizer, lr=.01, kl_coefficient=.1, max_update_norm=.001)
    assert result["optimizer_proposal_positive_dot"] > 0
    assert result["optimizer_proposal_projected"]
    assert not result["skipped"]
    assert parameter[0] <= old[0]
    assert result["actual_positive_dot"] <= 0


def test_near_zero_conflicting_protection_skips_without_changing_optimizer():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=0)
    result = retention_step([parameter], parameter[0] * 1e-8 + 1, -parameter[0] + 2,
        optimizer=optimizer, lr=.01, kl_coefficient=.1, max_update_norm=.001)
    assert result["skipped"] and result["reason"] == "near_zero_protection"
    assert not optimizer.state and torch.count_nonzero(parameter) == 0
