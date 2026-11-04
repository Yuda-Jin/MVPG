"""Stateful optimizer proposals must obey the actual response-step contract."""

import copy

import pytest
import torch

from mvpg_run.claim_feedback.optimization import response_step


def adam(parameters, lr=.01):
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)


def assert_state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_state_equal(left, right)
    else:
        assert actual == expected


def test_adamw_is_a_real_preconditioned_step_and_advances_moments():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = adam([p])
    stats = response_step([p], None, p[0] + 100 * p[1], mode="negative",
                          lr=.01, optimizer=optimizer, max_update_norm=10)
    assert not stats["skipped"] and stats["optimizer_state_advanced"]
    # AdamW's first step uses normalized coordinate gradients, unlike raw SGD.
    torch.testing.assert_close(p, torch.tensor([.01, .01], dtype=p.dtype))
    assert optimizer.state[p]["step"].item() == 1
    torch.testing.assert_close(optimizer.state[p]["exp_avg"],
                               torch.tensor([-.1, -10.], dtype=p.dtype))
    assert p.grad is None


def test_adamw_preconditioning_is_checked_after_the_input_projection():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = adam([p], lr=.1)
    # The raw current direction [-100, 1] already protects [1, 2], but the
    # adaptive [-.1, .1] proposal violates it. Its actual delta must be repaired.
    stats = response_step([p], p[0] + 2 * p[1], -100 * p[0] + p[1],
                          mode="project_only", lr=.1, optimizer=optimizer)
    assert not stats["skipped"]
    assert not stats["projection_applied"]
    assert stats["optimizer_proposal_positive_dot"] > 0
    assert stats["optimizer_proposal_projected"]
    assert stats["actual_positive_dot"] <= 0
    assert stats["actual_correction_dot"] > 0
    assert (p[0] + 2 * p[1]).item() <= 0
    assert (-100 * p[0] + p[1]).item() > 0


def test_stale_adam_momentum_cannot_reverse_current_negative_correction():
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    optimizer = adam([p])
    first = response_step([p], None, -100 * p.sum(), lr=.01, optimizer=optimizer)
    assert not first["skipped"]
    before = p.detach().clone()
    second = response_step([p], None, p.sum(), lr=.01, optimizer=optimizer)
    assert not second["skipped"]
    assert second["optimizer_proposal_correction_dot"] < 0
    assert second["optimizer_correction_fallback"]
    assert second["actual_correction_dot"] > 0
    assert p.item() > before.item()
    assert optimizer.state[p]["step"].item() == 2


def test_nonfinite_optimizer_candidate_restores_parameters_moments_and_counter(monkeypatch):
    p = torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.float64))
    optimizer = adam([p])
    response_step([p], None, p.sum(), lr=.01, optimizer=optimizer)
    before = p.detach().clone()
    state = copy.deepcopy(optimizer.state_dict())
    old_grad = torch.ones_like(p)
    p.grad = old_grad
    real_step = optimizer.step

    def corrupt():
        real_step()
        with torch.no_grad():
            p[0] = float("nan")

    monkeypatch.setattr(optimizer, "step", corrupt)
    with pytest.raises(ValueError, match="nonfinite AdamW candidate"):
        response_step([p], None, p.sum(), lr=.01, optimizer=optimizer)
    torch.testing.assert_close(p, before, rtol=0, atol=0)
    assert_state_equal(optimizer.state_dict(), state)
    assert p.grad is old_grad


def test_nonfinite_candidate_moment_state_also_rolls_back(monkeypatch):
    p = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    optimizer = adam([p])
    real_step = optimizer.step

    def corrupt():
        real_step()
        optimizer.state[p]["exp_avg_sq"].fill_(float("inf"))

    monkeypatch.setattr(optimizer, "step", corrupt)
    with pytest.raises(ValueError, match="candidate state"):
        response_step([p], None, p.sum(), lr=.01, optimizer=optimizer)
    assert not optimizer.state
    assert p.item() == 1


@pytest.mark.parametrize("kind", ["none", "opposition", "constant"])
def test_skipped_objective_never_advances_optimizer_state(kind):
    p = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
    optimizer = adam([p])
    if kind == "none":
        positive = negative = None
    elif kind == "opposition":
        positive = negative = p.sum()
    else:
        positive, negative = torch.tensor(1.), None
    before = p.detach().clone()
    stats = response_step([p], positive, negative, lr=.01, optimizer=optimizer)
    assert stats["skipped"]
    assert not optimizer.state
    torch.testing.assert_close(p, before)


def test_small_float32_cap_overshoot_does_not_automatically_halve_the_step():
    p = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
    optimizer = adam([p], lr=.002)
    stats = response_step([p], None, p.sum(), lr=.002, optimizer=optimizer,
                          max_update_norm=.0001)
    assert not stats["skipped"]
    assert .000095 < stats["actual_update_norm"] <= .0001
    assert stats["rounding_backoffs"] >= 1
    assert stats["actual_correction_dot"] > 0


def test_unrepresentable_adamw_proposal_does_not_leave_a_fake_optimizer_step():
    p = torch.nn.Parameter(torch.tensor([1000.], dtype=torch.bfloat16))
    optimizer = adam([p], lr=1e-6)
    stats = response_step([p], None, p.float().sum(), lr=1e-6, optimizer=optimizer)
    assert stats["skipped"] and stats["reason"] == "zero_actual_update"
    assert not optimizer.state
    assert p.item() == 1000


def test_optimizer_resume_reproduces_the_next_projected_step_exactly():
    p = torch.nn.Parameter(torch.tensor([.3, -.2], dtype=torch.float64))
    optimizer = adam([p])

    def update(parameter, opt, scale):
        positive = parameter[0]
        negative = scale * parameter[0] + 2 * parameter[1]
        return response_step([parameter], positive, negative, lr=.01,
                             optimizer=opt, max_update_norm=.01)

    for scale in (2., .3):
        assert not update(p, optimizer, scale)["skipped"]
    checkpoint_parameter = p.detach().clone()
    checkpoint_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_stats = update(p, optimizer, 3.)
    expected_parameter = p.detach().clone()
    expected_optimizer = copy.deepcopy(optimizer.state_dict())

    q = torch.nn.Parameter(checkpoint_parameter)
    resumed = adam([q])
    resumed.load_state_dict(checkpoint_optimizer)
    actual_stats = update(q, resumed, 3.)
    assert not actual_stats["skipped"]
    torch.testing.assert_close(q, expected_parameter, rtol=0, atol=0)
    assert_state_equal(resumed.state_dict(), expected_optimizer)
    for key in ("actual_update_norm", "actual_correction_dot", "actual_positive_dot"):
        assert actual_stats[key] == expected_stats[key]


def test_unprotected_fixed_control_does_not_claim_actual_preservation():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = adam([p])
    stats = response_step([p], p[0], 2 * p[0] + p[1], mode="fixed",
                          lr=.01, optimizer=optimizer)
    assert not stats["skipped"]
    assert stats["actual_positive_dot"] > 0
    assert not stats["positive_guard_satisfied"]
    assert not stats["optimizer_proposal_projected"]


def test_optimizer_must_own_the_same_parameters_and_use_the_recorded_lr():
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    q = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    for optimizer, message in ((adam([q]), "own exactly"), (adam([p], lr=.1), "learning rates"),
                               (torch.optim.SGD([p], lr=.01), "torch.optim.AdamW")):
        with pytest.raises(ValueError, match=message):
            response_step([p], None, p.sum(), lr=.01, optimizer=optimizer)
        assert p.item() == 0 and q.item() == 0
        assert not optimizer.state


def test_legacy_manual_sgd_path_remains_unchanged():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    stats = response_step([p], 5 + p[0], 5 + p[0] + 2 * p[1], lr=.1, beta=.25)
    assert not stats["skipped"]
    torch.testing.assert_close(p, torch.tensor([-.025, .2], dtype=p.dtype))
    assert "optimizer" not in stats
