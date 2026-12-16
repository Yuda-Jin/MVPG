"""Check the optimizer input, applied displacement and rollback independently."""
import torch

from mvpg_run.claim_feedback.optimization import response_step


def test_aggregate_cfc():
    for negative in ([3., 4.], [-3., 4.], [1., 0.]):
        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([p], lr=.002, weight_decay=0.)
        g = torch.tensor(negative)
        result = response_step([p], p[0], p @ g, mode="cfc",
                               optimizer=opt, lr=.002, max_update_norm=.001)
        if negative == [1., 0.]:
            assert result["skipped"] and not opt.state and not p.count_nonzero()
            continue
        assert not result["skipped"] and result["beta_used"] == 0
        torch.testing.assert_close(opt.state[p]["exp_avg"], -.1*g)
        assert p[0] <= 0 and p @ g > 0 and p.norm() <= .001
        assert result["optimizer_proposal_projected"] == (negative[0] > 0)


if __name__ == "__main__":
    test_aggregate_cfc()
