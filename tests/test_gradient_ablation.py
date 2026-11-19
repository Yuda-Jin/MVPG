import unittest
import torch
from mvpg_run.claim_feedback.optimization import response_step


class SignedLossTest(unittest.TestCase):
    def test_fixed_adamw_equals_direct_signed_loss_over_multiple_steps(self):
        p = torch.nn.Parameter(torch.tensor([.4, -.7], dtype=torch.float64))
        q = torch.nn.Parameter(p.detach().clone())
        a = torch.optim.AdamW([p], lr=.002, weight_decay=0.)
        b = torch.optim.AdamW([q], lr=.002, weight_decay=0.)
        for _ in range(4):
            pos = (p[0] + 2 * p[1]).square()
            neg = (3 * p[0] - p[1]).square()
            stats = response_step([p], pos, neg, mode='fixed', lr=.002,
                                  alpha=.8, beta=.6, max_update_norm=100, optimizer=a)
            b.zero_grad()
            loss = .6 * (q[0] + 2*q[1]).square() - .8 * (3*q[0] - q[1]).square()
            loss.backward();b.step()
            torch.testing.assert_close(p,q)
            self.assertFalse(stats['projection_applied'])
            self.assertFalse(stats['optimizer_proposal_projected'])
            self.assertFalse(stats['optimizer_correction_fallback'])
            self.assertEqual(stats['backoffs'],0)

if __name__ == '__main__':unittest.main()
