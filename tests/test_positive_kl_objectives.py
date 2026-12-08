"""Positive-anchor KL must leave negative-token objectives unchanged."""
import unittest

import torch

from mvpg_run.claim_feedback.optimization import masked_objectives, response_step


def unit(label, indices, weight=1.):
    return {"claim_id": str(indices), "label": label, "weight": weight, "token_indices": indices}


class PositiveKLObjectiveTests(unittest.TestCase):
    def test_kl_uses_only_positive_anchors_with_original_claim_normalization(self):
        nll = torch.tensor([3., 7., 11., 17., 23.], dtype=torch.float64, requires_grad=True)
        kl = torch.tensor([.2, .6, 1., 19., 29.], dtype=torch.float64, requires_grad=True)
        positive, negative, stats = masked_objectives(nll, [
            unit("+", [0, 1]), unit("+", [2], 3.), unit("-", [3, 4])], positive_token_loss=kl)
        self.assertAlmostEqual(positive.item(), .85)
        self.assertAlmostEqual(negative.item(), 20.)
        pos_kl_grad, pos_nll_grad = torch.autograd.grad(positive, [kl, nll], retain_graph=True, allow_unused=True)
        self.assertIsNone(pos_nll_grad)
        torch.testing.assert_close(pos_kl_grad, torch.tensor([.125, .125, .75, 0., 0.], dtype=kl.dtype))
        neg_nll_grad, neg_kl_grad = torch.autograd.grad(negative, [nll, kl], allow_unused=True)
        self.assertIsNone(neg_kl_grad)
        torch.testing.assert_close(neg_nll_grad, torch.tensor([0., 0., 0., .5, .5], dtype=nll.dtype))
        self.assertEqual((stats['positive_tokens'], stats['negative_tokens']), (3, 2))

    def test_override_validates_response_shape_dtype_and_finiteness(self):
        for value in (torch.ones(3), torch.ones(2, 1), torch.ones(2, dtype=torch.int64),
                      torch.tensor([0., float('nan')]), [0., 0.]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                masked_objectives(torch.ones(2), [], positive_token_loss=value)

    def test_zero_reference_kl_allows_first_correction_then_projects_later_conflict(self):
        p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        optimizer = torch.optim.AdamW([p], lr=.02, weight_decay=0.)
        def objectives():
            zero = p[0] * 0
            logits = torch.stack((torch.stack((p.sum(), zero)),
                                  torch.stack((p[0] + 2*p[1], zero))))
            logq = logits.log_softmax(-1)
            reference = torch.full_like(logq, .5)
            kl = (reference * (reference.log() - logq)).sum(-1)
            nll = -logq[:, 0]
            return masked_objectives(nll, [unit('+', [0]), unit('-', [1])], positive_token_loss=kl)[:2]
        positive, negative = objectives()
        self.assertEqual(positive.item(), 0.)
        first = response_step([p], positive, negative, lr=.02, max_update_norm=.01, optimizer=optimizer)
        self.assertFalse(first['skipped'])
        self.assertEqual(first['positive_gradient_norm'], 0.)
        self.assertFalse(first['protection_active'])
        positive, negative = objectives()
        second = response_step([p], positive, negative, lr=.02, max_update_norm=.01, optimizer=optimizer)
        self.assertFalse(second['skipped'])
        self.assertGreater(second['positive_gradient_norm'], 0.)
        self.assertTrue(second['projection_applied'])
        self.assertTrue(second['positive_guard_satisfied'])
        self.assertTrue(torch.isfinite(p).all())


if __name__ == '__main__':
    unittest.main()
