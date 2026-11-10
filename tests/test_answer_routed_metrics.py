"""Branch-aware metrics must not pool weighted KL into positive NLL trends."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import pytest

from mvpg_run.claim_feedback.metrics import TrainingMetrics


def correction(attempt=1, **kwargs):
    value = dict(attempt=attempt, epoch=0, record_id=str(attempt),
        feedback_routing="split_nll_kl", update_branch="correction", positive_objective="nll",
        skipped=False, reason="updated", branch="both", actual_update_norm=.01,
        positive_loss=.4, positive_loss_after=.3, negative_loss=.7, negative_loss_after=.8,
        positive_gradient_norm=2., negative_gradient_norm=3., elapsed_seconds=1.,
        objectives=dict(positive_tokens=4, negative_tokens=2))
    value.update(kwargs)
    return value


def retention(attempt=2, **kwargs):
    value = dict(attempt=attempt, epoch=0, record_id=str(attempt),
        feedback_routing="split_nll_kl", update_branch="retention", positive_objective="reference_kl",
        skipped=False, reason="updated", branch="positive_only", actual_update_norm=.001,
        positive_loss=.02, positive_loss_after=.01, positive_reference_kl=.2,
        positive_reference_kl_after=.1, negative_loss=None, negative_loss_after=None,
        positive_gradient_norm=.05, negative_gradient_norm=0., elapsed_seconds=2.,
        retention_kl_coefficient=.1, effective_max_update_norm=.001,
        objectives=dict(positive_tokens=6, negative_tokens=0))
    value.update(kwargs)
    return value


def unresolved(attempt=3, **kwargs):
    value = dict(attempt=attempt, epoch=0, record_id=str(attempt),
        feedback_routing="split_nll_kl", update_branch="skip", positive_objective="nll",
        skipped=True, reason="unresolved_without_negative", elapsed_seconds=.5)
    value.update(kwargs)
    return value


class AnswerRoutedMetricsTest(unittest.TestCase):
    def test_branch_counts_losses_and_applied_exposure_are_separate(self):
        rows = [correction(), retention(), unresolved(),
            correction(4, skipped=True, reason="no_aligned_negative_tokens", branch=None,
                positive_loss=None, positive_loss_after=None, negative_loss=None,
                negative_loss_after=None, actual_update_norm=0.),
            retention(5, skipped=True, reason="zero_direction", actual_update_norm=0.,
                positive_reference_kl=0., positive_reference_kl_after=None)]
        with tempfile.TemporaryDirectory() as root:
            m = TrainingMetrics(root)
            try:
                for i, row in enumerate(rows):
                    m.record(row, record_index=i)
                s = m.summary()
                self.assertEqual(s['counts'], dict(attempted=5, updated=2, skipped=3))
                self.assertEqual(s['routing_counts'], dict(correction_attempts=2,
                    correction_updates=1, correction_skipped=1, retention_attempts=2,
                    retention_updates=1, retention_skipped=1, skipped_feedback_attempts=1))
                self.assertEqual(s['positive_nll_decreased'], 1)
                self.assertEqual(s['negative_nll_increased'], 1)
                self.assertEqual(s['positive_reference_kl_decreased'], 1)
                self.assertEqual(s['positive_reference_kl_increased'], 0)
                c, r = s['routing_diagnostics']['correction'], s['routing_diagnostics']['retention']
                self.assertAlmostEqual(c['actual_update_norm_sum'], .01)
                self.assertAlmostEqual(r['actual_update_norm_sum'], .001)
                self.assertEqual(c['applied_positive_tokens'], 4)
                self.assertEqual(c['applied_negative_tokens'], 2)
                self.assertEqual(r['applied_positive_tokens'], 6)
                self.assertEqual(r['applied_negative_tokens'], 0)
                self.assertEqual(c['gradient_evaluated_negative_tokens'], 4)
                self.assertEqual(r['gradient_evaluated_positive_tokens'], 12)
                self.assertEqual(c['positive_gradient_norm_sum'], 2.)
                self.assertEqual(r['positive_gradient_norm_sum'], .05)
                saved = [json.loads(x) for x in (Path(root) / 'metrics.jsonl').read_text().splitlines()]
                self.assertEqual([x['global_step'] for x in saved], [1, 2, 2, 2, 2])
                self.assertEqual(saved[1]['feedback_routing'], 'split_nll_kl')
                self.assertEqual(saved[1]['update_branch'], 'retention')
                self.assertEqual(saved[1]['positive_reference_kl'], .2)
            finally:
                m.close()

    def test_retention_uses_raw_kl_not_generic_optimizer_loss_for_trends(self):
        # Raw KL and optimizer losses are separately named diagnostics. This
        # fixture detects accidentally aggregating the latter as positive NLL.
        with tempfile.TemporaryDirectory() as root:
            m = TrainingMetrics(root)
            try:
                m.record(retention(positive_loss=1., positive_loss_after=.5,
                    positive_reference_kl=.1, positive_reference_kl_after=.2), record_index=0)
                s = m.summary()
                self.assertEqual(s['positive_nll_decreased'], 0)
                self.assertEqual(s['positive_reference_kl_increased'], 1)
                self.assertEqual(s['routing_diagnostics']['retention']['positive_reference_kl_increased'], 1)
            finally:
                m.close()

    def test_reconstructed_sealed_history_has_identical_diagnostics_and_steps(self):
        rows = [correction(), retention(), unresolved(),
                retention(4, positive_reference_kl_after=.3, positive_loss_after=.03), correction(5)]
        with tempfile.TemporaryDirectory() as parent:
            roots = [Path(parent) / name for name in ('full', 'prefix', 'resumed')]
            for root in roots:
                root.mkdir()
            full, prefix, resumed = (TrainingMetrics(root) for root in roots)
            try:
                for i, row in enumerate(rows):
                    full.record(copy.deepcopy(row), record_index=i)
                for i, row in enumerate(rows[:3]):
                    prefix.record(copy.deepcopy(row), record_index=i)
                # The trainer seals steps.jsonl (the original rows with nested
                # objective statistics), not the flattened metrics export.
                history = '\n'.join(json.dumps(row) for row in rows[:3])
                sealed_rows = [json.loads(x) for x in history.splitlines()]
                for i, row in enumerate(sealed_rows + rows[3:]):
                    resumed.record(copy.deepcopy(row), record_index=i)
                self.assertEqual(full.summary(), resumed.summary())
                self.assertEqual((roots[0] / 'metrics.jsonl').read_text(), (roots[2] / 'metrics.jsonl').read_text())
            finally:
                for m in (full, prefix, resumed):
                    m.close()

    def test_bad_route_or_objective_fails_before_mutation_or_write(self):
        bad_rows = [retention(positive_objective='nll'), correction(positive_objective='reference_kl'),
            unresolved(skipped=False, actual_update_norm=.001), correction(update_branch='unknown'),
            retention(negative_loss=.1), retention(objectives=dict(positive_tokens=2, negative_tokens=1)),
            retention(positive_reference_kl=None), correction(actual_update_norm=float('nan'))]
        for bad in bad_rows:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as root:
                m = TrainingMetrics(root)
                try:
                    m.record(correction(), record_index=0)
                    before, text = m.summary(), (Path(root) / 'metrics.jsonl').read_text()
                    with self.assertRaises(ValueError):
                        m.record(bad, record_index=1)
                    self.assertEqual(m.summary(), before)
                    self.assertEqual((Path(root) / 'metrics.jsonl').read_text(), text)
                finally:
                    m.close()

    def test_route_mode_is_stable_and_legacy_mix_guard_is_preserved(self):
        for first, second in [
                (correction(), {k: v for k, v in correction(2).items() if k != 'feedback_routing'}),
                ({k: v for k, v in correction().items() if k != 'feedback_routing'}, retention()),
                ({k: v for k, v in correction().items() if k not in ('feedback_routing', 'update_branch')},
                 {k: v for k, v in retention().items() if k not in ('feedback_routing', 'update_branch')})]:
            with self.subTest(first=first, second=second), tempfile.TemporaryDirectory() as root:
                m = TrainingMetrics(root)
                try:
                    m.record(first, record_index=0)
                    before = m.summary()
                    with self.assertRaises(ValueError):
                        m.record(second, record_index=1)
                    self.assertEqual(m.summary(), before)
                finally:
                    m.close()


if __name__ == '__main__':
    unittest.main()


def test_nll_protected_retention_logs_nll_and_raw_kl_separately(tmp_path):
    row = retention(positive_objective="nll_protected_kl", positive_loss=.5,
        positive_loss_after=.4, positive_reference_kl=.2, positive_reference_kl_after=.3,
        weighted_reference_kl=.02, weighted_reference_kl_after=.03,
        kl_gradient_norm=2., projected_kl_gradient_norm=1.,
        kl_nll_dot_before=-1., kl_nll_dot_after=0., actual_positive_dot=-.001)
    metrics = TrainingMetrics(tmp_path)
    try:
        metrics.record(row, record_index=0)
        summary = metrics.summary()
        assert summary["positive_nll_decreased"] == 1
        assert summary["positive_reference_kl_increased"] == 1
        assert summary["positive_objectives"]["retention"] == "nll_protected_kl"
        assert summary["routing_diagnostics"]["retention"]["positive_nll_decreased"] == 1
        log = json.loads((tmp_path / "train.log").read_text())["losses"]
        assert log["positive_nll"] == .5 and log["reference_kl"] == .2
        assert log["weighted_reference_kl"] == .02
        before = metrics.summary()
        with pytest.raises(ValueError, match="different retention"):
            metrics.record(retention(), record_index=1)
        assert metrics.summary() == before
    finally:
        metrics.close()
