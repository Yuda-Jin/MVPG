import json
from pathlib import Path
import tempfile
import unittest

from mvpg_run.claim_feedback.metrics import TrainingMetrics


def row(**kwargs):
    result = dict(attempt=1, epoch=0, record_id="image", skipped=False,
        reason="updated", branch="both", positive_loss=0.1,
        positive_loss_after=0.2, negative_loss=1.0, negative_loss_after=1.1)
    result.update(kwargs)
    return result


class PositiveKLMetricsTest(unittest.TestCase):
    def test_reference_kl_does_not_get_reported_as_positive_nll(self):
        with tempfile.TemporaryDirectory() as root:
            metrics = TrainingMetrics(root)
            try:
                metrics.record(row(positive_objective="reference_kl"), record_index=0)
                summary = metrics.summary()
                self.assertEqual(summary["positive_reference_kl_increased"], 1)
                self.assertNotIn("positive_nll_increased", summary)
                self.assertEqual(summary["negative_nll_increased"], 1)
                saved = json.loads((Path(root) / "metrics.jsonl").read_text())
                self.assertEqual(saved["positive_objective"], "reference_kl")
            finally:
                metrics.close()

    def test_old_unlabelled_rows_keep_nll_summary_contract(self):
        with tempfile.TemporaryDirectory() as root:
            metrics = TrainingMetrics(root)
            try:
                metrics.record(row(), record_index=0)
                self.assertEqual(metrics.summary()["positive_nll_increased"], 1)
                self.assertNotIn("positive_objective", metrics.summary())
            finally:
                metrics.close()

    def test_mixed_objective_history_is_rejected_before_counting(self):
        with tempfile.TemporaryDirectory() as root:
            metrics = TrainingMetrics(root)
            try:
                metrics.record(row(positive_objective="reference_kl"), record_index=0)
                with self.assertRaisesRegex(ValueError, "mix"):
                    metrics.record(row(attempt=2), record_index=1)
                self.assertEqual(metrics.summary()["counts"]["attempted"], 1)
            finally:
                metrics.close()


if __name__ == "__main__":
    unittest.main()
