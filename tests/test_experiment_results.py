"""Result publication protects completed identities and their source evidence."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from run.experiment_results import main, sync_project_results


def row(run_id="run", **changes):
    result = {
        "run_id": run_id, "method": "方法", "model": "LLaVA-v1.5-7B",
        "steps": 943, "judge": "deepseek-flash", "status": "complete",
        "source_type": "local_run", "metrics": {"mmhal_avg_score": 2.5},
        "protocol": {}, "source": {},
    }
    result.update(changes)
    return result


class ProjectResultsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def sync(self, *rows):
        return sync_project_results({"rows": list(rows)}, self.root)

    def files(self):
        return tuple((self.root / path).read_bytes() for path in ("docs/experiment_results.json", "EXPERIMENT_RESULTS.md"))

    def labels(self, labels):
        (self.root / "docs").mkdir(exist_ok=True)
        (self.root / "docs/experiment_result_labels.json").write_text(json.dumps({"schema_version": 1, "labels": labels}, ensure_ascii=False), encoding="utf-8")

    def test_filters_training_paper_and_unrequested_metrics(self):
        result = self.sync(row("ok", status="completed", history=[{"old": "snapshot"}]),
            row("paper", source_type="paper_reported"),
            row("training", metrics={}, status="trained_not_evaluated"),
            row("unrequested", protocol={"evaluation_status": "not_requested"}),
            row("qa_only", metrics={"qa_score": 99}),
            row("local_extractor", metrics={"object_hal_local_chairs": 1}))
        self.assertEqual([entry["run_id"] for entry in result["rows"]], ["ok"])
        self.assertEqual(result["rows"][0]["status"], "complete")
        self.assertEqual(set(result["rows"][0]), {"run_id", "method", "model", "steps", "judge", "status", "metrics", "protocol", "source", "response_lengths"})
        self.assertNotIn("history", json.dumps(result))
        self.assertNotIn("QA得分", (self.root / "EXPERIMENT_RESULTS.md").read_text(encoding="utf-8"))

    def test_partial_registry_preserves_rows_and_metadata_and_is_deterministic(self):
        self.labels({"a": {"label": "A", "response_lengths": {"amber": {"mean_words": 47.0}}}})
        self.sync(row("a", source={"checkpoint": "/models/943", "adapter_sha256": {"weights": "abc"}}, protocol={"training_counts": {"attempted": 1000}}), row("b"))
        first = self.files()
        result = self.sync(row("b"), row("a"), row("a"))
        self.assertEqual(self.files(), first)
        self.assertEqual(len(result["rows"]), 2)
        self.labels({})
        result = self.sync()
        archived = next(entry for entry in result["rows"] if entry["run_id"] == "a")
        self.assertEqual(archived["response_lengths"]["amber"]["mean_words"], 47.0)
        self.assertEqual(archived["source"]["checkpoint"], "/models/943")
        self.assertEqual(len(result["rows"]), 2)

    def test_missing_fields_fill_without_overwriting_real_zero(self):
        self.sync(row(metrics={"mmhal_avg_score": 0, "pope_adv_accuracy": None}, steps=None))
        result = self.sync(row(metrics={"mmhal_avg_score": 0, "pope_adv_accuracy": .5}, source={"checkpoint": "943"}))
        saved = result["rows"][0]
        self.assertEqual(saved["metrics"], {"mmhal_avg_score": 0, "pope_adv_accuracy": .5})
        self.assertEqual(saved["steps"], 943)
        self.assertEqual(saved["source"]["checkpoint"], "943")

    def test_identity_metrics_and_source_conflicts_do_not_replace_outputs(self):
        base = row(source={"checkpoint": "943", "results_sha256": "abc"})
        self.sync(base)
        before = self.files()
        for changes in ({"judge": "other"}, {"model": "13B"}, {"method": "other"}, {"steps": 942},
                {"metrics": {"mmhal_avg_score": 0}}, {"source": {"checkpoint": "944"}},
                {"source": {"results_sha256": "different"}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.sync(row(**changes))
            self.assertEqual(self.files(), before)

    def test_units_aliases_zero_and_missing_are_rendered_correctly(self):
        self.labels({"run": {"label": "零值实验"}})
        result = self.sync(row(metrics={"object_hal_gpt_chairs": 0, "object_hal_gpt_chairi": 3.5,
            "object_hal_local_chairs": 99, "mmhal_avg_score": 0,
            "mmhal_hallucination_rate": .25, "amber_chair": 2.5,
            "amber_cover": 0, "pope_adv_accuracy": .8, "pope_adv_precision": 0}))
        self.assertEqual(result["rows"][0]["metrics"]["object_hal_chairs"], 0)
        self.assertNotIn("object_hal_local_chairs", result["rows"][0]["metrics"])
        text = (self.root / "EXPERIMENT_RESULTS.md").read_text(encoding="utf-8")
        self.assertIn("| 零值实验 | 0.00 | 3.50 | 0.000 | 25.00 | 2.50 | 0.00 | — | — | 80.00 | 0.00 |", text)

    def test_group_order_routed_counts_and_local_provenance(self):
        local = self.root / "output/results.json"
        local.parent.mkdir()
        local.write_text('{"raw": true}', encoding="utf-8")
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        self.labels({
            "sa": {"label": "S01", "group": "SA1B：早期"},
            "coco": {"label": "C06", "group": "COCO：FaithScore", "training_summary": "全正回答KL", "local_results": "output/results.json", "local_results_sha256": digest,
                "response_lengths": {"amber": {"mean_words": 47.07}, "mmhal": {"mean_words": 18.25}, "object": {"mean_words": 86.97}}},
        })
        result = self.sync(row("sa"), row("coco", protocol={"training_counts": {"attempted": 1000, "updated": 943, "skipped": 57}, "routing_counts": {"correction_updates": 547, "retention_updates": 396}}))
        text = (self.root / "EXPERIMENT_RESULTS.md").read_text(encoding="utf-8")
        self.assertLess(text.index("### COCO"), text.index("### SA1B"))
        self.assertIn("| 1000 | 943 | 547 | 396 | 57 |", text)
        self.assertIn("| C06 | 47.07 | 18.25 | 86.97 |", text)
        self.assertIn("[打开结果文件](<output/results.json>)", text)
        self.assertIn(digest[:12], text)
        self.assertNotIn(digest, text)
        self.assertEqual(result["rows"][0]["source"]["local_results_sha256"], digest)

    def test_same_artifact_deduplicates_but_other_checkpoints_and_judges_remain(self):
        source = {"results_json": "/cloud/results.json", "results_sha256": "abc", "checkpoint": "ckpt943"}
        self.labels({"preferred": {"label": "C06"}})
        result = self.sync(row("generated", source=source), row("preferred", source=source))
        self.assertEqual([entry["run_id"] for entry in result["rows"]], ["preferred"])
        self.labels({"new_label": {"label": "C06新名"}})
        result = self.sync(row("new_label", source=source), row("other_ckpt", steps=500, source=dict(source, checkpoint="ckpt500")), row("other_judge", source=source, judge="gpt"))
        self.assertEqual({entry["run_id"] for entry in result["rows"]}, {"preferred", "other_ckpt", "other_judge"})
        before = self.files()
        with self.assertRaises(ValueError):
            self.sync(row("bad_alias", source=source, metrics={"mmhal_avg_score": 0}))
        self.assertEqual(self.files(), before)

    def test_bad_numbers_credentials_and_hash_fail_before_writing(self):
        self.sync(row())
        before = self.files()
        for bad in (row("new", metrics={"mmhal_avg_score": float("nan")}),
                row("new", protocol={"cost": float("inf")}),
                row("new", protocol={"api_key": "do-not-publish"}),
                row("new", source={"endpoint": "https://example.com?api_key=do-not-publish"}),
                row("new", metrics={"pope_adv_accuracy": 80})):
            with self.subTest(bad=bad["metrics"]), self.assertRaises(ValueError):
                self.sync(bad)
            self.assertEqual(self.files(), before)
        local = self.root / "bad.json"
        local.write_text("changed", encoding="utf-8")
        self.labels({"run": {"local_results": "bad.json", "local_results_sha256": "bad"}})
        with self.assertRaises(ValueError):
            self.sync()
        self.assertEqual(self.files(), before)

    def test_cli_without_registry_rerenders_archive(self):
        self.sync(row())
        before = self.files()
        with patch("builtins.print"):
            main(["--project-root", str(self.root)])
        self.assertEqual(self.files(), before)

    def test_registration_protocol_lengths_are_promoted_and_preserved(self):
        lengths = {"amber": {"mean_words": 47.0, "count": 1004}}
        result = self.sync(row(protocol={"response_lengths": lengths}))
        self.assertEqual(result["rows"][0]["response_lengths"], lengths)
        result = self.sync(row())
        self.assertEqual(result["rows"][0]["response_lengths"], lengths)


if __name__ == "__main__":
    unittest.main()
