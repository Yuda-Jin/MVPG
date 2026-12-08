"""Scalar training diagnostics, separate from held-out hallucination metrics."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from .training_diagnostics import named_training_scalars


def scalar_metrics(row, global_step, record_index):
    result = {"attempt": row["attempt"], "global_step": global_step,
              "epoch": row["epoch"], "record_index": record_index,
              "record_id": row["record_id"], "skipped": row["skipped"],
              "reason": row["reason"], "branch": row.get("branch")}
    for key in ("positive_objective", "feedback_routing", "update_branch"):
        if key in row:
            result[key] = row[key]
    for key, value in row.items():
        if key not in result and (value is None or isinstance(value, (int, float, bool))):
            result[key] = value
    result.update(row.get("objectives", {}))
    return result


class TrainingMetrics:
    def __init__(self, root, *, tensorboard=False):
        self.root = Path(root)
        self.handle = (self.root / "metrics.jsonl").open("x", encoding="utf-8")
        self.log = (self.root / "train.log").open("x", encoding="utf-8")
        self.writer = None
        self.branches = Counter()
        self.counts = Counter(attempted=0, updated=0, skipped=0)
        self.elapsed = 0.0
        self.conflicts = self.projections = 0
        self.positive_down = self.positive_up = 0
        self.negative_up = self.negative_down = 0
        self.positive_objective = None
        self.retention_objective = None
        self.feedback_routing = None
        self.reference_kl_down = self.reference_kl_up = 0
        self.routing_counts = Counter(correction_attempts=0, correction_updates=0,
            correction_skipped=0, retention_attempts=0, retention_updates=0,
            retention_skipped=0, skipped_feedback_attempts=0)
        self.routing_diagnostics = {branch: {
            "actual_update_norm_sum": 0.0, "actual_update_squared_norm_sum": 0.0,
            "positive_gradient_norm_sum": 0.0, "negative_gradient_norm_sum": 0.0,
            "positive_gradient_updates": 0, "negative_gradient_updates": 0,
            "gradient_evaluated_positive_tokens": 0, "gradient_evaluated_negative_tokens": 0,
            "applied_positive_tokens": 0, "applied_negative_tokens": 0,
            "token_statistics_attempts": 0, "token_statistics_updates": 0,
        } for branch in ("correction", "retention")}
        self.routing_diagnostics["correction"].update(positive_nll_decreased=0,
            positive_nll_increased=0, negative_nll_increased=0, negative_nll_decreased=0)
        self.routing_diagnostics["retention"].update(positive_reference_kl_decreased=0,
            positive_reference_kl_increased=0)
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(self.root / "tensorboard"))
            except ImportError as exc:
                self.handle.close()
                self.log.close()
                raise RuntimeError("TensorBoard logging needs the tensorboard package") from exc

    def record(self, row, *, record_index):
        objective = row.get("positive_objective", "nll")
        if objective not in ("nll", "reference_kl", "nll_protected_kl"):
            raise ValueError("Unknown positive objective in training metrics")
        routing = row.get("feedback_routing", "legacy")
        if routing not in ("legacy", "split_nll_kl"):
            raise ValueError("Unknown feedback routing in training metrics")
        if self.feedback_routing is not None and routing != self.feedback_routing:
            raise ValueError("Cannot mix legacy and routed histories in one metrics run")
        if routing == "legacy" and self.positive_objective is not None and objective != self.positive_objective:
            raise ValueError("Cannot mix NLL and reference-KL histories in one metrics run")
        if objective == "nll_protected_kl" and (routing != "split_nll_kl" or row.get("update_branch") != "retention"):
            raise ValueError("NLL-protected KL requires the retention route")
        if routing == "split_nll_kl":
            self._validate_routed(row, objective)
            if row["update_branch"] == "retention":
                if self.retention_objective is not None and objective != self.retention_objective:
                    raise ValueError("Cannot mix different retention objectives in one metrics run")
                self.retention_objective = objective
        self.feedback_routing = routing
        if routing == "legacy":
            self.positive_objective = objective
        self.counts["attempted"] += 1
        self.counts["skipped" if row["skipped"] else "updated"] += 1
        flat = scalar_metrics(row, self.counts["updated"], record_index)
        self.handle.write(json.dumps(flat, allow_nan=False) + "\n")
        self.handle.flush()
        self.log.write(json.dumps({"attempt": row["attempt"], "updated": self.counts["updated"],
            "update_branch": row.get("update_branch", row.get("branch")),
            "skipped": row["skipped"], "reason": row["reason"],
            "negative_claims": row.get("negative_claims"),
            "losses": named_training_scalars(row)}, allow_nan=False) + "\n")
        self.log.flush()
        self.elapsed += row.get("elapsed_seconds", 0.0)
        if routing == "split_nll_kl":
            self._record_routed(row)
        if not row["skipped"]:
            self.branches[row["branch"]] += 1
            self.conflicts += bool(row.get("conflict"))
            self.projections += bool(row.get("projection_applied"))
            prefixes = (("positive", "negative") if routing == "legacy" or row["update_branch"] == "correction"
                        else ("positive",) if objective == "nll_protected_kl" else ())
            for prefix in prefixes:
                before, after = row.get(prefix + "_loss"), row.get(prefix + "_loss_after")
                if before is not None and after is not None:
                    setattr(self, prefix + "_down", getattr(self, prefix + "_down") + (after < before))
                    setattr(self, prefix + "_up", getattr(self, prefix + "_up") + (after > before))
            if self.writer:
                path = "train/" if routing == "legacy" else "train/" + row["update_branch"] + "/"
                for key, value in flat.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                        self.writer.add_scalar(path + key, value, flat["global_step"])
                self.writer.flush()

    @staticmethod
    def _validate_routed(row, objective):
        """Reject mislabeled routes before changing counters or writing a row."""
        branch = row.get("update_branch")
        if branch not in ("correction", "retention", "skip"):
            raise ValueError("Routed metrics require correction, retention or skip update_branch")
        if not isinstance(row.get("skipped"), bool):
            raise ValueError("Routed metrics require a boolean skipped flag")
        if branch == "skip" and not row["skipped"]:
            raise ValueError("The skip route cannot contain a parameter update")
        if not row["skipped"]:
            expected = ("nll",) if branch == "correction" else ("reference_kl", "nll_protected_kl")
            if objective not in expected:
                raise ValueError("Update branch and positive objective disagree")
            norm = row.get("actual_update_norm")
            if (isinstance(norm, bool) or not isinstance(norm, (int, float))
                    or not math.isfinite(norm) or norm < 0):
                raise ValueError("Routed updates require a finite nonnegative actual update norm")
            if branch == "retention":
                raw_kl = row.get("positive_reference_kl")
                if (isinstance(raw_kl, bool) or not isinstance(raw_kl, (int, float))
                        or not math.isfinite(raw_kl)):
                    raise ValueError("Retention updates require unweighted positive_reference_kl")
                if row.get("negative_loss") is not None:
                    raise ValueError("Retention updates cannot contain a negative NLL objective")
                after = row.get("positive_reference_kl_after")
                if after is not None and (isinstance(after, bool)
                        or not isinstance(after, (int, float)) or not math.isfinite(after)):
                    raise ValueError("Invalid raw retention KL after update")
                if objective == "nll_protected_kl":
                    nll = row.get("positive_loss")
                    if isinstance(nll, bool) or not isinstance(nll, (int, float)) or not math.isfinite(nll):
                        raise ValueError("NLL-protected KL requires finite supported-token NLL")
        if branch in ("correction", "retention"):
            for key in ("positive_gradient_norm", "negative_gradient_norm"):
                value = row.get(key)
                if value is not None and (isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0):
                    raise ValueError("Invalid routed gradient norm")
            stats = row.get("objectives")
            if stats is not None:
                if not isinstance(stats, dict):
                    raise ValueError("Invalid routed objective statistics")
                for key in ("positive_tokens", "negative_tokens"):
                    if key in stats and (type(stats[key]) is not int or stats[key] < 0):
                        raise ValueError("Invalid routed token count")
                if branch == "retention" and stats.get("negative_tokens", 0):
                    raise ValueError("Retention updates cannot supervise negative tokens")

    def _record_routed(self, row):
        branch = row["update_branch"]
        if branch == "skip":
            self.routing_counts["skipped_feedback_attempts"] += 1
            return
        self.routing_counts[branch + "_attempts"] += 1
        self.routing_counts[branch + ("_skipped" if row["skipped"] else "_updates")] += 1
        totals = self.routing_diagnostics[branch]
        stats = row.get("objectives")
        if stats is not None and "positive_tokens" in stats and "negative_tokens" in stats:
            totals["token_statistics_attempts"] += 1
            for polarity in ("positive", "negative"):
                count = stats[polarity + "_tokens"]
                totals["gradient_evaluated_" + polarity + "_tokens"] += count
                if not row["skipped"]:
                    totals["applied_" + polarity + "_tokens"] += count
            totals["token_statistics_updates"] += not row["skipped"]
        if row["skipped"]:
            return
        norm = row["actual_update_norm"]
        totals["actual_update_norm_sum"] += norm
        totals["actual_update_squared_norm_sum"] += norm * norm
        for polarity in ("positive", "negative"):
            value = row.get(polarity + "_gradient_norm")
            if value is not None:
                totals[polarity + "_gradient_norm_sum"] += value
                totals[polarity + "_gradient_updates"] += 1
        if branch == "retention":
            before, after = row.get("positive_reference_kl"), row.get("positive_reference_kl_after")
            if before is not None and after is not None:
                self.reference_kl_down += after < before
                self.reference_kl_up += after > before
                totals["positive_reference_kl_decreased"] += after < before
                totals["positive_reference_kl_increased"] += after > before
            if row.get("positive_objective") == "nll_protected_kl":
                for key in ("positive_nll_decreased", "positive_nll_increased"):
                    totals.setdefault(key, 0)
                before, after = row.get("positive_loss"), row.get("positive_loss_after")
                if before is not None and after is not None:
                    totals["positive_nll_decreased"] += after < before
                    totals["positive_nll_increased"] += after > before
        else:
            for polarity in ("positive", "negative"):
                before, after = row.get(polarity + "_loss"), row.get(polarity + "_loss_after")
                if before is not None and after is not None:
                    totals[polarity + "_nll_decreased"] += after < before
                    totals[polarity + "_nll_increased"] += after > before

    def summary(self):
        result = {"counts": dict(self.counts), "branches": dict(self.branches),
                "conflict_updates": self.conflicts, "projected_updates": self.projections,
                "step_seconds_sum": self.elapsed,
                "positive_nll_decreased": self.positive_down, "positive_nll_increased": self.positive_up,
                "negative_nll_increased": self.negative_up, "negative_nll_decreased": self.negative_down,
                "note": "Training diagnostics only; NLL or feedback counts are not benchmark accuracy"}
        if self.feedback_routing == "split_nll_kl":
            result["feedback_routing"] = "split_nll_kl"
            result["positive_objectives"] = {"correction": "nll", "retention": self.retention_objective or "reference_kl"}
            result["routing_counts"] = dict(self.routing_counts)
            result["routing_diagnostics"] = {branch: dict(values)
                for branch, values in self.routing_diagnostics.items()}
            result["positive_reference_kl_decreased"] = self.reference_kl_down
            result["positive_reference_kl_increased"] = self.reference_kl_up
            result["note"] = "Training diagnostics only; correction losses are NLL, retention trends use raw reference KL rather than its weighted optimizer loss; token counts are cumulative exposures, not unique tokens or benchmark accuracy"
            if self.retention_objective == "nll_protected_kl":
                result["note"] = "Training diagnostics only; retention tracks supported NLL and raw reference KL separately; positive gradient norms refer to NLL; token counts are cumulative exposures"
        elif self.positive_objective == "reference_kl":
            result["positive_objective"] = "reference_kl"
            result["positive_reference_kl_decreased"] = result.pop("positive_nll_decreased")
            result["positive_reference_kl_increased"] = result.pop("positive_nll_increased")
            result["note"] = "Training diagnostics only; positive losses are reference KL, negative losses are NLL; neither measures benchmark accuracy"
        return result

    def close(self):
        self.handle.close()
        self.log.close()
        if self.writer:
            self.writer.close()
