"""Name and aggregate routed optimization scalars without changing objectives."""
from __future__ import annotations

import math


FIELDS = {
    "correction": ("positive_nll", "negative_nll", "positive_nll_after", "negative_nll_after",
                   "positive_nll_delta", "negative_nll_delta", "positive_gradient_norm",
                   "negative_gradient_norm", "actual_update_norm"),
    "retention": ("reference_kl", "reference_kl_after", "reference_kl_delta", "weighted_reference_kl",
                  "weighted_reference_kl_after", "positive_gradient_norm", "actual_update_norm",
                  "positive_nll", "positive_nll_after", "positive_nll_delta", "kl_gradient_norm",
                  "projected_kl_gradient_norm", "kl_nll_dot_before", "kl_nll_dot_after", "actual_positive_dot"),
}


def named_training_scalars(row):
    """Missing measurements stay missing; raw KL is distinct from weighted loss.

    Delta means after minus before on the same generated response and only
    exists when the optional audit forward was actually run. Across-response
    window means do not estimate convergence on a fixed validation set.
    """
    objective = row.get("positive_objective", "nll")
    pairs = {"positive_gradient_norm": "positive_gradient_norm",
             "negative_gradient_norm": "negative_gradient_norm", "actual_update_norm": "actual_update_norm"}
    if objective == "nll":
        pairs.update(positive_nll="positive_loss", positive_nll_after="positive_loss_after")
    elif objective == "reference_kl":
        pairs.update(reference_kl="positive_reference_kl", reference_kl_after="positive_reference_kl_after")
        if row.get("update_branch") == "retention":
            pairs.update(weighted_reference_kl="positive_loss", weighted_reference_kl_after="positive_loss_after")
        elif row.get("positive_reference_kl") is None:
            pairs["reference_kl"] = "positive_loss"
            pairs["reference_kl_after"] = "positive_loss_after"
    elif objective == "nll_protected_kl":
        pairs.update(positive_nll="positive_loss", positive_nll_after="positive_loss_after",
                     reference_kl="positive_reference_kl", reference_kl_after="positive_reference_kl_after",
                     weighted_reference_kl="weighted_reference_kl",
                     weighted_reference_kl_after="weighted_reference_kl_after")
        for name in ("kl_gradient_norm", "projected_kl_gradient_norm", "kl_nll_dot_before", "kl_nll_dot_after",
                     "actual_positive_dot"):
            pairs[name] = name
        pairs.update(positive_nll_after_batch="positive_loss_after_batch",
                     reference_kl_after_batch="positive_reference_kl_after_batch")
    pairs.update(negative_nll="negative_loss", negative_nll_after="negative_loss_after")
    if row.get("update_branch") == "correction":
        for polarity in ("positive", "negative"):
            for stage in ("before_retention", "after_batch"):
                pairs[f"{polarity}_nll_{stage}"] = f"{polarity}_loss_{stage}"
    result = {}
    for target, source in pairs.items():
        value = row.get(source)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Training diagnostic {source} must be finite or missing")
            result[target] = float(value)
    for name in ("positive_nll", "negative_nll", "reference_kl"):
        if name in result and name + "_after" in result:
            result[name + "_delta"] = result[name + "_after"] - result[name]
        if name + "_before_retention" in result and name + "_after_batch" in result:
            result[name + "_retention_step_delta"] = result[name + "_after_batch"] - result[name + "_before_retention"]
    return result


def empty_loss_statistics():
    return {branch: {"successful_updates": 0, "scalars": {key: {
        "observed_updates": 0, "sum": 0.0, "min": None, "max": None} for key in fields}}
        for branch, fields in FIELDS.items()}


def accumulate_loss_statistics(bucket, row):
    branch = row.get("update_branch")
    if branch not in FIELDS or row["skipped"]:
        return
    values = named_training_scalars(row)
    branch_stats = bucket[branch]
    branch_stats["successful_updates"] += 1
    for key, statistic in branch_stats["scalars"].items():
        if key not in values:
            continue
        value = values[key]
        statistic["observed_updates"] += 1
        statistic["sum"] += value
        statistic["min"] = value if statistic["min"] is None else min(statistic["min"], value)
        statistic["max"] = value if statistic["max"] is None else max(statistic["max"], value)


def summarize_loss_statistics(bucket):
    result = {}
    for branch, branch_stats in bucket.items():
        eligible = branch_stats["successful_updates"]
        result[branch] = {"successful_updates": eligible, "scalars": {}}
        for key, statistic in branch_stats["scalars"].items():
            observed = statistic["observed_updates"]
            result[branch]["scalars"][key] = {
                "observed_updates": observed, "unavailable_updates": eligible - observed,
                "mean": statistic["sum"] / observed if observed else None,
                "min": statistic["min"], "max": statistic["max"]}
    return result
