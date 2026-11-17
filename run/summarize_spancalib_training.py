"""Read-only, repeatable reports for per-sample routed SpanCalib training.

No model, checkpoint or trainer state is loaded. A snapshot of steps.jsonl is
read once; outputs can be refreshed while training appends to that file.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mvpg_run.claim_feedback.training_diagnostics import (
    accumulate_loss_statistics, empty_loss_statistics, named_training_scalars,
    summarize_loss_statistics,
)

WINDOW_SIZE = 100
LENGTH_FIELDS = ("response_words", "response_characters", "response_tokens")
LOSS_COLUMNS = (
    ("correction", "positive_nll"), ("correction", "negative_nll"),
    ("retention", "reference_kl"), ("retention", "weighted_reference_kl"),
    ("retention", "positive_nll"),
)
OUTPUT_NAMES = ("summary.json", "summary.md", "inference_windows.csv", "optimizer_windows.csv")


def _incomplete_json(text, error):
    """Only a valid JSON prefix is an ignorable unfinished final record."""
    if error.msg.startswith("Unterminated string"):
        return True
    if error.pos == len(text) and error.msg in (
        "Expecting value", "Expecting property name enclosed in double quotes",
        "Expecting ',' delimiter", "Expecting ':' delimiter",
    ):
        return True
    tail = text[error.pos:]
    if error.msg == "Expecting value" and tail in ("n", "nu", "nul", "t", "tr", "tru", "f", "fa", "fal", "fals", "-"):
        return True
    if error.msg.startswith("Invalid \\uXXXX escape"):
        return bool(re.fullmatch(r"u[0-9a-fA-F]{0,3}", text[error.pos:]))
    # JSONDecoder stops before an incomplete exponent or fractional part.
    if error.msg == "Expecting ',' delimiter":
        match = re.search(r"(?:^|[:\[,]\s*)(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:\.|[eE][+-]?))$", text)
        return match is not None and error.pos >= match.start(1)
    return False


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant {value}")


def _records(path, source):
    if not path.exists():
        source.update(status="waiting_for_steps", snapshot_bytes=0)
        return
    with path.open("rb") as stream:
        remaining = os.fstat(stream.fileno()).st_size
        source.update(status="available", snapshot_bytes=remaining)
        line_number = 0
        while remaining:
            raw = stream.readline(remaining)
            if not raw:
                raise ValueError(f"{path}: file shrank while reading the snapshot")
            remaining -= len(raw)
            line_number += 1
            unfinished_tail = remaining == 0 and not raw.endswith(b"\n")
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                if unfinished_tail and exc.reason == "unexpected end of data" and exc.end == len(raw):
                    text = raw[:exc.start].decode("utf-8")
                else:
                    raise ValueError(f"{path}:{line_number}: invalid UTF-8") from exc
            if not text.strip():
                continue
            try:
                row = json.loads(text, parse_constant=_reject_constant)
            except json.JSONDecodeError as exc:
                if unfinished_tail and _incomplete_json(text, exc):
                    source["ignored_incomplete_tail_line"] = line_number
                    break
                raise ValueError(f"{path}:{line_number}: invalid JSON ({exc.msg})") from exc
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield line_number, row


def _validate(row, previous_attempt, previous_update, update_mode):
    if not isinstance(row, dict):
        raise ValueError("record must be an object")
    attempt = row.get("attempt")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    if previous_attempt is not None and attempt != previous_attempt + 1:
        raise ValueError("attempts must be consecutive; duplicate or missing records")
    if row.get("feedback_routing") != "split_nll_kl":
        raise ValueError("expected explicit split_nll_kl feedback routing")
    branch, skipped = row.get("update_branch"), row.get("skipped")
    if branch not in ("correction", "retention", "skip") or type(skipped) is not bool:
        raise ValueError("expected correction/retention/skip branch and boolean skipped")
    if branch == "skip" and not skipped:
        raise ValueError("skip route cannot update the optimizer")
    if "reason" in row and (not isinstance(row["reason"], str) or not row["reason"]):
        raise ValueError("reason must be a nonempty string")
    alignment = row.get("alignment", {})
    if not isinstance(alignment, dict):
        raise ValueError("alignment must be an object")
    for name, value in _lengths(row).items():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer or null")
    named_training_scalars(row)
    if skipped:
        return previous_update, update_mode
    # Batched logs repeat the final optimizer_step on every row. Only the
    # per-row routed_optimizer_step identifies independent parameter updates.
    if "routed_optimizer_step" in row:
        mode, step = "routed_optimizer_step", row["routed_optimizer_step"]
    elif "optimizer_step" not in row:
        mode, step = "global_step", row.get("global_step")
    else:
        raise ValueError("batched successful row lacks routed_optimizer_step; cannot count independent optimizer updates")
    if type(step) is not int or step < 1:
        raise ValueError(f"{mode} must be a positive integer on successful updates")
    if update_mode is not None and mode != update_mode:
        raise ValueError("optimizer update identifier changed within the log")
    if previous_update is not None and step != previous_update + 1:
        raise ValueError("optimizer update IDs must be consecutive and unique; shared/batched retention updates are unsupported")
    return step, mode


def _lengths(row):
    return {"response_words": row.get("response_words"),
            "response_characters": row.get("response_characters"),
            "response_tokens": row.get("alignment", {}).get("n_response_tokens")}


def _empty():
    return dict(inferences=0, optimizer_updates=0, correction_updates=0, retention_updates=0, skipped=0,
        first_attempt=None, last_attempt=None, first_optimizer_step=None, last_optimizer_step=None,
        skip_reasons=Counter(), lengths={key: {"sum": 0, "observed": 0} for key in LENGTH_FIELDS},
        losses=empty_loss_statistics())


def _add(bucket, row, update_step):
    bucket["inferences"] += 1
    bucket["last_attempt"] = row["attempt"]
    if bucket["first_attempt"] is None:
        bucket["first_attempt"] = row["attempt"]
    if row["skipped"]:
        bucket["skipped"] += 1
        bucket["skip_reasons"][row.get("reason", "not_recorded")] += 1
    else:
        bucket["optimizer_updates"] += 1
        bucket[row["update_branch"] + "_updates"] += 1
        bucket["last_optimizer_step"] = update_step
        if bucket["first_optimizer_step"] is None:
            bucket["first_optimizer_step"] = update_step
    for name, value in _lengths(row).items():
        if value is not None:
            bucket["lengths"][name]["sum"] += value
            bucket["lengths"][name]["observed"] += 1
    accumulate_loss_statistics(bucket["losses"], row)


def _finish(bucket, kind, index):
    n, updates = bucket["inferences"], bucket["optimizer_updates"]
    denominator = n if kind == "inference" else updates
    return {
        "window_index": index, "window_kind": kind, "target_size": WINDOW_SIZE,
        "status": "complete" if denominator == WINDOW_SIZE else "partial",
        **{key: value for key, value in bucket.items() if key not in ("lengths", "losses", "skip_reasons")},
        "correction_denominator": denominator, "retention_denominator": denominator,
        "skip_denominator": n,
        "correction_fraction": bucket["correction_updates"] / denominator if denominator else None,
        "retention_fraction": bucket["retention_updates"] / denominator if denominator else None,
        "skip_fraction": bucket["skipped"] / n if n else None,
        "skip_reason_counts": dict(sorted(bucket["skip_reasons"].items())),
        "response_statistics": {key: {"observed_inferences": stat["observed"],
            "unavailable_inferences": n - stat["observed"],
            "mean": stat["sum"] / stat["observed"] if stat["observed"] else None}
            for key, stat in bucket["lengths"].items()},
        "loss_statistics": summarize_loss_statistics(bucket["losses"]),
    }


def summarize_training(train_dir):
    path = Path(train_dir).resolve() / "steps.jsonl"
    source = {"path": str(path), "ignored_incomplete_tail_line": None}
    inference_windows, optimizer_windows = [], []
    inference, optimizer, total = _empty(), _empty(), _empty()
    previous_attempt = previous_update = update_mode = None
    for line, row in _records(path, source):
        try:
            previous_update, update_mode = _validate(row, previous_attempt, previous_update, update_mode)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
        previous_attempt = row["attempt"]
        for bucket in (inference, optimizer, total):
            _add(bucket, row, previous_update)
        if inference["inferences"] == WINDOW_SIZE:
            inference_windows.append(_finish(inference, "inference", len(inference_windows) + 1))
            inference = _empty()
        if optimizer["optimizer_updates"] == WINDOW_SIZE:
            optimizer_windows.append(_finish(optimizer, "optimizer", len(optimizer_windows) + 1))
            optimizer = _empty()
    if inference["inferences"]:
        inference_windows.append(_finish(inference, "inference", len(inference_windows) + 1))
    if optimizer["inferences"]:  # Includes an all-skip tail after the last complete update window.
        optimizer_windows.append(_finish(optimizer, "optimizer", len(optimizer_windows) + 1))
    totals = _finish(total, "inference", 1)
    for key in ("window_index", "window_kind", "target_size", "status"):
        totals.pop(key)
    return {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source, "optimizer_update_identifier": update_mode,
        "definitions": {
            "inference_windows": "Consecutive 100 recorded inference attempts, including skips. All three fractions use actual inferences N (100 in complete windows).",
            "optimizer_windows": "Close immediately after each 100 independent successful optimizer updates. Correction and retention fractions use actual updates U (100 in complete windows); skip fraction uses all inferences N in that window. These fractions must not be added together.",
            "partial_windows": "Use actual denominators N or U; U=0 gives null update fractions. Trailing skips remain in a partial window. Windows begin at the first logged attempt/update, without filling absent earlier history.",
            "losses": "Means use observed successful updates of each branch; missing values are not zeros. Raw reference KL differs from weighted reference KL. These are training diagnostics, not held-out hallucination rates.",
            "lengths": "Means use all attempts with recorded lengths, including skips; missing lengths are not zeros.",
        }, "totals": totals, "inference_windows": inference_windows, "optimizer_windows": optimizer_windows}


def _cell_fraction(count, denominator):
    return f"{count}/{denominator} ({100 * count / denominator:.1f}%)" if denominator else "0/0 (N/A)"


def _mean_cell(stat, count_key):
    return "—" if stat["mean"] is None else f"{stat['mean']:.6g} (n={stat[count_key]})"


def render_markdown(summary):
    totals, source = summary["totals"], summary["source"]
    offline = summary.get("counter_unit") == "fixed_example_presentations"
    unit = "fixed-example presentations" if offline else "inferences"
    lines = ["# SpanCalib training windows", "", f"Source: `{source['path']}`", "",
        f"Snapshot: {totals['inferences']} {unit}; {totals['optimizer_updates']} optimizer updates; "
        f"{totals['correction_updates']} correction, {totals['retention_updates']} KL, {totals['skipped']} skips.", ""]
    if offline:
        lines += ["Offline replay: legacy fields named inferences/attempts count fixed-example presentations, not new model generations. No feedback is recomputed during training.", ""]
    if source["status"] == "waiting_for_steps":
        lines += ["Waiting for steps.jsonl; no training records yet.", ""]
    if source["ignored_incomplete_tail_line"] is not None:
        lines += [f"Incomplete final line {source['ignored_incomplete_tail_line']} is excluded from this snapshot.", ""]
    lines += ["Only independent per-sample updates are counted. A chosen correction/KL route that skips is counted as skip.", "",
        "Partial windows use their actual denominators. Missing measurements remain unavailable; means show observed record counts.", "",
        "Training loss means and feedback routes do not measure held-out hallucination rates or convergence.", ""]
    for name, title in (("inference_windows", "Every 100 fixed-example presentations" if offline else "Every 100 inference attempts"),
                        ("optimizer_windows", "Every 100 actual optimizer updates")):
        windows = summary[name]
        lines += [f"## {title}", "", summary["definitions"][name], "",
            "| Window | Status | Attempts | Inferences N | Updates U | Correction / denominator | KL / denominator | Skip / N |",
            "|---:|---|---|---:|---:|---:|---:|---:|"]
        for row in windows:
            cells = [str(row["window_index"]), row["status"], f"{row['first_attempt']}–{row['last_attempt']}",
                str(row["inferences"]), str(row["optimizer_updates"]),
                _cell_fraction(row["correction_updates"], row["correction_denominator"]),
                _cell_fraction(row["retention_updates"], row["retention_denominator"]),
                _cell_fraction(row["skipped"], row["skip_denominator"])]
            lines.append("| " + " | ".join(cells) + " |")
        if not windows:
            lines += ["", "No recorded windows."]
        lines += ["", "### Length and successful-update loss means", "",
            "Length includes skips. NLL and KL use only observed successful updates within the named branch. "
            "Retention positive NLL is available for the NLL-protected KL objective.", "",
            "| Window | Words | Characters | Tokens | Correction positive NLL | Correction negative NLL | Raw KL | Weighted KL | Retention positive NLL |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in windows:
            cells = [str(row["window_index"])]
            cells += [_mean_cell(row["response_statistics"][key], "observed_inferences") for key in LENGTH_FIELDS]
            cells += [_mean_cell(row["loss_statistics"][branch]["scalars"][key], "observed_updates") for branch, key in LOSS_COLUMNS]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "### Skip reasons", "", "| Window | Reason | Count |", "|---:|---|---:|"]
        for row in windows:
            for reason, count in row["skip_reason_counts"].items():
                reason = reason.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
                lines.append(f"| {row['window_index']} | {reason} | {count} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def _csv(windows):
    fields = ["window_index", "window_kind", "status", "target_size", "first_attempt", "last_attempt",
        "first_optimizer_step", "last_optimizer_step", "inferences", "optimizer_updates",
        "correction_updates", "retention_updates", "skipped", "correction_denominator",
        "retention_denominator", "skip_denominator", "correction_fraction", "retention_fraction", "skip_fraction"]
    fields += [f"{key}_{metric}" for key in LENGTH_FIELDS for metric in ("mean", "observed_inferences", "unavailable_inferences")]
    fields += [f"{branch}_{key}_{metric}" for branch, key in LOSS_COLUMNS for metric in ("mean", "observed_updates", "unavailable_updates")]
    fields.append("skip_reason_counts_json")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in windows:
        flat = {key: row[key] for key in fields if key in row}
        for key in LENGTH_FIELDS:
            flat.update({f"{key}_{metric}": value for metric, value in row["response_statistics"][key].items()})
        for branch, key in LOSS_COLUMNS:
            stat = row["loss_statistics"][branch]["scalars"][key]
            flat.update({f"{branch}_{key}_{metric}": stat[metric] for metric in ("mean", "observed_updates", "unavailable_updates")})
        flat["skip_reason_counts_json"] = json.dumps(row["skip_reason_counts"], ensure_ascii=False, sort_keys=True)
        writer.writerow(flat)
    return stream.getvalue()


def _atomic_text(path, payload):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_reports(summary, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Build every payload before replacing any previous valid report.
    payloads = (json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        render_markdown(summary), _csv(summary["inference_windows"]), _csv(summary["optimizer_windows"]))
    for name, payload in zip(OUTPUT_NAMES, payloads):
        _atomic_text(output / name, payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True, type=Path, help="Training directory containing steps.jsonl")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination for read-only training reports")
    args = parser.parse_args(argv)
    try:
        summary = summarize_training(args.train_dir)
        plan_path = args.train_dir / "plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if plan.get("config", {}).get("counter_unit") == "fixed_example_presentations":
                summary["counter_unit"] = "fixed_example_presentations"
                summary["definitions"]["inference_windows"] = "Consecutive 100 fixed cached example presentations, including skips; no fresh inference. All three fractions use actual presentations N."
                summary["definitions"]["optimizer_windows"] = summary["definitions"]["optimizer_windows"].replace("inferences N", "fixed-example presentations N")
        write_reports(summary, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "inferences": summary["totals"]["inferences"],
        "optimizer_updates": summary["totals"]["optimizer_updates"], "source": summary["source"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
