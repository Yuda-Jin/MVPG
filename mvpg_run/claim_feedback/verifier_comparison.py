"""Compare visual fact judges without promoting another model's labels to truth.

Inputs may be ``case_id -> label`` mappings or rows with ``case_id`` and a
normalized ``label`` (also accepts ``verifier_result.label`` / ``judge_label``).
Only explicit external ``gold`` enables accuracy, precision, recall and F1.
Uncertain and malformed/missing answers remain separate abstention states.
No image/model/API inference occurs here.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
import os
from pathlib import Path
import tempfile


BINARY = ("supported", "unsupported")
STATES = (*BINARY, "uncertain", "invalid")
ALIASES = {"S": "supported", "F": "unsupported", "U": "uncertain",
           "supported": "supported", "unsupported": "unsupported", "uncertain": "uncertain"}
IDENTITY_FIELDS = ("claim_text", "image_group", "claim_id", "record_id", "kind", "split", "question",
                   "response", "query_text", "source_ids", "source_spans", "source_span_scope",
                   "source_sentences", "context")


def _label(value, *, gold=False):
    if value is None and not gold:
        return None
    if not isinstance(value, str) or value not in ALIASES:
        raise ValueError("Labels must be supported/unsupported/uncertain, S/F/U, or null; numeric and yes/no polarity must be resolved upstream")
    value = ALIASES[value]
    if gold and value not in BINARY:
        raise ValueError("External gold must have determinate supported/unsupported labels")
    return value


def _extract(row, *, gold=False):
    if gold:
        if "gold_label" in row:
            return _label(row["gold_label"], gold=True)
        if "label" in row:
            return _label(row["label"], gold=True)
        raise ValueError("Gold row requires gold_label")
    # A newly evaluated row may retain an earlier judge_label from its input.
    # The new nested result takes precedence and must not silently fall back.
    if "verifier_result" in row:
        value = row["verifier_result"]
        if not isinstance(value, Mapping) or "label" not in value:
            raise ValueError("verifier_result requires an explicit label, including null for invalid")
        return _label(value["label"])
    if "label" in row:
        return _label(row["label"])
    if "judge_label" in row:
        return _label(row["judge_label"])
    raise ValueError("Verifier row requires label, verifier_result.label, or judge_label")


def _records(value, *, gold=False):
    if isinstance(value, Mapping):
        rows = []
        for cid, item in value.items():
            if isinstance(item, Mapping):
                row = dict(item)
                if row.get("case_id", cid) != cid:
                    raise ValueError("Mapping key and row case_id differ")
                row["case_id"] = cid
            else:
                row = {"case_id": cid, "gold_label" if gold else "label": item}
            rows.append(row)
    else:
        if isinstance(value, (str, bytes)):
            raise ValueError("Verifier input must be rows or a label mapping")
        try:
            rows = list(value)
        except TypeError as exc:
            raise ValueError("Verifier input must be rows or a label mapping") from exc
    result = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Each verifier record must be an object")
        cid = row.get("case_id")
        if not isinstance(cid, str) or not cid.strip() or cid in result:
            raise ValueError("Case IDs must be unique nonempty strings")
        if "claim_text" in row or "image_group" in row:
            if any(not isinstance(row.get(key), str) or not row[key].strip()
                   for key in ("claim_text", "image_group")):
                raise ValueError("Input identity metadata requires both claim_text and image_group")
        result[cid] = {"label": _extract(row, gold=gold), "row": dict(row)}
    return result


def _case_metadata(cases):
    if cases is None:
        return {}
    if isinstance(cases, Mapping):
        rows = []
        for cid, item in cases.items():
            if not isinstance(item, Mapping) or item.get("case_id", cid) != cid:
                raise ValueError("Canonical cases must be objects keyed by matching case_id")
            rows.append(dict(item, case_id=cid))
    else:
        rows = list(cases)
    result = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Canonical case must be an object")
        cid = row.get("case_id")
        if not isinstance(cid, str) or not cid.strip() or cid in result:
            raise ValueError("Canonical case IDs must be unique nonempty strings")
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("claim_text", "image_group")):
            raise ValueError("Canonical cases require claim_text and image_group")
        result[cid] = dict(row)
    return result


def _identity(rows, cid):
    """Check every supplied shared immutable field; never rewrite input facts."""
    merged = {}
    for field in IDENTITY_FIELDS:
        supplied = [row[field] for row in rows if field in row]
        if supplied and any(value != supplied[0] for value in supplied[1:]):
            raise ValueError(f"Case {cid}: input identity differs for {field}")
        if supplied:
            merged[field] = supplied[0]
    if "kind" in merged and (not isinstance(merged["kind"], str) or not merged["kind"].strip()):
        raise ValueError(f"Case {cid}: kind must be nonempty text when supplied")
    # A content hash permits local/cloud paths for the same immutable image.
    images = [row["image"] for row in rows if "image" in row]
    if images:
        if "image_group" not in merged and any(image != images[0] for image in images[1:]):
            raise ValueError(f"Case {cid}: image differs without an image-group identity")
        merged["image"] = images[0]
    return merged


def _evidence(row):
    result = row.get("verifier_result")
    if isinstance(result, Mapping):
        for key in ("raw_answer", "raw_output", "evidence"):
            if isinstance(result.get(key), str):
                return result[key]
    for key in ("judge_evidence", "evidence", "raw_answer"):
        if isinstance(row.get(key), str):
            return row[key]
    return None


def _state(label):
    return label if label is not None else "invalid"


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _counts(labels):
    result = Counter(_state(label) for label in labels)
    return {state: result[state] for state in STATES}


def _agreement(rows):
    a = _counts(row["verifier_a_label"] for row in rows)
    b = _counts(row["verifier_b_label"] for row in rows)
    cross = {state: {other: 0 for other in STATES} for state in STATES}
    for row in rows:
        cross[_state(row["verifier_a_label"])][_state(row["verifier_b_label"])] += 1
    paired = [row for row in rows if row["verifier_a_label"] in BINARY and row["verifier_b_label"] in BINARY]
    same = sum(row["verifier_a_label"] == row["verifier_b_label"] for row in paired)
    negative_a = [row for row in rows if row["verifier_a_label"] == "unsupported"]
    negative_b = [row for row in rows if row["verifier_b_label"] == "unsupported"]
    return {"n_cases": len(rows), "label_counts": {"verifier_a": a, "verifier_b": b},
        "binary_coverage": {"verifier_a": _ratio(a["supported"] + a["unsupported"], len(rows)),
                            "verifier_b": _ratio(b["supported"] + b["unsupported"], len(rows))},
        "cross_tab_a_rows_b_columns": cross,
        "both_answered_binary": {"n_cases": len(paired), "coverage": _ratio(len(paired), len(rows)),
                                 "agreements": same, "disagreements": len(paired) - same,
                                 "agreement_rate": _ratio(same, len(paired))},
        "a_negative_cases_b_labels": _counts(row["verifier_b_label"] for row in negative_a),
        "b_negative_cases_a_labels": _counts(row["verifier_a_label"] for row in negative_b),
        "note": "Agreement and cross-endorsement are not accuracy, precision, or proof of visual truth."}


def _gold_metrics(rows, method):
    key = method + "_label"
    predicted = _counts(row[key] for row in rows)
    tp = sum(row[key] == "unsupported" and row["gold_label"] == "unsupported" for row in rows)
    fp = sum(row[key] == "unsupported" and row["gold_label"] == "supported" for row in rows)
    tn = sum(row[key] == "supported" and row["gold_label"] == "supported" for row in rows)
    fn_answered = sum(row[key] == "supported" and row["gold_label"] == "unsupported" for row in rows)
    abstain_negative = sum(row[key] not in BINARY and row["gold_label"] == "unsupported" for row in rows)
    abstain_positive = sum(row[key] not in BINARY and row["gold_label"] == "supported" for row in rows)
    answered, total = tp + fp + tn + fn_answered, len(rows)
    negatives = sum(row["gold_label"] == "unsupported" for row in rows)
    fn = fn_answered + abstain_negative
    return {"n_cases": total, "n_answered": answered, "n_abstained": total - answered,
        "label_counts": predicted,
        "gold_counts": {"supported": total - negatives, "unsupported": negatives},
        "coverage": _ratio(answered, total), "abstention_rate": _ratio(total - answered, total),
        "accuracy_on_answered": _ratio(tp + tn, answered), "correct_over_all": _ratio(tp + tn, total),
        "precision_unsupported": _ratio(tp, tp + fp), "recall_unsupported": _ratio(tp, negatives),
        "f1_unsupported": _ratio(2 * tp, 2 * tp + fp + fn),
        "recall_unsupported_answered_only": _ratio(tp, tp + fn_answered),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn_answered": fn_answered,
                      "abstained_unsupported": abstain_negative, "abstained_supported": abstain_positive,
                      "fn_including_abstention": fn}}


def _gold_evaluation(rows):
    with_gold = [row for row in rows if row["gold_label"] is not None]
    paired = [row for row in with_gold if row["verifier_a_label"] in BINARY and row["verifier_b_label"] in BINARY]
    a, b = (_gold_metrics(with_gold, name) for name in ("verifier_a", "verifier_b"))
    paired_a, paired_b = (_gold_metrics(paired, name) for name in ("verifier_a", "verifier_b"))
    outcomes = Counter()
    for row in paired:
        outcomes[(row["verifier_a_label"] == row["gold_label"], row["verifier_b_label"] == row["gold_label"])] += 1
    return {"n_with_gold": len(with_gold), "n_without_gold": len(rows) - len(with_gold),
        "verifier_a": a, "verifier_b": b,
        "both_answered_binary": {"n_cases": len(paired), "coverage_of_gold": _ratio(len(paired), len(with_gold)),
            "verifier_a": paired_a, "verifier_b": paired_b,
            "paired_correctness": {"both_correct": outcomes[(True, True)], "both_wrong": outcomes[(False, False)],
                                   "a_correct_b_wrong": outcomes[(True, False)], "a_wrong_b_correct": outcomes[(False, True)]}}}


def build_report(verifier_a, verifier_b, gold=None, *, cases=None,
                 verifier_a_name="视觉核验器 A", verifier_b_name="视觉裁判 B",
                 gold_reference=None, comparison_notes=None):
    """Build paired agreement and optional, explicitly external-gold metrics.

    Verifier case-ID sets must be exactly equal. Gold may cover all cases or an
    identified subset; extra gold IDs are rejected. All supplied claim/image
    identity fields must agree. Labels-only mappings are accepted but explicitly
    reported as lacking model-input metadata verification. ``cases`` can supply
    canonical metadata; it does not prove an opaque model actually used it.
    """
    a, b = _records(verifier_a), _records(verifier_b)
    if not a or set(a) != set(b):
        raise ValueError("Verifier inputs need identical, nonempty case-ID sets")
    g = _records(gold, gold=True) if gold is not None else {}
    if gold is not None and (not g or set(g) - set(a)):
        raise ValueError("Gold must be a nonempty subset of the compared case IDs")
    canonical = _case_metadata(cases)
    if cases is not None and set(canonical) != set(a):
        raise ValueError("Canonical cases must match the full compared case-ID set")
    if any(not isinstance(name, str) or not name.strip() for name in (verifier_a_name, verifier_b_name)):
        raise ValueError("Verifier names must be nonempty text")
    if isinstance(comparison_notes, (str, bytes)):
        raise ValueError("comparison_notes must be a sequence of text notes")
    try:
        notes = [] if comparison_notes is None else list(comparison_notes)
    except TypeError as exc:
        raise ValueError("comparison_notes must be a sequence of text notes") from exc
    if any(not isinstance(note, str) for note in notes):
        raise ValueError("comparison_notes must be a sequence of text notes")
    joined, input_identity_counts = [], Counter()
    for cid, entry in a.items():
        source = [entry["row"], b[cid]["row"]]
        if cid in canonical:
            source.append(canonical[cid])
        if cid in g:
            source.append(g[cid]["row"])
        meta = _identity(source, cid)
        identity_a = all(key in entry["row"] for key in ("claim_text", "image_group"))
        identity_b = all(key in b[cid]["row"] for key in ("claim_text", "image_group"))
        input_identity_counts["verifier_a_with_input_identity"] += identity_a
        input_identity_counts["verifier_b_with_input_identity"] += identity_b
        input_identity_counts["both_with_matching_input_identity"] += identity_a and identity_b
        input_identity_counts["canonical_metadata_available"] += cid in canonical
        label_a, label_b = entry["label"], b[cid]["label"]
        flags = []
        if label_a in BINARY and label_b in BINARY and label_a != label_b:
            flags.append("binary_disagreement")
        if label_a is None:
            flags.append("verifier_a_invalid")
        if label_b is None:
            flags.append("verifier_b_invalid")
        if label_a == "uncertain" or label_b == "uncertain":
            flags.append("has_uncertain_judgment")
        gold_label = g[cid]["label"] if cid in g else None
        if gold_label is not None:
            if label_a in BINARY and label_a != gold_label:
                flags.append("verifier_a_differs_from_gold")
            if label_b in BINARY and label_b != gold_label:
                flags.append("verifier_b_differs_from_gold")
        joined.append({"case_id": cid, **meta, "kind": meta.get("kind", "unspecified"),
            "verifier_a_label": label_a, "verifier_b_label": label_b,
            "gold_label": gold_label,
            "verifier_a_evidence": _evidence(entry["row"]), "verifier_b_evidence": _evidence(b[cid]["row"]),
            "comparison_flags": flags})
    by_type = {}
    for kind in sorted({row["kind"] for row in joined}):
        subset = [row for row in joined if row["kind"] == kind]
        by_type[kind] = {"agreement": _agreement(subset)}
        if any(row["gold_label"] is not None for row in subset):
            by_type[kind]["gold_evaluation"] = _gold_evaluation(subset)
    groups = {row["image_group"] for row in joined if row.get("image_group")}
    report = {"schema": "visual_verifier_comparison_v1", "reference_mode": "external_gold" if g else "method_agreement_only",
        "verifiers": {"verifier_a": verifier_a_name, "verifier_b": verifier_b_name},
        "n_cases": len(joined), "n_image_groups_with_metadata": len(groups),
        "input_identity_checks": dict(input_identity_counts), "agreement": _agreement(joined), "by_type": by_type,
        "flag_counts": dict(Counter(flag for row in joined for flag in row["comparison_flags"])),
        "comparison_notes": notes,
        "definitions": {
            "unsupported_is_positive_class": True,
            "agreement": "Both methods answered supported/unsupported; uncertain and invalid are excluded from its denominator and counted separately.",
            "abstention": "uncertain and null/invalid are both abstentions; neither is silently mapped to unsupported.",
            "accuracy_on_answered": "Correct binary answers divided by binary answers, on cases with supplied external gold only.",
            "correct_over_all": "Correct binary answers divided by all gold-labelled cases, retaining abstentions in the denominator.",
            "recall_unsupported": "True unsupported predictions divided by all unsupported gold cases; abstentions are missed detections.",
            "f1_unsupported": "F1 using unsupported precision and recall including abstentions as missed unsupported cases.",
            "matched_answered": "Both methods' metrics recomputed on the same jointly answered gold subset; still conditional on that subset.",
            "input_identity": "All supplied shared immutable fields must match. Labels-only mappings verify IDs only; canonical metadata does not establish what an opaque judge saw."},
        "limitations": [
            "Method agreement does not establish factual correctness. A second model's judgments are not promoted to ground truth.",
            "Differences may arise from model, prompt, context, label space, or batching; this compares judging procedures unless these factors are controlled.",
            "Metrics with gold describe the supplied gold subset; reference provenance and representativeness require separate verification.",
            "No confidence intervals are computed. Claims within an image can be dependent; naive independent-fact intervals would be inappropriate."],
        "case_results": joined}
    if g:
        report["gold_reference"] = gold_reference or "caller_supplied_external_labels; provenance not verified by this utility"
        report["gold_evaluation"] = _gold_evaluation(joined)
    return report


def _number(value, *, percentage=False):
    if value is None:
        return "—"
    return f"{100 * value:.2f}%" if percentage else f"{value:.4f}"


def render_report(report):
    names, agreement = report["verifiers"], report["agreement"]
    paired = agreement["both_answered_binary"]
    lines = ["# 视觉事实核验器比较", "", f"A：{names['verifier_a']}；B：{names['verifier_b']}。共 {report['n_cases']} 条相同 ID 的声明。", "",
        "比较结果可能同时受到模型、提示词、上下文和输出规则影响；未控制这些因素时，应解释为两套判别流程的比较。", "",
        "| 方法 | 支持 | 反驳 | 不确定 | 无效/未答 | 二分类覆盖率 |", "|---|---:|---:|---:|---:|---:|"]
    for key in ("verifier_a", "verifier_b"):
        counts = agreement["label_counts"][key]
        lines.append(f"| {names[key]} | {counts['supported']} | {counts['unsupported']} | {counts['uncertain']} | {counts['invalid']} | {_number(agreement['binary_coverage'][key], percentage=True)} |")
    lines += ["", f"双方都作出支持/反驳判断的共有 {paired['n_cases']} 条，其中 {paired['agreements']} 条一致、"
              f"{paired['disagreements']} 条分歧，一致率 {_number(paired['agreement_rate'], percentage=True)}。",
              "一致率只表示两个方法意见相同，不能解释为准确率或负例精度。", "",
              "| A 判断 / B 判断 | 支持 | 反驳 | 不确定 | 无效/未答 |", "|---|---:|---:|---:|---:|"]
    for state, label in (("supported", "支持"), ("unsupported", "反驳"), ("uncertain", "不确定"), ("invalid", "无效/未答")):
        counts = agreement["cross_tab_a_rows_b_columns"][state]
        lines.append("| " + label + " | " + " | ".join(str(counts[other]) for other in STATES) + " |")
    if "gold_evaluation" in report:
        gold = report["gold_evaluation"]
        lines += ["", "## 对外部参考标签的评价", "", f"参考来源：{report['gold_reference']}。"
                  f"有外部标签 {gold['n_with_gold']} 条，无外部标签 {gold['n_without_gold']} 条；以下指标只用有标签部分。", "",
                  "| 方法 | 覆盖率 | 已回答准确率 | 正确数/全部参考样本 | 负例精度 | 负例召回 | 负例 F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for key in ("verifier_a", "verifier_b"):
            values = gold[key]
            metrics = [values[field] for field in ("coverage", "accuracy_on_answered", "correct_over_all", "precision_unsupported", "recall_unsupported", "f1_unsupported")]
            lines.append("| " + names[key] + " | " + " | ".join(_number(v, percentage=True) for v in metrics) + " |")
        joint = gold["both_answered_binary"]
        lines += ["", "负例指 unsupported。召回和 F1 将参考负例上的不确定/未答计为未检出；已回答准确率需连同覆盖率阅读。", "",
                  f"双方共同回答的参考子集有 {joint['n_cases']} 条，占参考集 {_number(joint['coverage_of_gold'], percentage=True)}。"
                  f"在这一相同子集上，A 准确率 {_number(joint['verifier_a']['accuracy_on_answered'], percentage=True)}，"
                  f"B 准确率 {_number(joint['verifier_b']['accuracy_on_answered'], percentage=True)}。"]
    else:
        lines += ["", "**本次没有外部真实标签，因此不报告准确率、负例精度、召回或 F1，也不把 B 的标签当作真值。**"]
    lines += ["", "## 按声明类型比较", "", "| 类型 | 声明数 | 共同二分类数 | 一致率 |", "|---|---:|---:|---:|"]
    for kind, value in report["by_type"].items():
        subset = value["agreement"]
        pair = subset["both_answered_binary"]
        lines.append(f"| {kind} | {subset['n_cases']} | {pair['n_cases']} | {_number(pair['agreement_rate'], percentage=True)} |")
    if report["comparison_notes"]:
        lines += ["", "## 本次比较说明", ""] + ["- " + note for note in report["comparison_notes"]]
    lines += ["", "## 校验与限制", "",
              "所有可用的同 ID 声明文本和图片分组元数据都经过一致性检查。若仅提供 ID→标签映射，无法核对模型实际看到的输入；详见 results.json 中 input_identity_checks。",
              "同图声明可能相关，本工具不提供按事实独立假设计算的置信区间。", "",
              "逐条结果见 details/case_comparisons.jsonl；方法间或对外部标签的分歧、不确定及无效输出见 details/disagreements.jsonl。", ""]
    return "\n".join(lines)


def _atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix="." + path.name, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(value)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_outputs(output_dir, report):
    """Publish compact entry reports and keep per-case artifacts under details/."""
    directory = Path(output_dir)
    case_rows = report["case_results"]
    summary = {key: value for key, value in report.items() if key != "case_results"}
    summary["artifacts"] = {"case_results": "details/case_comparisons.jsonl", "disagreements": "details/disagreements.jsonl"}
    def rows_text(rows):
        return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    _atomic_text(directory / "details/case_comparisons.jsonl", rows_text(case_rows))
    _atomic_text(directory / "details/disagreements.jsonl", rows_text(row for row in case_rows if row["comparison_flags"]))
    _atomic_text(directory / "results.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(directory / "results.md", render_report(report))
    return {"results": str(directory / "results.md"), "n_cases": report["n_cases"], "reference_mode": report["reference_mode"]}
