"""Paired selection audit of frozen verifier outputs; no model/API inference.

The existing author-reference set is used for model selection, not as an unseen
final test. No thresholds are searched and no training labels are rewritten.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics

BINARY = {"supported", "unsupported"}


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate case ID")
    return result


def metrics(gold, labels):
    if set(gold) != set(labels):
        raise ValueError("Predictions and reference labels need identical case IDs")
    tp = fp = tn = fn = abstained = 0
    for cid, row in gold.items():
        label = labels[cid]
        truth = row["gold_label"]
        if truth not in BINARY:
            raise ValueError("Reference labels must be binary")
        tp += truth == label == "unsupported"
        fp += truth == "supported" and label == "unsupported"
        tn += truth == label == "supported"
        fn += truth == "unsupported" and label != "unsupported"
        abstained += label not in BINARY
    n = len(gold)
    return {"cases": n, "tp": tp, "fp": fp, "tn": tn, "fn_including_abstention": fn,
            "abstained": abstained, "coverage": (n - abstained) / n if n else None,
            "negative_precision": tp / (tp + fp) if tp + fp else None,
            "negative_recall": tp / (tp + fn) if tp + fn else None,
            "negative_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def conservative_agreement(a, b):
    """Only matched binary decisions are eligible; disagreement abstains."""
    return a if a == b and a in BINARY else "uncertain"


def run(root, output):
    gold = read_rows(root / "gold_30images/gold.jsonl")
    verified = json.loads((root / "details/final_verification.json").read_text(encoding="utf-8"))
    raw = {}
    sources = {}
    for name in ("faithscore", "spancalib", "deepseek"):
        path = root / (name + "_gold/details/verified.jsonl")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != verified["runs"][name + "_gold"]["sha256"]:
            raise ValueError("Archived verifier output changed: " + name)
        raw[name] = read_rows(path)
        if set(raw[name]) != set(gold):
            raise ValueError("Incomplete frozen verifier output")
        for cid, row in raw[name].items():
            if any(row[key] != gold[cid][key] for key in ("claim_text", "image_group")):
                raise ValueError("Verifier input identity differs")
        sources[name] = {"path": str(path.resolve()), "sha256": digest}
    labels = {name: {cid: row["verifier_result"]["label"] for cid, row in rows.items()} for name, rows in raw.items()}
    labels["faithscore_spancalib_agreement"] = {
        cid: conservative_agreement(labels["faithscore"][cid], labels["spancalib"][cid]) for cid in gold}
    labels["spancalib_deepseek_agreement"] = {
        cid: conservative_agreement(labels["spancalib"][cid], labels["deepseek"][cid]) for cid in gold}
    measured = {name: metrics(gold, values) for name, values in labels.items()}
    grouped = defaultdict(list)
    for cid, row in gold.items():
        grouped[row["image_group"]].append(cid)
    # Same image resamples for both methods preserve the paired design. Facts
    # from one image are never treated as independent bootstrap observations.
    group_names = sorted(grouped)
    rng = random.Random(42)
    differences = defaultdict(list)
    for _ in range(2000):
        counts = {name: [0, 0, 0] for name in ("faithscore", "spancalib")}
        for image in rng.choices(group_names, k=len(group_names)):
            for cid in grouped[image]:
                truth = gold[cid]["gold_label"] == "unsupported"
                for name in counts:
                    pred = labels[name][cid] == "unsupported"
                    counts[name][0] += truth and pred
                    counts[name][1] += not truth and pred
                    counts[name][2] += truth
        a, b = counts["spancalib"], counts["faithscore"]
        if sum(a[:2]) and sum(b[:2]):
            differences["negative_precision"].append(a[0] / sum(a[:2]) - b[0] / sum(b[:2]))
        if a[2]:
            differences["negative_recall"].append(a[0] / a[2] - b[0] / b[2])
    intervals = {}
    for name, values in differences.items():
        values.sort()
        intervals[name] = {"observed_difference": measured["spancalib"][name] - measured["faithscore"][name],
            "percentile_95_interval": [values[int(.025 * (len(values) - 1))], values[int(.975 * (len(values) - 1))]],
            "resamples": len(values), "unit": "images", "seed": 42}
    per_image = []
    for image, cids in grouped.items():
        subset = {cid: gold[cid] for cid in cids}
        per_image.append({"image_group": image, "image": gold[cids[0]]["image"],
                          "metrics": {name: metrics(subset, {cid: values[cid] for cid in cids}) for name, values in labels.items()}})
    examples = {"spancalib_false_positive": [], "spancalib_extra_true_negative": []}
    for cid, row in gold.items():
        if labels["spancalib"][cid] != "unsupported":
            continue
        category = ("spancalib_false_positive" if row["gold_label"] == "supported" else
                    "spancalib_extra_true_negative" if labels["faithscore"][cid] != "unsupported" else None)
        if category and len(examples[category]) < 4:
            examples[category].append({key: row[key] for key in ("case_id", "image", "claim_text", "gold_label")} |
                {"faithscore": labels["faithscore"][cid], "spancalib": labels["spancalib"][cid], "deepseek": labels["deepseek"][cid]})
    report = {"schema": "visual_verifier_selection_v1", "evaluation_mode": "offline_reanalysis_of_completed_frozen_predictions",
        "cases": len(gold), "images": len(grouped), "sources": sources,
        "gold_sha256": hashlib.sha256((root / "gold_30images/gold.jsonl").read_bytes()).hexdigest(),
        "metrics": measured, "paired_image_bootstrap_spancalib_minus_faithscore": intervals,
        "per_image": per_image, "examples": examples,
        "selection": "Retain frozen FaithScore LLaVA-13B for the current training baseline; SpanCalib is not yet a precision-safe replacement.",
        "limitations": ["Finite author-released reference labels, polarity and exclusions follow the archived audit.",
                        "This set is used for selection; no threshold tuning or new held-out test is claimed.",
                        "Agreement filters are post-hoc diagnostics and do not establish true visual support.",
                        "No GPU/API inference, student training or benchmark rerun was performed."]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 当前训练基准的事实判别器选型", "", "本次复核已完成的冻结预测，不重复GPU或API推理，不修改训练伪标签。", "",
             f"参考集：{len(grouped)}张图片，{len(gold)}条去重且标签一致的作者事实。", "",
             "| 判别器／诊断规则 | 负例精度 | 负例召回 | 负例F1 | 二分类覆盖率 | 正确负例 | 误判为负 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in measured.items():
        values = ["—" if row[k] is None else f"{100 * row[k]:.2f}%" for k in ("negative_precision", "negative_recall", "negative_f1", "coverage")]
        lines.append("| " + name + " | " + " | ".join(values + [str(row["tp"]), str(row["fp"])]) + " |")
    lines += ["", "## 与当前FaithScore基准的配对比较", "",
              "以图片为单位进行2000次配对bootstrap；不把同图的多条事实当作独立图片。区间仅描述这批有限图片的抽样不确定性。", ""]
    for name, value in intervals.items():
        lo, hi = value["percentile_95_interval"]
        lines.append(f"- SpanCalib−FaithScore 的 {name}：{value['observed_difference']*100:+.2f}个百分点；95%区间 [{lo*100:+.2f}, {hi*100:+.2f}]。")
    lines += ["", "## 选择", "", "当前训练仍保留冻结的FaithScore/LLaVA-13B。SpanCalib在这批数据上多找出负例，但也带来更多误伤；不把召回提升直接等同训练反馈质量提升。双模型一致规则只作候选分析，覆盖率下降会影响KL分流，尚不直接接入训练。", "",
              "OmniHallu方法匹配，但尚未核实官方训练后核验器权重；VBackChecker模型入口仍为占位。缺失权重时不以原始Qwen或GSVA冒充论文模型。", "",
              "详细逐图统计、分歧示例和原始文件哈希见同名JSON。"]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(gold), "images": len(grouped), "metrics": measured}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("output/verifiers/faithscore_comparison"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/verifiers/selection"))
    args = parser.parse_args()
    run(args.source.resolve(), args.output_dir.resolve())
