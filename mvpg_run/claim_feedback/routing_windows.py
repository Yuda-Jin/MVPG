"""Attempt-window routing diagnostics rebuilt from committed training history.

These counts describe the existing feedback and optimizer decisions. They do
not add a visual verifier or estimate held-out hallucination accuracy.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import statistics
import tempfile

from .training_diagnostics import (accumulate_loss_statistics, empty_loss_statistics,
                                   named_training_scalars, summarize_loss_statistics)


COUNT_KEYS = ("attempted", "correction_updates", "retention_updates", "skipped",
    "correction_attempts", "retention_attempts", "skipped_feedback_attempts",
    "correction_skipped", "retention_skipped")
DIAGNOSTIC_KEYS = ("negative_claims", "answers_with_negative_claims", "uncertain_claims",
    "answers_with_uncertain_claims", "claim_statistics_available_attempts",
    "claim_statistics_unavailable_attempts", "answers_with_verifiable_claims",
    "feedback_failed_attempts", "no_verifiable_claims_attempts",
    "unresolved_without_negative_attempts", "unverified_rejected_claims_attempts",
    "response_words_sum", "response_words_observed_attempts", "response_characters_sum",
    "response_characters_observed_attempts", "rejected_candidate_count_sum",
    "rejected_candidate_count_observed_attempts", "answers_with_rejected_candidates")
LABEL_KEYS = ("positive_claims", "negative_claims", "uncertain_claims")
ALIGNMENT_KEYS = ("n_unresolved_claims", "n_truncated_claims", "n_boundary_crossing_claims")


def _empty():
    return {"counts": Counter({key: 0 for key in COUNT_KEYS}),
            "diagnostics": Counter({key: 0 for key in DIAGNOSTIC_KEYS}),
            "reason_counts": Counter(), "skip_reason_counts": Counter(),
            "feedback_status_counts": Counter(), "alignment_counts": Counter(),
            "loss_statistics": empty_loss_statistics()}


def _validate(row):
    if not isinstance(row, dict) or type(row.get("attempt")) is not int or row["attempt"] < 1:
        raise ValueError("Routing window rows need a positive integer attempt")
    if row.get("feedback_routing") != "split_nll_kl":
        raise ValueError("Routing windows require explicit split_nll_kl feedback routing")
    branch = row.get("update_branch")
    if branch not in ("correction", "retention", "skip") or type(row.get("skipped")) is not bool:
        raise ValueError("Routing window rows need an update branch and boolean skipped flag")
    if branch == "skip" and not row["skipped"]:
        raise ValueError("The skip feedback route cannot contain a parameter update")
    for key in ("reason", "feedback_status"):
        if key in row and (not isinstance(row[key], str) or not row[key]):
            raise ValueError(f"Routing window {key} must be a nonempty string")
    for key in LABEL_KEYS:
        if key in row and (type(row[key]) is not int or row[key] < 0):
            raise ValueError(f"Routing window {key} must be a nonnegative integer")
    for key in ("response_words", "response_characters", "rejected_candidate_count"):
        if row.get(key) is not None and (type(row[key]) is not int or row[key] < 0):
            raise ValueError(f"Routing window {key} must be null or a nonnegative integer")
    alignment = row.get("alignment", {})
    if not isinstance(alignment, dict):
        raise ValueError("Routing window alignment statistics must be an object")
    for key in ALIGNMENT_KEYS:
        if key in alignment and (type(alignment[key]) is not int or alignment[key] < 0):
            raise ValueError(f"Routing window {key} must be a nonnegative integer")
    named_training_scalars(row)


def _accumulate(bucket, row):
    counts, diagnostic = bucket["counts"], bucket["diagnostics"]
    branch, skipped = row["update_branch"], row["skipped"]
    counts["attempted"] += 1
    if branch == "skip":
        counts["skipped_feedback_attempts"] += 1
    else:
        counts[branch + "_attempts"] += 1
        counts[branch + ("_skipped" if skipped else "_updates")] += 1
    counts["skipped"] += skipped
    reason, status = row.get("reason", "not_recorded"), row.get("feedback_status", "not_recorded")
    bucket["reason_counts"][reason] += 1
    bucket["feedback_status_counts"][status] += 1
    if skipped:
        bucket["skip_reason_counts"][reason] += 1
    unavailable = status == "feedback_failed" or reason == "feedback_failed" or bool(row.get("feedback_error"))
    diagnostic["feedback_failed_attempts"] += unavailable
    for value in ("no_verifiable_claims", "unresolved_without_negative", "unverified_rejected_claims"):
        diagnostic[value + "_attempts"] += reason == value or status == value
    # Failed decomposition emits zero label counters in existing logs. Those
    # zeros mean unavailable feedback, not a verified absence of hallucination.
    available = not unavailable and all(key in row for key in LABEL_KEYS)
    diagnostic["claim_statistics_available_attempts"] += available
    diagnostic["claim_statistics_unavailable_attempts"] += not available
    if available:
        diagnostic["answers_with_verifiable_claims"] += sum(row[key] for key in LABEL_KEYS) > 0
        for polarity in ("negative", "uncertain"):
            diagnostic[polarity + "_claims"] += row[polarity + "_claims"]
            diagnostic["answers_with_" + polarity + "_claims"] += row[polarity + "_claims"] > 0
    for key in ("response_words", "response_characters", "rejected_candidate_count"):
        if row.get(key) is not None:
            diagnostic[key + "_sum"] += row[key]
            diagnostic[key + "_observed_attempts"] += 1
    if row.get("rejected_candidate_count") is not None:
        diagnostic["answers_with_rejected_candidates"] += row["rejected_candidate_count"] > 0
    alignment = row.get("alignment", {})
    for key in ALIGNMENT_KEYS:
        if key in alignment:
            bucket["alignment_counts"][key] += alignment[key]
    accumulate_loss_statistics(bucket["loss_statistics"], row)


def _proportions(bucket):
    counts, diagnostic = bucket["counts"], bucket["diagnostics"]
    n = counts["attempted"]
    if not n:
        return None
    return {
        "successful_updates_and_skips": {key: counts[key] / n for key in
            ("correction_updates", "retention_updates", "skipped")},
        "feedback_routes": {key: counts[key] / n for key in
            ("correction_attempts", "retention_attempts", "skipped_feedback_attempts")},
        "within_route_skips_per_attempt": {key: counts[key] / n for key in
            ("correction_skipped", "retention_skipped")},
        "observed_negative_answer_share": diagnostic["answers_with_negative_claims"] / n,
        "claim_statistics_available_share": diagnostic["claim_statistics_available_attempts"] / n,
        "feedback_failed_share": diagnostic["feedback_failed_attempts"] / n,
        "rejected_candidate_answer_share": diagnostic["answers_with_rejected_candidates"] / n,
    }


def _window(bucket, start, size, index):
    n = bucket["counts"]["attempted"]
    complete = n == size
    result = {"window_index": index, "first_attempt": start, "last_attempt": start + n - 1,
        "planned_last_attempt": start + size - 1, "window_size": size,
        "status": "complete" if complete else "partial", "denominator": n,
        **{key: dict(value) for key, value in bucket.items() if key != "loss_statistics"},
        "loss_statistics": summarize_loss_statistics(bucket["loss_statistics"]),
        "proportions": _proportions(bucket) if complete else None,
        "partial_proportions": None if complete else _proportions(bucket)}
    labelled = bucket["diagnostics"]["answers_with_verifiable_claims"]
    result["negative_answer_share_of_answers_with_claims"] = (
        bucket["diagnostics"]["answers_with_negative_claims"] / labelled if labelled else None)
    result["observed_negative_claims_per_100_attempts"] = (
        bucket["diagnostics"]["negative_claims"] * 100 / n if complete else None)
    diagnostic = bucket["diagnostics"]
    result["response_statistics"] = {}
    for key in ("response_words", "response_characters", "rejected_candidate_count"):
        observed = diagnostic[key + "_observed_attempts"]
        result["response_statistics"][key] = {"observed_attempts": observed,
            "unavailable_attempts": n - observed,
            "mean": diagnostic[key + "_sum"] / observed if observed else None}
    rejected_observed = diagnostic["rejected_candidate_count_observed_attempts"]
    result["rejected_candidate_answer_share_of_observed"] = (
        diagnostic["answers_with_rejected_candidates"] / rejected_observed if rejected_observed else None)
    return result


def _trend_series(window):
    rates = window["proportions"]
    return {**rates["successful_updates_and_skips"], **rates["feedback_routes"],
        "observed_negative_answer_share": rates["observed_negative_answer_share"],
        "claim_statistics_available_share": rates["claim_statistics_available_share"],
        "feedback_failed_share": rates["feedback_failed_share"],
        "observed_negative_claims_per_100_attempts": window["observed_negative_claims_per_100_attempts"],
        "rejected_candidate_answer_share": rates["rejected_candidate_answer_share"],
        **{"mean_" + key: value["mean"] for key, value in window["response_statistics"].items()}}


def _stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"observed_windows": 0, "mean": None, "population_stddev": None, "min": None, "max": None}
    return {"observed_windows": len(values), "mean": statistics.fmean(values), "population_stddev": statistics.pstdev(values),
            "min": min(values), "max": max(values)}


def _trends(windows):
    result = {"complete_windows_used": len(windows),
        "note": "Descriptive window statistics only. No convergence, plateau or true hallucination-rate conclusion is inferred."}
    if not windows:
        return dict(result, status="no_complete_windows", early_windows=[], late_windows=[], trailing_windows=[], series={})
    series = [_trend_series(window) for window in windows]
    all_stats = {key: _stats([row[key] for row in series]) for key in series[0]}
    if len(windows) < 2:
        return dict(result, status="insufficient_windows_for_early_late_comparison",
                    early_windows=[], late_windows=[], trailing_windows=[windows[0]["window_index"]],
                    series={key: {"all": value, "trailing_up_to_10": value} for key, value in all_stats.items()})
    group_size = min(5, len(windows) // 2)
    return dict(result, status="descriptive_comparison_available", group_size=group_size,
        early_windows=[row["window_index"] for row in windows[:group_size]],
        late_windows=[row["window_index"] for row in windows[-group_size:]],
        trailing_windows=[row["window_index"] for row in windows[-10:]],
        series={key: {"all": all_stats[key], "early": _stats([row[key] for row in series[:group_size]]),
            "late": _stats([row[key] for row in series[-group_size:]]),
            "trailing_up_to_10": _stats([row[key] for row in series[-10:]]),
            "late_minus_early_mean": (_stats([row[key] for row in series[-group_size:]])["mean"]
                - _stats([row[key] for row in series[:group_size]])["mean"]
                if _stats([row[key] for row in series[-group_size:]])["mean"] is not None
                and _stats([row[key] for row in series[:group_size]])["mean"] is not None else None)} for key in series[0]})


def _atomic_text(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _pct(value):
    return f"{value * 100:.1f}%"


def _render(summary):
    definition = summary["window_definition"]
    size = definition["window_size"]
    lines = ["# 续训路由窗口统计", "",
        f"仅统计第 {definition['first_included_attempt']} 次起的新推理；前 {definition['excluded_through_attempt']} 次不计入。窗口大小为 {size} 次已提交推理，跳过更新的回答也占一次推理。",
        "", f"已记录 {summary['recorded_attempts']} 次新推理，完整窗口 {summary['complete_window_count']} 个。恢复时依据已封存历史重新构建，旧窗口文件不作为恢复依据。",
        "", "## 完整窗口：实际更新与跳过", "",
        "纠错更新、KL更新、跳过三列互斥，合计100%；纠错路由被选中不代表完成了纠错更新。",
        "", "| 推理区间 | 纠错更新数 / 占比 | KL更新数 / 占比 | 跳过数 / 占比 |", "|---|---:|---:|---:|"]
    windows = summary["complete_windows"]
    for row in windows:
        p = row["proportions"]["successful_updates_and_skips"]
        lines.append(f"| {row['first_attempt']}–{row['last_attempt']} | " + " | ".join(f"{row['counts'][key]} / {_pct(p[key])}" for key in
            ("correction_updates", "retention_updates", "skipped")) + " |")
    if not windows:
        lines += ["", "尚无完整窗口；不发布完整窗口比例。"]
    lines += ["", "## 完整窗口：按更新分支统计loss", "",
        "各均值只使用对应分支成功更新且记录了该值的回答，括号是有效记录数；未记录不补0。纠错负NLL的优化方向为上升，正NLL为下降；KL列为未乘系数的原始KL。after−before仅在实际执行更新后复核时可用。在线样本在变化，这些均值不是固定验证集的收敛曲线。",
        "", "| 推理区间 | 正NLL | 负NLL | 正NLL变化 | 负NLL变化 | 原始KL | 原始KL变化 | 加权KL优化loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in windows:
        scalar = row["loss_statistics"]
        cells = []
        for branch, key in (("correction", "positive_nll"), ("correction", "negative_nll"),
                            ("correction", "positive_nll_delta"), ("correction", "negative_nll_delta"),
                            ("retention", "reference_kl"), ("retention", "reference_kl_delta"),
                            ("retention", "weighted_reference_kl")):
            value = scalar[branch]["scalars"][key]
            cells.append("—" if value["mean"] is None else f"{value['mean']:.6g} ({value['observed_updates']})")
        lines.append(f"| {row['first_attempt']}–{row['last_attempt']} | " + " | ".join(cells) + " |")
    lines += ["", "## 完整窗口：反馈路由与未执行更新", "",
        "前三个比例合计100%。分支内跳过数包含在前表的全部跳过中，不能再与全部跳过相加。",
        "", "| 推理区间 | 纠错路由 | KL路由 | 反馈直接跳过 | 纠错分支内跳过数 | KL分支内跳过数 |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in windows:
        p, c = row["proportions"]["feedback_routes"], row["counts"]
        lines.append(f"| {row['first_attempt']}–{row['last_attempt']} | " + " | ".join(_pct(p[key]) for key in
            ("correction_attempts", "retention_attempts", "skipped_feedback_attempts"))
            + f" | {c['correction_skipped']} | {c['retention_skipped']} |")
    lines += ["", "## 完整窗口：标签可用性与混淆诊断", "",
        "判负回答和判负声明直接沿用既有反馈标签，不能解释为真实幻觉率。解析失败时日志里的负声明0按不可用处理；无可核验声明、拒绝或未决也不等于模型没有幻觉。",
        "", "| 推理区间 | 已观测判负回答/全部推理 | 判负声明总数（每100推理） | 标签统计不可用 | 解析失败 | 无可核验声明 | 未决无负例 | 存在未核验的被拒声明 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in windows:
        d = row["diagnostics"]
        lines.append(f"| {row['first_attempt']}–{row['last_attempt']} | {_pct(row['proportions']['observed_negative_answer_share'])} | "
            + " | ".join(str(d[key]) for key in ("negative_claims", "claim_statistics_unavailable_attempts",
                "feedback_failed_attempts", "no_verifiable_claims_attempts", "unresolved_without_negative_attempts",
                "unverified_rejected_claims_attempts")) + " |")
    lines += ["", "## 完整窗口：回答长度与被拒候选", "",
        "长度均值只使用记录了长度的回答，包括被跳过的回答；缺失长度不当成0。被拒候选来自既有声明解析日志，数量和比例仅作诊断，不表示新的幻觉标准。",
        "", "| 推理区间 | 平均词数 | 长度记录数 | 平均字符数 | 被拒候选总数 | 含被拒候选回答/全部推理 | 拒绝统计记录数 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in windows:
        d, response = row["diagnostics"], row["response_statistics"]
        words, characters = response["response_words"]["mean"], response["response_characters"]["mean"]
        word_text, character_text = ("—" if words is None else f"{words:.2f}"), ("—" if characters is None else f"{characters:.2f}")
        lines.append(f"| {row['first_attempt']}–{row['last_attempt']} | {word_text} | "
            f"{response['response_words']['observed_attempts']} | {character_text} | {d['rejected_candidate_count_sum']} | "
            f"{_pct(row['proportions']['rejected_candidate_answer_share'])} | {d['rejected_candidate_count_observed_attempts']} |")
    partial = summary["partial_window"]
    lines += ["", "## 当前未满窗口", ""]
    if partial:
        c = partial["counts"]
        lines += [f"第 {partial['first_attempt']}–{partial['last_attempt']} 次，当前实际分母为 **{partial['denominator']}**，目标分母为 {size}。以下只列当前计数，不视为完整窗口比例。",
            "", f"纠错更新 {c['correction_updates']}，KL更新 {c['retention_updates']}，跳过 {c['skipped']}；纠错路由 {c['correction_attempts']}，KL路由 {c['retention_attempts']}，反馈直接跳过 {c['skipped_feedback_attempts']}。"]
    else:
        lines.append("当前没有未满窗口。")
    trend = summary["descriptive_trends"]
    lines += ["", "## 完整窗口的描述性变化", ""]
    if trend["status"] == "descriptive_comparison_available":
        lines += [f"早期取窗口 {', '.join(map(str, trend['early_windows']))}，后期取窗口 {', '.join(map(str, trend['late_windows']))}。波动列取最后至多10个完整窗口（{', '.join(map(str, trend['trailing_windows']))}）；不使用当前未满窗口。",
            "", "占比均值按百分数展示，占比变化和标准差按百分点展示；声明数、候选数和回答长度保留原单位。缺失记录不按0补齐，各项有效窗口数见JSON。",
            "", "| 记录项 | 早期均值 | 后期均值 | 后期−早期 | 末10窗口标准差 | 末10窗口范围 |", "|---|---:|---:|---:|---:|---:|"]
        labels = {"correction_updates": "纠错更新占比", "retention_updates": "KL更新占比", "skipped": "跳过占比",
            "correction_attempts": "纠错路由占比", "retention_attempts": "KL路由占比",
            "skipped_feedback_attempts": "反馈直接跳过占比", "observed_negative_answer_share": "已观测判负回答占全部推理",
            "claim_statistics_available_share": "标签统计可用占比", "feedback_failed_share": "解析失败占比",
            "observed_negative_claims_per_100_attempts": "每100推理的已观测判负声明数",
            "rejected_candidate_answer_share": "含被拒候选回答占全部推理", "mean_response_words": "平均回答词数",
            "mean_response_characters": "平均回答字符数", "mean_rejected_candidate_count": "平均被拒候选数（仅已记录回答）"}
        for key, values in trend["series"].items():
            scale = 1 if key == "observed_negative_claims_per_100_attempts" or key.startswith("mean_") else 100
            unit = "" if scale == 1 else "个百分点"
            fmt = lambda value: "—" if value is None else f"{value * scale:.2f}"
            lines.append(f"| {labels[key]} | {fmt(values['early']['mean'])} | {fmt(values['late']['mean'])} | "
                f"{fmt(values['late_minus_early_mean'])} {unit} | {fmt(values['trailing_up_to_10']['population_stddev'])} | "
                f"{fmt(values['trailing_up_to_10']['min'])}–{fmt(values['trailing_up_to_10']['max'])} |")
    else:
        lines.append("完整窗口不足两个，暂不比较早期和后期。")
    lines += ["", "以上只描述既有路由标签和更新行为，不自动判断收敛、平台或真实幻觉率。详细的全部原因计数、跳过原因和对齐诊断保存在同名JSON中。", ""]
    return "\n".join(lines)


class RoutingWindowRecorder:
    def __init__(self, root, *, start_attempt=1000, window_size=100):
        if type(start_attempt) is not int or start_attempt < 0:
            raise ValueError("start_attempt must be a nonnegative integer")
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        self.root, self.start_attempt, self.window_size = Path(root), start_attempt, window_size
        self._buckets, self._total, self._recorded = [], _empty(), 0

    def _append(self, row):
        if self._recorded % self.window_size == 0:
            self._buckets.append(_empty())
        _accumulate(self._buckets[-1], row)
        _accumulate(self._total, row)
        self._recorded += 1

    def rebuild(self, history_rows):
        """Replace derived output using a validated full or new-only prefix."""
        rebuilt = RoutingWindowRecorder(self.root, start_attempt=self.start_attempt, window_size=self.window_size)
        previous = None
        for row in history_rows:
            if not isinstance(row, dict) or type(row.get("attempt")) is not int or row["attempt"] < 1:
                raise ValueError("Sealed routing history contains an invalid attempt")
            attempt = row["attempt"]
            if previous is None and attempt not in (1, self.start_attempt + 1):
                raise ValueError("Sealed routing history must begin at attempt 1 or start_attempt + 1")
            if previous is not None and attempt != previous + 1:
                raise ValueError("Sealed routing history must have contiguous attempts")
            previous = attempt
            if attempt > self.start_attempt:
                _validate(row)
                rebuilt._append(row)
        if previous is not None and previous < self.start_attempt:
            raise ValueError("Sealed routing history ends before the excluded baseline")
        self._buckets, self._total, self._recorded = rebuilt._buckets, rebuilt._total, rebuilt._recorded
        self.publish()
        return self.summary()

    def record(self, committed_row):
        """Record the next durable journal row, including every skipped update."""
        _validate(committed_row)
        if committed_row["attempt"] != self.start_attempt + self._recorded + 1:
            raise ValueError("Routing windows require the next contiguous committed attempt")
        self._append(committed_row)
        self.publish()

    def summary(self):
        windows = [_window(bucket, self.start_attempt + i * self.window_size + 1,
                           self.window_size, i + 1) for i, bucket in enumerate(self._buckets)]
        complete = [row for row in windows if row["status"] == "complete"]
        partial = next((row for row in windows if row["status"] == "partial"), None)
        return {"schema": "routed_training_windows_v1", "feedback_routing": "split_nll_kl",
            "window_definition": {"excluded_through_attempt": self.start_attempt,
                "first_included_attempt": self.start_attempt + 1, "window_size": self.window_size,
                "unit": "committed_image_generation_attempts", "recovery_source": "sealed_history_prefix"},
            "recorded_attempts": self._recorded, "last_attempt": self.start_attempt + self._recorded,
            "complete_window_count": len(complete), "complete_windows": complete, "partial_window": partial,
            "totals": {**{key: dict(value) for key, value in self._total.items() if key != "loss_statistics"},
                       "loss_statistics": summarize_loss_statistics(self._total["loss_statistics"])},
            "descriptive_trends": _trends(complete)}

    def publish(self):
        summary = self.summary()
        _atomic_text(self.root / "routing_windows.json", json.dumps(summary, ensure_ascii=False,
            sort_keys=True, indent=2, allow_nan=False) + "\n")
        _atomic_text(self.root / "routing_windows.md", _render(summary))
        rows = summary["complete_windows"] + ([summary["partial_window"]] if summary["partial_window"] else [])
        _atomic_text(self.root / "routing_windows.jsonl", "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows))
