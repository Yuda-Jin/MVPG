"""Version completed project evaluations and render the Chinese results index.

Registry files are disposable working data.  This index only adds completed
local evaluations and never removes or silently replaces an archived result.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit, parse_qsl

SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLUMNS = (
    ("object_hal_chairs", "Object CHAIRs↓ (%)"),
    ("object_hal_chairi", "Object CHAIRi↓ (%)"),
    ("mmhal_avg_score", "MMHal Score↑"),
    ("mmhal_hallucination_rate", "MMHal Hal↓ (%)"),
    ("amber_chair", "AMBER CHAIR↓ (%)"),
    ("amber_cover", "AMBER Cover↑ (%)"),
    ("amber_hal", "AMBER Hal↓ (%)"),
    ("amber_cog", "AMBER Cog↓ (%)"),
    ("pope_adv_accuracy", "POPE adv Acc↑ (%)"),
    ("pope_adv_precision", "POPE adv Precision↑ (%)"),
)
METRICS = frozenset(key for key, _ in COLUMNS)
RATIOS = frozenset(("mmhal_hallucination_rate", "pope_adv_accuracy", "pope_adv_precision"))
ALIASES = {"object_hal_gpt_chairs": "object_hal_chairs", "object_hal_gpt_chairi": "object_hal_chairi"}
ROW_KEYS = ("run_id", "method", "model", "steps", "judge", "status", "metrics", "protocol", "source", "response_lengths")
SECRET_KEYS = frozenset(("api_key", "apikey", "password", "passwd", "authorization", "access_token", "refresh_token", "client_secret", "secret_key", "credential", "credentials"))


def _missing(value):
    return value is None or value == "" or value == {} or value == []


def _secret_key(key):
    key = re.sub(r"[-\s]", "_", key.lower())
    return key in SECRET_KEYS or key.endswith(("_api_key", "_password", "_access_token", "_refresh_token", "_client_secret"))


def _validate_json(value, path="data"):
    """Reject unsafe/non-JSON metadata before any output file is touched."""
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            parts = urlsplit(value)
            if parts.username or parts.password or any(_secret_key(k) for k, _ in parse_qsl(parts.query)):
                raise ValueError(f"{path}: credential-bearing URL is not allowed")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path}: non-finite number is not allowed")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _validate_json(child, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path}: JSON keys must be strings")
            if _secret_key(key) and not _missing(child):
                raise ValueError(f"{path}.{key}: credential metadata is not allowed")
            _validate_json(child, f"{path}.{key}")
        return
    raise ValueError(f"{path}: unsupported JSON value")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _metrics(metrics):
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    result = {}
    for key, value in metrics.items():
        canonical = ALIASES.get(key, key)
        if canonical not in METRICS:
            continue
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError(f"{canonical}: metric must be finite or null")
        if value is not None and canonical in RATIOS and not 0 <= value <= 1:
            raise ValueError(f"{canonical}: expected a 0..1 ratio")
        if canonical in result and result[canonical] is not None and value is not None and result[canonical] != value:
            raise ValueError(f"Conflicting metric aliases for {canonical}")
        if canonical not in result or result[canonical] is None:
            result[canonical] = value
    return {key: result[key] for key, _ in COLUMNS if key in result}


def _row(row):
    if not isinstance(row, dict):
        raise ValueError("result rows must be objects")
    result = {key: copy.deepcopy(row.get(key)) for key in ROW_KEYS}
    for key in ("run_id", "method", "model", "judge"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
        result[key] = result[key].strip()
    steps = result["steps"]
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 0):
        raise ValueError("steps must be a nonnegative total-update count or null")
    if result["status"] not in ("complete", "completed"):
        raise ValueError("archive only accepts completed evaluations")
    result["status"] = "complete"
    result["metrics"] = _metrics(result["metrics"])
    for key in ("protocol", "source", "response_lengths"):
        if result[key] is None:
            result[key] = {}
        if not isinstance(result[key], dict):
            raise ValueError(f"{key} must be an object")
    if result["protocol"].get("response_lengths") is not None:
        if not isinstance(result["protocol"]["response_lengths"], dict):
            raise ValueError("protocol.response_lengths must be an object")
        result["response_lengths"] = _merge(result["response_lengths"], result["protocol"]["response_lengths"], result["run_id"] + ".response_lengths")
    _validate_json(result)
    return result


def _merge(previous, current, path):
    """Fill missing information while treating already published values as fixed."""
    if _missing(current):
        return copy.deepcopy(previous)
    if _missing(previous):
        return copy.deepcopy(current)
    if isinstance(previous, dict) and isinstance(current, dict):
        merged = copy.deepcopy(previous)
        for key, value in current.items():
            merged[key] = _merge(previous.get(key), value, f"{path}.{key}")
        return merged
    if previous != current:
        raise ValueError(f"Archived value changed at {path}; use a new run_id")
    return copy.deepcopy(previous)


def _labels(project_root):
    path = project_root / "docs/experiment_result_labels.json"
    if not path.exists():
        return {}
    payload = _read(path)
    if payload.get("schema_version") != SCHEMA_VERSION or not isinstance(payload.get("labels"), dict):
        raise ValueError("Unsupported experiment label schema")
    _validate_json(payload, "labels")
    if any(not isinstance(item, dict) for item in payload["labels"].values()):
        raise ValueError("Each experiment label must be an object")
    return payload["labels"]


def _apply_annotation(row, annotation, project_root):
    row = copy.deepcopy(row)
    if annotation.get("response_lengths") is not None:
        if not isinstance(annotation["response_lengths"], dict):
            raise ValueError("label response_lengths must be an object")
        row["response_lengths"] = _merge(row["response_lengths"], annotation["response_lengths"], row["run_id"] + ".response_lengths")
    local = annotation.get("local_results")
    digest = annotation.get("local_results_sha256")
    if local:
        path = project_root / local
        if path.is_file() and digest:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f"Local result hash mismatch for {row['run_id']}")
        extra = {"local_results": local}
        if digest:
            extra["local_results_sha256"] = digest
        row["source"] = _merge(row["source"], extra, row["run_id"] + ".source")
    return _row(row)


def _artifact_key(row):
    source = row["source"]
    path = source.get("results_json") or source.get("summary")
    digest = source.get("results_sha256") if source.get("results_json") else source.get("summary_sha256")
    if not path or not digest or row["steps"] is None:
        return None
    return (path, source.get("checkpoint"), row["steps"], row["judge"], digest)


def _deduplicate(rows, existing_ids, labels):
    """A renamed registration of the same evaluated artifact gets no new row."""
    order = {run_id: index for index, run_id in enumerate(labels)}
    preferred = sorted(rows, key=lambda row: (row["run_id"] not in existing_ids, row["run_id"] not in labels, order.get(row["run_id"], len(labels)), row["run_id"]))
    accepted, artifacts = [], {}
    for row in preferred:
        key = _artifact_key(row)
        previous = artifacts.get(key) if key is not None else None
        if previous is None:
            accepted.append(row)
            if key is not None:
                artifacts[key] = row
            continue
        if row["metrics"] != previous["metrics"] or row["model"] != previous["model"]:
            raise ValueError("The same evaluated artifact has conflicting results or model")
        for field in ("protocol", "source", "response_lengths"):
            previous[field] = _merge(previous[field], row[field], previous["run_id"] + "." + field)
    return sorted(accepted, key=lambda row: row["run_id"])


def _text(value):
    return str(value).replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def _number(value, precision=2):
    return "—" if value is None else f"{value:.{precision}f}"


def _count(value):
    return "—" if value is None else str(value)


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"] + ["| " + " | ".join(_text(cell) for cell in row) + " |" for row in rows]


def _render(rows, labels, project_root):
    label_order = {run_id: index for index, run_id in enumerate(labels)}

    def group(row):
        return labels.get(row["run_id"], {}).get("group") or "其他已完成实验"

    def rank(name):
        return (0 if "COCO" in name.upper() else 1 if "SA1B" in name.upper() else 2, name)

    ordered = sorted(rows, key=lambda row: (rank(group(row)), label_order.get(row["run_id"], len(labels)), row["run_id"]))
    groups = list(dict.fromkeys(group(row) for row in ordered))

    def name(row):
        return labels.get(row["run_id"], {}).get("label") or row["method"]

    lines = ["# 项目实验结果", "", "本表仅收录本项目已完成的本地实验评估，保留历次结果；不混入参考论文原报，也不收录仅完成训练的记录。", "", "## 幻觉指标", ""]
    for title in groups:
        members = [row for row in ordered if group(row) == title]
        lines += [f"### {_text(title)}", "", "本组按各自评测协议展示；跨组的数据、反馈和评测范围不同，不能直接归因于训练方法。", ""]
        entries = []
        for row in members:
            entries.append([name(row)] + [_number(row["metrics"].get(key) * (100 if key in RATIOS else 1), 3 if key == "mmhal_avg_score" else 2) if row["metrics"].get(key) is not None else "—" for key, _ in COLUMNS])
        lines += _table(["实验"] + [title for _, title in COLUMNS], entries) + [""]
    if not rows:
        lines += ["尚无已完成的项目评估。", ""]
    lines += ["## 训练设置与实际更新", "", "“总更新”是成功更新参数的次数。只有明确记录的路由计数才填入纠错与KL列，不能把总更新都算成纠错。推理次数与有效更新次数分开记录。", ""]
    entries = []
    for row in ordered:
        annotation = labels.get(row["run_id"], {})
        protocol = row["protocol"]
        counts = protocol.get("training_counts", {}) or {}
        routing = protocol.get("routing_counts", {}) or {}
        entries.append([name(row), row["model"], row["judge"], annotation.get("training_summary") or row["method"], _count(counts.get("attempted")), _count(counts.get("updated", row["steps"])), _count(routing.get("correction_updates")), _count(routing.get("retention_updates")), _count(counts.get("skipped"))])
    lines += _table(["实验", "底模", "裁判", "训练设置", "图片推理", "总更新", "纠错更新", "KL保留更新", "跳过"], entries) + ["", "## 回答长度", "", "以下为各评测集回答的平均单词数；缺失值用“—”表示，长度并非正确性或覆盖率的替代指标。", ""]
    entries = []
    for row in ordered:
        entries.append([name(row)] + [_number(row["response_lengths"].get(key, {}).get("mean_words")) for key in ("amber", "mmhal", "object")])
    lines += _table(["实验", "AMBER 平均单词数", "MMHal 平均单词数", "Object 平均单词数"], entries)
    lines += ["", "## 比较口径", "", "- 仅展示参考论文使用的10项指标。POPE与MMHal幻觉率在原始数据中为0到1的比例，表中乘100；AMBER与Object已是百分数。真实零值正常显示，缺失值显示“—”。", "- 裁判模型以各行记录为准。本批历史结果采用DeepSeek-flash替代GPT，不能直接当作官方GPT分数比较。Object字段中的历史“gpt”命名表示裁判抽取流程，实际裁判仍以记录为准；不使用本地规则提取分数代替。", "- COCO与SA1B实验训练数据和反馈方案不同，评测范围以各条协议为准；相同图片推理预算也不等于相同有效更新或纠错预算。", "- 幻觉下降应结合Cover、回答长度和保留能力分析；同一训练轨迹的多个检查点不视为独立重复实验。", "", "## 结果来源与核验", "", "完整方法、云端路径、64位SHA256、评测协议、计数与原始长度统计保存在[版本化结果数据](docs/experiment_results.json)。下表的校验值仅展示SHA256前12位，不能代替完整哈希核验。", ""]
    entries = []
    for row in ordered:
        local = row["source"].get("local_results")
        source = row["source"]
        result_file = "`" + str(source.get("results_json") or source.get("summary") or "—") + "`"
        if local and (project_root / local).is_file():
            target = Path(os.path.relpath(project_root / local, project_root)).as_posix().replace(" ", "%20")
            result_file = f"[打开结果文件](<{target}>)"
        digest = source.get("results_sha256") or source.get("summary_sha256") or source.get("local_results_sha256")
        checkpoint = source.get("checkpoint")
        checkpoint = str(checkpoint).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] if checkpoint else "—"
        entries.append([name(row), "`" + row["run_id"] + "`", result_file, checkpoint, str(digest)[:12] if digest else "—"])
    lines += _table(["实验", "完整ID", "原始结果文件", "检查点目录名", "结果SHA256前12位"], entries) + [""]
    for row in ordered:
        notes = labels.get(row["run_id"], {}).get("notes")
        if notes:
            lines.append(f"- {_text(name(row))}：{_text(notes)}")
    lines.append("")
    lines += ["## 更新方式", "", "评估完成并注册后会自动同步。手动导入已完成结果：", "", "```text", "python run/experiment_results.py --registry output/evaluations/comparison/registry.json", "```", "", "仅根据已保存数据重新生成本表（不要求缓存目录存在）：", "", "```text", "python run/experiment_results.py", "```", ""]
    return "\n".join(lines)


def _write_outputs(payloads):
    """Stage every output first, then atomically replace each complete file."""
    pending = []
    try:
        for path, content in payloads:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
                stream.write(content)
                pending.append((Path(stream.name), path))
        for temporary, path in pending:
            os.replace(temporary, path)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def sync_project_results(registry: dict, project_root: Path) -> dict:
    """Merge immutable completed local results and refresh the root index.

    Passing an empty registry re-renders saved results without dropping history.
    All validation, conflict detection and rendering precede file writes.
    """
    project_root = Path(project_root).resolve()
    archive_path = project_root / "docs/experiment_results.json"
    labels = _labels(project_root)
    if not isinstance(registry, dict) or not isinstance(registry.get("rows", []), list):
        raise ValueError("registry must contain a rows list")
    previous = _read(archive_path) if archive_path.exists() else {"schema_version": SCHEMA_VERSION, "rows": []}
    if previous.get("schema_version") != SCHEMA_VERSION or not isinstance(previous.get("rows"), list):
        raise ValueError("Unsupported project results schema")
    merged = {}
    for raw in previous["rows"]:
        row = _row(raw)
        merged[row["run_id"]] = _merge(merged.get(row["run_id"]), row, row["run_id"])
    for raw in registry.get("rows", []):
        if not isinstance(raw, dict):
            raise ValueError("registry rows must be objects")
        if raw.get("source_type") != "local_run" or raw.get("status") not in ("complete", "completed"):
            continue
        if not raw.get("metrics") or raw.get("protocol", {}).get("evaluation_status") == "not_requested":
            continue
        row = _row(raw)
        if not any(value is not None for value in row["metrics"].values()):
            continue
        merged[row["run_id"]] = _merge(merged.get(row["run_id"]), row, row["run_id"])
    rows = [_apply_annotation(merged[run_id], labels.get(run_id, {}), project_root) for run_id in sorted(merged)]
    rows = _deduplicate(rows, {row["run_id"] for row in previous["rows"]}, labels)
    result = {"schema_version": SCHEMA_VERSION, "rows": rows}
    _validate_json(result)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    markdown = _render(rows, labels, project_root)
    _write_outputs(((archive_path, serialized), (project_root / "EXPERIMENT_RESULTS.md", markdown)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="维护项目已完成实验结果与根目录中文对照表")
    parser.add_argument("--registry", type=Path, help="可选：导入评估注册表；不提供时仅重新生成已有结果")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    result = sync_project_results(_read(args.registry) if args.registry else {}, args.project_root)
    print(f"已保存 {len(result['rows'])} 条已完成实验：{args.project_root / 'EXPERIMENT_RESULTS.md'}")


if __name__ == "__main__":
    main()
