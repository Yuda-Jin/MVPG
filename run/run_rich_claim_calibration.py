"""Reuse frozen captions/graphs; rewrite rich facts, visually judge, then score DINO.

No caption generation, DiscoSG inference, training, or token alignment occurs.
Image-level atomic shards make each API stage independently resumable. All
attempts (including invalid responses) retain usage in an append-only journal.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib import error, request

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run.build_grounding_corpus import atomic_bytes, digest, sha, stage_lock, write_json
from run.run_coco_grounding_calibration import load_environment
from mvpg_run.claim_feedback.diagnostics import _endpoint, validate_cases
from mvpg_run.claim_feedback.fact_judge import FACT_PROMPT, judge_image
from mvpg_run.claim_feedback.rich_claims import REWRITE_PROMPT, rewrite_input, validate_rewrite


class PermanentAPIError(RuntimeError):
    """Stop dispatch after permanent HTTP/auth/model configuration failures."""


def now():
    return datetime.now(timezone.utc).isoformat()


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def write_rows(path, rows):
    atomic_bytes(Path(path), b"".join((json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n").encode() for x in rows))


def shard_load(path, input_hash):
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("input_sha256") != input_hash or value.get("payload_sha256") != digest(value.get("payload")):
        raise ValueError("Cached shard input/checksum changed: " + str(path))
    return value["payload"]


def shard_save(path, input_hash, payload):
    write_json(path, {"input_sha256": input_hash, "payload_sha256": digest(payload), "payload": payload})


def make_cases(record, rewritten):
    result = []
    for fact in rewritten["claims"]:
        source = fact["source_sentences"]
        result.append({"case_id": fact["case_id"], "claim_id": fact["id"],
            "record_id": record["id"], "image": record["image"],
            "image_group": record["metadata"]["image_group"], "split": record["metadata"]["split"],
            "analysis_role": "formal", "question": record.get("question", ""),
            "response": record["response"], "claim_text": fact["claim_text"],
            "query_text": fact["query_text"], "kind": fact["kind"], "source_ids": fact["source_ids"],
            "source_sentences": source, "source_spans": [[s["start"], s["end"]] for s in source],
            "source_span_scope": "whole_source_sentences_not_token_alignment",
            "context": " ".join(s["text"] for s in source), "judge_label": None, "scores": {}})
    validate_cases(result)
    return result


def dino_inputs(cases):
    """Score the recorded rich phrase, keeping the full judged fact intact."""
    return [dict(case, claim_text=case["query_text"], fact_text=case["claim_text"],
                 dino_text_form="rich_fact_query_v2") for case in cases]


def join_results(cases, judgments, scored):
    expected = [c["case_id"] for c in cases]
    if expected != [c["case_id"] for c in judgments] or expected != [c["case_id"] for c in scored]:
        raise ValueError("Joined case IDs/order differ")
    result = []
    for case, label, score in zip(cases, judgments, scored):
        expected_score = dino_inputs([case])[0]
        if any(score.get(key) != value for key, value in expected_score.items() if key != "scores"):
            raise ValueError("DINO score source differs from the frozen rich fact/query")
        if any(label.get(key) != value for key, value in case.items() if key != "judge_label"):
            raise ValueError("Judge rewrote an input fact")
        if label.get("judge_label") not in ("supported", "unsupported", "uncertain"):
            raise ValueError("Missing successful visual judgment")
        result.append(dict(label, scores=score["scores"], score_provenance=score["score_provenance"],
            detection_evidence=score["detection_evidence"], dino_query_text=score["claim_text"]))
    return result


class Experiment:
    def __init__(self, args):
        self.args, self.root = args, args.run.absolute()
        self.details = self.root / "details"
        self.details.mkdir(parents=True, exist_ok=True)
        for name in ("rewrite", "judge", "attempts"):
            (self.details / name).mkdir(exist_ok=True)
        self.records = read_rows(args.source)
        if len(self.records) != args.expected_images or len({r["id"] for r in self.records}) != len(self.records):
            raise ValueError("Frozen source must have the expected number of unique image records")
        groups = {}
        images = {}
        for record in self.records:
            meta = record["metadata"]
            if meta["split"] not in ("dev", "test") or not record["response"]:
                raise ValueError("Source lacks frozen split/caption")
            previous = groups.setdefault(meta["image_group"], meta["split"])
            if previous != meta["split"]:
                raise ValueError("An image group crosses dev/test")
            actual = sha(record["image"])
            if meta["image_group"] != "sha256:" + actual:
                raise ValueError("Image changed from original experiment")
            images[record["image"]] = actual
        self.endpoint = _endpoint(os.getenv("OPENAI_ENDPOINT") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1")
        self.model = args.model or os.getenv("GPT_MODEL") or os.getenv("JUDGE_MODEL")
        self.thinking = os.getenv("JUDGE_THINKING") or None
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not self.model or not self.api_key:
            raise ValueError("Existing model/API environment configuration is required")
        files = [Path(__file__), REPO / "mvpg_run/claim_feedback/rich_claims.py",
                 REPO / "mvpg_run/claim_feedback/fact_judge.py", REPO / "run/score_rich_grounding_dino.py",
                 REPO / "run/score_grounding_dino.py", REPO / "run/analyze_grounding_calibration.py",
                 REPO / "mvpg_run/claim_feedback/diagnostic_metrics.py"]
        self.plan = {"schema": "rich_fact_calibration_v2", "source": str(args.source.absolute()),
            "source_sha256": sha(args.source), "records_sha256": [digest(r) for r in self.records],
            "image_sha256": images, "model": self.model, "endpoint": self.endpoint,
            "rewrite_prompt": REWRITE_PROMPT, "judge_prompt": FACT_PROMPT,
            "api_settings": {"temperature": 0, "image_detail": "original", "thinking": self.thinking},
            "implementations": {str(p.relative_to(REPO)): sha(p) for p in files},
            "options": {k: getattr(args, k) for k in ("workers", "timeout", "max_retries", "max_passes",
                       "rewrite_max_tokens", "judge_max_tokens", "dino_python", "dino_model", "dino_batch_size")},
            "split_images": dict(Counter(r["metadata"]["split"] for r in self.records)),
            "scores": {"primary": "dino_max", "exploratory": ["dino_mean", "dino_min"]},
            "scope": "reuse original captions/graphs; full atomic fact silver labels; no token alignment or training"}
        path = self.details / "plan.json"
        if path.exists():
            if not args.resume or json.loads(path.read_text(encoding="utf-8")) != self.plan:
                raise ValueError("Resume requires an unchanged frozen source/protocol/options/code")
        else:
            if args.resume:
                raise ValueError("Cannot resume without a frozen plan")
            write_json(path, self.plan)
        self.plan_hash = digest(self.plan)
        atomic_bytes(self.root / "protocol.md", ("# 当前实验思路\n\n"
            "目标：检验保留属性、数量和关系的声明，能否提供更有信息量的视觉支持与负例信号。\n\n"
            "1. 复用原始 LLaVA-7B 对 1000 张 COCO 图片的已存描述与 DiscoSG 图谱，不重新生成。\n"
            "2. 以描述原文为准，图谱只作提示，转述为可独立判断的事实。保留修饰对象、数量范围和来源句，排除习语与非视觉推断。\n"
            "3. 完整声明用于看图判别；丰富短语用于 DINO 查询。属性、数量和关系不再被剥除。\n"
            "4. 同图声明合并一次看图请求，返回支持、反驳或不确定及一句简短证据。\n"
            "5. 沿用原开发/测试图片划分；阈值仅在开发集选。DINO 只是匹配证据，不能证明复合事实全部成立。\n\n"
            "本轮不做训练或 token 映射。新的模型银标独立保存，不能当作人工 GT。\n\n"
            "## 声明转述提示词\n\n```text\n" + REWRITE_PROMPT + "\n```\n\n"
            "## 完整声明判别提示词\n\n```text\n" + FACT_PROMPT + "\n```\n").encode())
        self.guard = threading.Lock()
        self.log_guard = threading.Lock()
        self.phase = "rewrite_and_judge"
        self.errors = {}
        self.status()

    def key(self, index, stage, value):
        return digest({"plan": self.plan_hash, "record": self.records[index]["id"], "stage": stage, "input": value})

    def status(self, **extra):
        with self.guard:
            rewrites = len(list((self.details / "rewrite").glob("*.json")))
            judged = len(list((self.details / "judge").glob("*.json")))
            data = {"status": "running", "phase": self.phase, "total_images": len(self.records),
                    "rewritten_images": rewrites, "judged_images": judged, "failed_images": len(self.errors),
                    "updated_utc": now(), **extra}
            write_json(self.details / "status.json", data)
            print(json.dumps(data), flush=True)

    def log_attempt(self, index, stage, value):
        path = self.details / "attempts" / f"{index:06d}-{stage}.jsonl"
        with self.log_guard, path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": now(), "record_id": self.records[index]["id"], **value},
                                    ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def rewrite(self, index):
        record = self.records[index]
        value = rewrite_input(record)
        payload = {"model": self.model, "temperature": 0, "max_tokens": self.args.rewrite_max_tokens,
            "messages": [{"role": "system", "content": REWRITE_PROMPT},
                         {"role": "user", "content": json.dumps(value, ensure_ascii=False, separators=(",", ":"))}]}
        if self.thinking:
            payload["thinking"] = {"type": self.thinking}
        for attempt in range(self.args.max_retries + 1):
            entry, raw = {"attempt": attempt + 1}, None
            try:
                req = request.Request(self.endpoint, data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
                with request.urlopen(req, timeout=self.args.timeout) as response:
                    raw = response.read().decode()
                data = json.loads(raw)
                entry.update(usage=data.get("usage"), response_model=data.get("model"), request_id=data.get("id"))
                choices = data.get("choices", [])
                if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
                    raise ValueError("Truncated rewrite")
                rewritten = validate_rewrite(json.loads(choices[0]["message"]["content"]), record)
                entry.update(error=None, raw_response=raw)
                self.log_attempt(index, "rewrite", entry)
                return rewritten
            except error.HTTPError as exc:
                entry["error"] = "HTTP " + str(exc.code)
                self.log_attempt(index, "rewrite", entry)
                if exc.code != 429 and exc.code < 500:
                    raise PermanentAPIError("Permanent rewrite API error: " + str(exc.code)) from None
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, UnicodeError) as exc:
                entry.update(error=type(exc).__name__, raw_response=raw)
                self.log_attempt(index, "rewrite", entry)
            if attempt < self.args.max_retries:
                time.sleep(min(8, 2 ** attempt))
        raise RuntimeError("Rewrite attempts exhausted")

    def process(self, index):
        record = self.records[index]
        path = self.details / "rewrite" / f"{index:06d}.json"
        key = self.key(index, "rewrite", record)
        rewritten = shard_load(path, key)
        if rewritten is None:
            rewritten = self.rewrite(index)
            shard_save(path, key, rewritten)
            self.status()
        cases = make_cases(record, rewritten)
        path = self.details / "judge" / f"{index:06d}.json"
        key = self.key(index, "judge", cases)
        judged = shard_load(path, key)
        if judged is None:
            if not cases:
                judged = {"records": [], "empty_claim_image": True}
            else:
                inputs = [{"claim_id": c["claim_id"], "claim_text": c["claim_text"],
                           "image": c["image"], "context": c["context"], "type": c["kind"]} for c in cases]
                answer = judge_image(inputs, model=self.model, endpoint=self.endpoint, api_key=self.api_key,
                    max_output_tokens=self.args.judge_max_tokens, timeout=self.args.timeout,
                    max_retries=self.args.max_retries, thinking=self.thinking, image_detail="original")
                self.log_attempt(index, "judge", answer)
                if answer.get("judge_fatal_error"):
                    raise PermanentAPIError("Permanent visual judge error: " + answer["judge_error"])
                if answer.get("judge_error"):
                    raise RuntimeError("Visual judge failed: " + answer["judge_error"])
                judgments = {x["claim_id"]: x for x in answer["judgments"]}
                judged = {"records": [dict(c, judge_label=judgments[c["claim_id"]]["label"],
                    judge_evidence=judgments[c["claim_id"]]["evidence"], judge_error=None,
                    judge_protocol=answer["judge_protocol"], judge_id_encoding="request_alias") for c in cases]}
            shard_save(path, key, judged)
        return cases, judged["records"]

    def api_stages(self):
        indices = list(range(len(self.records)))
        if self.args.max_images:
            indices = [i for i in indices if self.records[i]["metadata"]["split"] == "dev"][:self.args.max_images]
        for pass_number in range(self.args.max_passes):
            pending = iter(indices)
            failures = []
            fatal = None
            with ThreadPoolExecutor(max_workers=self.args.workers) as pool:
                jobs = {}
                def submit():
                    if fatal is not None:
                        return
                    index = next(pending, None)
                    if index is not None:
                        jobs[pool.submit(self.process, index)] = index
                for _ in range(self.args.workers):
                    submit()
                while jobs:
                    done, _ = wait(jobs, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = jobs.pop(future)
                        try:
                            future.result()
                            self.errors.pop(index, None)
                        except PermanentAPIError as exc:
                            fatal = exc
                            self.errors[index] = str(exc)
                        except Exception as exc:
                            failures.append(index)
                            self.errors[index] = str(exc)[:180]
                        self.status(pass_number=pass_number + 1)
                        submit()
            if fatal is not None:
                raise fatal
            indices = failures
            if not failures:
                break
        if self.errors:
            self.status(status="failed", errors=self.errors)
            raise RuntimeError("Some images failed; valid image shards are retained for resume")
        chosen = ([i for i, r in enumerate(self.records) if r["metadata"]["split"] == "dev"][:self.args.max_images]
                  if self.args.max_images else list(range(len(self.records))))
        cases, labels = [], []
        for index in chosen:
            c, j = self.process(index)
            cases.extend(c); labels.extend(j)
        write_rows(self.details / "cases.jsonl", cases)
        write_rows(self.details / "judged.jsonl", labels)
        write_rows(self.details / "dino_inputs.jsonl", dino_inputs(cases))
        self.make_summary(labels)
        return cases, labels

    def make_summary(self, labels):
        by_type = {}
        for kind in ("existence", "attribute", "count", "relation"):
            rows = [r for r in labels if r["kind"] == kind]
            by_type[kind] = {"claims": len(rows), **dict(Counter(r["judge_label"] for r in rows))}
        usage = {"rewrite": Counter(), "judge": Counter()}
        calls = Counter()
        for path in (self.details / "attempts").glob("*.jsonl"):
            stage = path.stem.split("-", 1)[1]
            for entry in read_rows(path):
                attempts = entry.get("judge_attempt_log", []) if stage == "judge" else [entry]
                for attempt in attempts:
                    calls[stage] += 1
                    for key, value in (attempt.get("judge_usage" if stage == "judge" else "usage") or {}).items():
                        if type(value) is int:
                            usage[stage][key] += value
        negative_images = {r["record_id"] for r in labels if r["judge_label"] == "unsupported"}
        summary = {"schema": "rich_fact_summary_v2", "source_images": len(self.records),
            "processed_images": len(list((self.details / "judge").glob("*.json"))), "claims": len(labels),
            "labels": dict(Counter(r["judge_label"] for r in labels)), "by_type": by_type,
            "images_with_confirmed_negative": len(negative_images),
            "api_attempts": dict(calls), "api_usage_all_attempts": {k: dict(v) for k, v in usage.items()},
            "prompt_words": {"rewrite": len(REWRITE_PROMPT.split()), "judge": len(FACT_PROMPT.split())},
            "reference": "model silver labels, not human GT", "updated_utc": now()}
        write_json(self.root / "summary.json", summary)
        lines = ["# COCO 丰富声明实验 v2", "", "复用原有图片、描述和图谱；原文为声明转述依据，图谱仅作提示。",
            "判别完整事实，包括属性、数量和关系；不处理 token 映射。裁判为模型银标。", "",
            f"完成 {summary['processed_images']}/{len(self.records)} 图，共 {len(labels)} 条声明。", "",
            "| 声明类型 | 数量 | 支持 | 反驳 | 不确定 |", "|---|---:|---:|---:|---:|"]
        for kind, values in by_type.items():
            lines.append(f"| {kind} | {values['claims']} | {values.get('supported',0)} | {values.get('unsupported',0)} | {values.get('uncertain',0)} |")
        lines += ["", f"存在明确反驳声明的图片：{len(negative_images)}。", "",
            f"判别系统提示词：{len(FACT_PROMPT.split())} 个空格分隔单词；实际 token 用量见 summary.json。", "",
            "DINO 使用另存的完整信息短语查询，分数仅代表检测匹配，不能证明属性、数量或关系整体正确。",
            "新旧声明的覆盖范围不同，标签比例变化不能解释为生成模型幻觉率的变化。", ""]
        atomic_bytes(self.root / "results.md", "\n".join(lines).encode())

    def score_and_analyze(self, cases, labels):
        self.phase = "dino_scoring"; self.status()
        output = self.details / "scored.jsonl"
        command = [self.args.dino_python, str(REPO / "run/score_rich_grounding_dino.py"),
            "--input", str(self.details / "dino_inputs.jsonl"), "--output", str(output),
            "--model-root", self.args.dino_model, "--batch-size", str(self.args.dino_batch_size)]
        if Path(str(output) + ".journal/manifest.json").exists():
            command.append("--resume")
        environment = os.environ.copy()
        environment.pop("PYTHONHOME", None)
        environment["PYTHONPATH"] = str(REPO)
        environment["PATH"] = str(Path(self.args.dino_python).parent) + os.pathsep + environment.get("PATH", "")
        with (self.details / "dino.log").open("a", encoding="utf-8") as stream:
            subprocess.run(command, cwd=REPO, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
        joined = join_results(cases, labels, read_rows(output))
        write_rows(self.details / "joined.jsonl", joined)
        self.phase = "analysis"; self.status()
        for score_key in ("dino_max", "dino_mean", "dino_min"):
            target = self.details / "analysis" / score_key
            subprocess.run([sys.executable, str(REPO / "run/analyze_grounding_calibration.py"),
                "--input", str(self.details / "joined.jsonl"), "--output-dir", str(target),
                "--score-key", score_key, "--bootstrap-samples", "500"], cwd=REPO, check=True)
        from run.analyze_grounding_calibration import build_report
        per_type = {}
        for kind in ("existence", "attribute", "count", "relation"):
            subset = [row for row in joined if row["kind"] == kind]
            if {row["split"] for row in subset} == {"dev", "test"}:
                per_type[kind] = build_report(subset, score_key="dino_max", bootstrap_samples=500)
        write_json(self.details / "analysis" / "by_type.json", per_type)
        with (self.root / "results.md").open("a", encoding="utf-8") as stream:
            stream.write("\nDINO 评分和阈值分析均已完成。主分数 dino_max，mean/min 为预先登记的探索性分数；"
                         "详细结果在 details/analysis 中，按类型的结果见 by_type.json。\n")
        self.phase = "complete"
        self.status(status="complete", claims=len(joined))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--env-file", type=Path, default=REPO / ".env")
    p.add_argument("--model")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--expected-images", type=int, default=1000)
    p.add_argument("--max-images", type=int, help="Smoke only: first N development images; omitted on full resume")
    p.add_argument("--skip-score", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--max-passes", type=int, default=3)
    p.add_argument("--rewrite-max-tokens", type=int, default=8192)
    p.add_argument("--judge-max-tokens", type=int, default=4096)
    p.add_argument("--dino-python", default="/root/autodl-tmp/envs/grounding-dino/bin/python")
    p.add_argument("--dino-model", default="/root/autodl-tmp/cache/grounding-dino-tiny")
    p.add_argument("--dino-batch-size", type=int, default=4)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    for key in ("workers", "max_passes", "rewrite_max_tokens", "judge_max_tokens", "expected_images", "dino_batch_size"):
        if getattr(args, key) < 1:
            raise ValueError(key + " must be positive")
    if args.timeout <= 0 or args.max_retries < 0 or args.max_images is not None and args.max_images < 1:
        raise ValueError("Invalid timeout/retry/smoke limit")
    # A venv Python must remain a lexical absolute path; resolving its symlink loses the venv.
    args.dino_python = os.path.abspath(os.path.expanduser(args.dino_python))
    load_environment(args.env_file)
    args.run.mkdir(parents=True, exist_ok=True)
    with stage_lock(args.run):
        experiment = Experiment(args)
        try:
            cases, labels = experiment.api_stages()
            if args.max_images or args.skip_score:
                experiment.status(status="smoke_complete" if args.max_images else "labels_complete", claims=len(cases))
            else:
                experiment.score_and_analyze(cases, labels)
        except BaseException as exc:
            experiment.status(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                              error_type=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
