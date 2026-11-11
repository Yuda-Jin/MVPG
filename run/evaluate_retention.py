"""Compare sealed online checkpoints on capability and hallucination benchmarks.

GPU generation is serial. Each benchmark generates every checkpoint before
scoring them, keeping the small general-capability comparison first. All raw
answers, reviews, hashes, commands and failed attempts remain under details/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run.evaluate_checkpoint import checkpoint_info, read, require, run_lock, sha, write
from run.register_retention_results import register_retention_results
from run.summarize_eval_results import parse_log, validate_artifact

BENCHMARKS = ("qa", "mmhal", "pope", "amber", "object")
METRICS = (
    ("llava_bench_gpt_score", "LLaVA-Bench relative score ↑", 1),
    ("mmhal_avg_score", "MMHal score ↑", 1),
    ("mmhal_hallucination_rate", "MMHal hallucination (%) ↓", 100),
    ("pope_adv_accuracy", "POPE adversarial accuracy (%) ↑", 100),
    ("pope_adv_precision", "POPE adversarial precision (%) ↑", 100),
    ("pope_adv_recall", "POPE adversarial recall (%) ↑", 100),
    ("pope_adv_f1", "POPE adversarial F1 (%) ↑", 100),
    ("pope_adv_yes_ratio", "POPE adversarial Yes (%)", 100),
    ("amber_chair", "AMBER CHAIR (%) ↓", 1),
    ("amber_cover", "AMBER Cover (%) ↑", 1),
    ("amber_hal", "AMBER Hal (%) ↓", 1),
    ("amber_cog", "AMBER Cog (%) ↓", 1),
    ("object_hal_local_chairs", "ObjectHal local CHAIRs (%) ↓", 1),
    ("object_hal_local_chairi", "ObjectHal local CHAIRi (%) ↓", 1),
    ("object_hal_gpt_chairs", "ObjectHal judge CHAIRs (%) ↓", 1),
    ("object_hal_gpt_chairi", "ObjectHal judge CHAIRi (%) ↓", 1),
)
LOCAL_METRICS = tuple(metric for metric in METRICS if metric[0] not in {
    "pope_adv_recall", "pope_adv_f1", "pope_adv_yes_ratio",
    "object_hal_gpt_chairs", "object_hal_gpt_chairi",
})


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_environment(env_file):
    # Source the existing local configuration without exposing credentials to logs.
    command = 'set -a; if [[ -f "$1" ]]; then source "$1"; fi; "$2" -c "$3"'
    result = subprocess.run(["bash", "-c", command, "retention-environment", str(env_file),
                             sys.executable, "import os,json;print(json.dumps(dict(os.environ)))"],
                            cwd=REPO, text=True, capture_output=True)
    require(result.returncode == 0, "Could not load the local evaluation environment")
    try:
        env = json.loads(result.stdout)
    except ValueError as exc:
        raise ValueError("The local .env must contain assignments without console output") from exc
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false")
    return env


def sources(data_root):
    base = REPO / "eval_llava_rlhf_coco"
    return {"qa": base / "llava/qa90_questions.jsonl",
            "mmhal": data_root / "mmhal/response_template.json",
            "pope": base / "pope/coco_pope_adversarial.jsonl",
            "amber": base / "AMBER_data/query/query_generative.json",
            "object": base / "object_hal/obj_halbench_300_with_image.jsonl"}


def make_protocol(args, env):
    paths = sources(args.data_root)
    if getattr(args, "checkpoint", None) is not None:
        info = checkpoint_info(args.checkpoint, args.model_base)
        require(type(info["step"]) is int and info["step"] >= 0,
                "Explicit checkpoint needs a verified successful-update count")
        infos = [info]
    else:
        infos = [checkpoint_info(args.training_dir / f"checkpoint-{step:06d}", args.model_base)
                 for step in args.steps]
        require([info["step"] for info in infos] == args.steps, "Checkpoint names and sealed update counts differ")
    require(len({info["model_base"] for info in infos}) == 1, "Checkpoints use different base models")
    families = {info.get("student_family", "llava15") for info in infos}
    require(len(families) == 1, "Checkpoints use different model families")
    qwen = families == {"qwen25_vl"}
    if qwen:
        require(all(info["qwen_processor"] == infos[0]["qwen_processor"] for info in infos),
                "Qwen checkpoints use different native processor settings")
    endpoint = env.get("OPENAI_ENDPOINT") or env.get("OPENAI_BASE_URL") or None
    if endpoint:
        uri = urlsplit(endpoint)
        require(not (uri.username or uri.password or uri.query or uri.fragment),
                "Judge endpoint must not contain credentials or query parameters")
    base = REPO / "eval_llava_rlhf_coco"
    data_files = list(paths.values()) + [base / name for name in (
        "llava/qa90_gpt4_answer.jsonl", "table/caps_boxes_coco2014_val_80.jsonl", "table/rule.json",
        "AMBER_data/annotations.json", "AMBER_data/relation.json", "AMBER_data/safe_words.txt",
        "AMBER_data/metrics.txt")]
    local_objects = getattr(args, "object_mode", "both") == "local"
    if local_objects:
        data_files += [base / "object_hal/synonyms_refine.txt"]
        data_files += [args.data_root / "coco/annotations" / name for name in (
            "captions_train2014.json", "captions_val2014.json", "instances_train2014.json", "instances_val2014.json")]
    code = list(base.glob("*.py")) + [Path(__file__), REPO / "run/evaluate_checkpoint.py",
        REPO / "run/summarize_eval_results.py", REPO / "mvpg_run/eval_batch.py",
        REPO / "mvpg_run/llava_inference.py"]
    if qwen:
        code += [REPO / name for name in ("run/generate_qwen_benchmarks.py",
            "mvpg_run/released_generation.py", "mvpg_run/released_models.py",
            "mvpg_run/claim_feedback/qwen_backend.py", "mvpg_run/claim_feedback/backends.py")]
    require(all(path.is_file() for path in data_files + code), "Required benchmark data or implementation is missing")
    protocol = {"schema": "faithscore_retention_evaluation_v1", "checkpoints": infos,
            "data_root": str(args.data_root), "batch_size": args.batch_size,
            "generation": {"temperature": 0.0, "image_aspect_ratio": "pad", "conv_mode": "llava_v1",
                           "precision": "bf16", "caption_max_new_tokens": 1024, "pope_max_new_tokens": 64},
            "scope": {"qa": 90, "mmhal": 96, "pope_adversarial": 3000,
                      "amber_generative": 1004, "object": 300},
            "judge": {"model": env.get("GPT_MODEL") or "gpt-4", "endpoint": endpoint,
                      "thinking": env.get("JUDGE_THINKING") or None},
            "sources_sha256": {str(path.resolve()): sha(path) for path in data_files},
            "implementation_sha256": {str(path.resolve()): sha(path) for path in code}}
    if getattr(args, "single_checkpoint", False):
        protocol["evaluation_mode"] = "single_checkpoint_without_fresh_baseline"
    if local_objects:
        protocol["object_mode"] = "local"
    if qwen:
        from run.generate_qwen_benchmarks import native_generation_settings
        protocol["generation"].update(image_aspect_ratio="native_processor", conv_mode="native_qwen25vl",
            num_beams=1, qwen_processor=infos[0]["qwen_processor"],
            **native_generation_settings(infos[0]["model_base"]),
            effective_batch_sizes={bench: 1 if bench in {"mmhal", "object"} else args.batch_size
                                   for bench in BENCHMARKS})
    if getattr(args, "scorer_python", None):
        executable = Path(args.scorer_python).expanduser().resolve()
        require(executable.is_file(), "Scorer Python executable is missing")
        protocol["scorer_python"] = str(executable)
    return protocol


def validate_answers(bench, answer, source):
    if bench != "amber":
        return validate_artifact(bench, str(answer), str(source))
    questions = read(source)
    rows = [json.loads(line) for line in Path(answer).read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(questions) == len(rows) == 1004, "AMBER generative requires exactly 1004 answers")
    expected = [row["id"] for row in questions]
    actual = [row["id"] for row in rows]
    require(len(set(actual)) == len(actual) and actual == expected,
            "AMBER generative answer IDs are duplicate, missing or out of order")
    require(all(isinstance(row.get("response"), str) for row in rows), "AMBER answer lacks response text")
    return len(rows)


def valid_metrics(path, keys):
    metrics = parse_log(path)
    require(all(key in metrics and math.isfinite(metrics[key]) for key in keys), "Incomplete scoring output")
    return metrics


def exact_mmhal_metrics(review):
    # The retained scorer prints only two decimals, hiding changes of 1/96.
    from eval_llava_rlhf_coco.eval_gpt_mmhal import parse_rating
    ratings = [parse_rating(text) for text in read(review)]
    require(len(ratings) == 96, "MMHal requires all 96 valid judge ratings")
    return {"mmhal_avg_score": sum(ratings) / 96,
            "mmhal_hallucination_rate": sum(rating < 3 for rating in ratings) / 96}


def answer_lengths(bench, answer):
    rows = read(answer) if bench == "mmhal" else [json.loads(line) for line in Path(answer).read_text(encoding="utf-8").splitlines() if line.strip()]
    field = {"mmhal": "model_answer", "amber": "response"}.get(bench, "text")
    texts = [row[field] for row in rows]
    return {"count": len(texts), "mean_words": sum(len(text.split()) for text in texts) / len(texts),
            "mean_characters": sum(map(len, texts)) / len(texts), "empty_answers": sum(not text.strip() for text in texts)}


def preserve(path):
    path = Path(path)
    if path.exists():
        destination = path.with_name(path.name + f".incomplete.{time.time_ns()}")
        path.rename(destination)


def generation_command(bench, info, answer, source, data, batch_size):
    if info.get("student_family") == "qwen25_vl":
        return [sys.executable, "-u", "run/generate_qwen_benchmarks.py", "--checkpoint", info["checkpoint"],
                "--benchmark", bench, "--question-file", str(source), "--data-root", str(data),
                "--output", str(answer), "--batch-size", str(batch_size)]
    base = "eval_llava_rlhf_coco/"
    common = ["--model-path", info["model_base"], "--use-qlora", "True", "--qlora-path", info["checkpoint"],
              "--temperature", "0.0", "--image_aspect_ratio", "pad"]
    scripts = {"qa": "model_vqa.py", "mmhal": "model_vqa_mmhal.py", "pope": "model_vqa.py",
               "amber": "AMBER_generate.py", "object": "model_vqa_objectHal.py"}
    args = [sys.executable, "-u", base + scripts[bench], *common]
    if bench == "mmhal":
        return args + ["--answers-file", str(answer), "--test-prompt", ""]
    args += ["--question-file", str(source)]
    if bench in ("qa", "pope"):
        args += ["--image-folder", str(data / ("coco/train2017" if bench == "qa" else "coco/val2014"))]
    if bench == "amber":
        args += ["--image-file", str(data / "AMBER/image")]
    args += ["--answers-file", str(answer), "--test-prompt",
             "\nAnswer the question using a single word or phrase." if bench == "pope" else ""]
    if bench == "pope":
        args += ["--short_eval", "True"]
    if bench in ("qa", "pope", "amber"):
        args += ["--batch-size", str(batch_size)]
    return args


def external_generation_valid(receipt, info, source, batch_size):
    record = read(receipt)
    require(record.get("adapter_sha256") == info["adapter_sha256"], "External generation used another adapter")
    require(record.get("source_sha256") == sha(source), "External generation used another question file")
    require(record.get("batch_size") == batch_size and record.get("temperature") == 0.0
            and record.get("image_aspect_ratio") == "pad" and record.get("test_prompt") == "",
            "External generation used another decoding protocol")
    require(record.get("checkpoint") == info["checkpoint"] and record.get("step") == info["step"],
            "External generation checkpoint identity differs")
    expected_implementation = sha(REPO / "eval_llava_rlhf_coco/model_vqa.py")
    require(record.get("implementation_sha256") == expected_implementation,
            "External generation implementation differs")
    # Root's initial generation used repository-relative questions; paths may
    # differ lexically but the question and implementation bytes above must match.
    command = record.get("command")
    require(isinstance(command, list) and "--qlora-path" in command
            and command[command.index("--qlora-path") + 1] == info["checkpoint"],
            "External generation lacks its command provenance")
    for option, expected in (("--model-path", info["model_base"]), ("--temperature", "0.0"),
                             ("--image_aspect_ratio", "pad"), ("--test-prompt", ""),
                             ("--batch-size", str(batch_size))):
        require(option in command and command[command.index(option) + 1] == expected,
                "External generation command differs from its decoding receipt")
    require("--question-file" in command, "External generation lacks its question path")
    question = Path(command[command.index("--question-file") + 1])
    require((REPO / question).resolve() == Path(source).resolve(), "External generation question path differs")


class Evaluation:
    def __init__(self, args, protocol, env):
        self.args, self.protocol, self.env = args, protocol, env
        self.local_objects = protocol.get("object_mode") == "local"
        self.object_modes = ("local",) if self.local_objects else ("local", "gpt")
        self.score_names = ("qa_score", "mmhal_score", "pope_score", "amber_score",
                            *("object_score_" + mode for mode in self.object_modes))
        self.report_metrics = LOCAL_METRICS if self.local_objects else METRICS
        self.root = args.output_dir
        self.details = self.root / "details"
        self.paths = sources(args.data_root)
        self.state_path = self.details / "status.json"
        self.state = read(self.state_path) if self.state_path.exists() else {"stages": {}, "status": "running"}

    def paths_for(self, step, bench):
        root = self.details / f"step-{step:06d}"
        for name in ("answers", "reviews", "logs"):
            (root / name).mkdir(parents=True, exist_ok=True)
        return root, root / f"answers/{bench}.jsonl"

    def save(self):
        self.state["updated_at_unix"] = time.time()
        dump(self.state_path, self.state)
        self.publish()

    def stage(self, step, name, command, inputs, outputs, validate, env=None, external=None):
        key = f"{step:06d}/{name}"
        root, _ = self.paths_for(step, name.split("_")[0])
        log = root / f"logs/{name}.log"
        fingerprint = {"command": command, "inputs_sha256": {str(path): sha(path) for path in inputs}}
        prior = self.state["stages"].get(key, {})
        try:
            if prior.get("status") == "completed" and prior.get("fingerprint") == fingerprint:
                validate()
                require(prior.get("outputs_sha256") == {str(path): sha(path) for path in outputs},
                        "Completed stage artifact hash changed")
                print(f"Reused {key}", flush=True)
                return True
            if external and external.exists() and not prior:
                external_generation_valid(external, *self.external_args)
                validate()
                self.state["stages"][key] = {"status": "completed", "fingerprint": fingerprint,
                    "outputs_sha256": {str(path): sha(path) for path in outputs}, "adopted_from": str(external)}
                self.save()
                print(f"Adopted verified external artifact {key}", flush=True)
                return True
        except (ValueError, KeyError, OSError, TypeError):
            # Never silently bless edited outputs. Preserve generation below;
            # scorer provenance checks decide whether partial reviews can resume.
            pass
        if name.endswith("generate"):
            bench = name.removesuffix("_generate")
            for other_name, other in self.state["stages"].items():
                if other_name.startswith(f"{step:06d}/{bench}_") and not other_name.endswith("_generate"):
                    other["status"] = "blocked"
            for review in (root / "reviews").glob(bench + "*"):
                if ".incomplete." not in review.name:
                    preserve(review)
            for output in outputs:
                preserve(output)
        elif prior.get("status") == "completed":
            for output in outputs:
                if output != log:
                    preserve(output)
                    preserve(Path(str(output) + ".meta.json"))
                    preserve(Path(str(output) + ".gpt_objects.jsonl"))
        preserve(log)
        record = {"status": "running", "fingerprint": fingerprint, "log": str(log), "started_at_unix": time.time()}
        self.state["stages"][key] = record
        self.save()
        print(f"Starting {key}", flush=True)
        try:
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command, cwd=REPO, env=env or self.env, stdout=stream, stderr=subprocess.STDOUT)
            require(result.returncode == 0, f"Command exited with {result.returncode}; see {log}")
            validate()
            record.update(status="completed", exit_code=0,
                          outputs_sha256={str(path): sha(path) for path in outputs})
        except (ValueError, OSError, KeyError, TypeError) as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record["finished_at_unix"] = time.time()
        self.save()
        print(f"{key}: {record['status']}", flush=True)
        return record["status"] == "completed"

    def generate(self, bench, info):
        step = info["step"]
        root, answer = self.paths_for(step, bench)
        command = generation_command(bench, info, answer, self.paths[bench], self.args.data_root, self.args.batch_size)
        env = dict(self.env, MMHAL_DATA_ROOT=str(self.args.data_root / "mmhal"))
        self.external_args = (info, self.paths[bench], self.args.batch_size)
        qwen = info.get("student_family") == "qwen25_vl"
        outputs = [answer, Path(str(answer) + ".generation.json")] if qwen else [answer]
        def validate():
            validate_answers(bench, answer, self.paths[bench])
            if qwen:
                from run.generate_qwen_benchmarks import validate_receipt
                validate_receipt(answer, info, self.paths[bench], bench, self.args.batch_size)
        return self.stage(step, bench + "_generate", command,
            [self.paths[bench], Path(info["checkpoint"]) / "adapter_config.json",
             *[Path(info["checkpoint"]) / name for name in info["adapter_sha256"] if name != "adapter_config.json"]],
            outputs, validate, env=env,
            external=root / f"{bench}_generate.external.json" if bench == "qa" and not qwen else None)

    def score(self, bench, info):
        step = info["step"]
        root, answer = self.paths_for(step, bench)
        prefix = [self.protocol.get("scorer_python", sys.executable), "-u"]
        base = REPO / "eval_llava_rlhf_coco"
        judge = self.protocol["judge"]["model"]
        review = root / f"reviews/{bench}.jsonl"
        if bench == "qa":
            inputs = [self.paths[bench], base / "table/caps_boxes_coco2014_val_80.jsonl",
                      base / "llava/qa90_gpt4_answer.jsonl", answer, base / "table/rule.json"]
            command = prefix + [str(base / "eval_gpt_review_visual.py"), "--question", str(inputs[0]),
                "--context", str(inputs[1]), "--answer-list", str(inputs[2]), str(answer),
                "--rule", str(inputs[4]), "--output", str(review), "--gpt-model", judge]
            if not self.stage(step, "qa_review", command, inputs, [review, Path(str(review) + ".meta.json")],
                              lambda: validate_artifact("qa_review", str(review), str(self.paths[bench]))):
                return
            command = prefix + [str(base / "summarize_gpt_review.py"), "-d", str(review.parent), "-f", review.name]
            keys = ["llava_bench_gpt_score"]
            name, inputs, outputs = "qa_score", [review], []
        elif bench == "mmhal":
            command = prefix + [str(base / "eval_gpt_mmhal.py"), "--response", str(answer),
                                "--evaluation", str(review), "--gpt-model", judge]
            keys = ["mmhal_avg_score", "mmhal_hallucination_rate"]
            name, inputs, outputs = "mmhal_score", [answer], [review, Path(str(review) + ".meta.json")]
        elif bench == "pope":
            command = prefix + [str(base / "summarize_eval_pope.py"), "--answers-file", str(answer),
                                "--label-file", str(self.paths[bench])]
            keys = [f"pope_adv_{key}" for key in ("accuracy", "precision", "recall", "f1", "yes_ratio")]
            name, inputs, outputs = "pope_score", [answer, self.paths[bench]], []
        elif bench == "amber":
            command = prefix + [str(base / "AMBER_eval.py"), "--inference_data", str(answer), "--evaluation_type", "g"]
            keys = ["amber_" + key for key in ("chair", "cover", "hal", "cog")]
            name, inputs, outputs = "amber_score", [answer], []
        else:
            for mode in self.object_modes:
                object_review = root / f"reviews/object_{mode}.json"
                name = "object_score_" + mode
                log = root / f"logs/{name}.log"
                command = prefix + [str(base / "eval_gpt_obj_halbench.py"), "--answers_file", str(answer),
                    "--evaluation_file", str(object_review), "--coco_path", str(self.args.data_root / "coco/annotations")]
                if mode == "gpt":
                    command += ["--gpt-model", judge, "--use_gpt"]
                self.stage(step, name, command, [answer], [object_review, log],
                    lambda log=log: valid_metrics(log, ["object_hal_" + key for key in ("chairs", "chairi", "chairs_refine")]))
            return
        log = root / f"logs/{name}.log"
        def validate():
            valid_metrics(log, keys)
            if bench == "mmhal":
                exact_mmhal_metrics(review)
        self.stage(step, name, command, inputs, [*outputs, log], validate)

    def publish(self):
        rows = []
        for info in self.protocol["checkpoints"]:
            step = info["step"]
            metrics, lengths = {}, {}
            for name in self.score_names:
                record = self.state["stages"].get(f"{step:06d}/{name}", {})
                if record.get("status") == "completed":
                    parsed = parse_log(self.details / f"step-{step:06d}/logs/{name}.log")
                    if name == "mmhal_score":
                        parsed.update(exact_mmhal_metrics(self.details / f"step-{step:06d}/reviews/mmhal.jsonl"))
                    if name.startswith("object_score_"):
                        mode = name.removeprefix("object_score_")
                        parsed = {key.replace("object_hal_", f"object_hal_{mode}_"): value for key, value in parsed.items()}
                    metrics.update(parsed)
            for bench in BENCHMARKS:
                if self.state["stages"].get(f"{step:06d}/{bench}_generate", {}).get("status") == "completed":
                    lengths[bench] = answer_lengths(bench, self.details / f"step-{step:06d}/answers/{bench}.jsonl")
            if self.local_objects:
                metrics = {key: metrics[key] for key, _, _ in self.report_metrics if key in metrics}
            row = {"step": step, "checkpoint": info["checkpoint"], "metrics": metrics, "response_lengths": lengths}
            row.update({key: info[key] for key in ("attempted", "optimizer_steps") if key in info})
            rows.append(row)
        has_baseline = any(row["step"] == 0 for row in rows)
        baseline = next((row["metrics"] for row in rows if row["step"] == 0), {})
        for row in rows:
            row["deltas_from_step0"] = {key: value - baseline[key] for key, value in row["metrics"].items() if key in baseline}
        report = {"schema": self.protocol["schema"], "status": self.state["status"], "judge": self.protocol["judge"],
                  "scope": self.protocol["scope"], "checkpoints": rows,
                  "limitations": ["QA90 is a small general visual question-answering check, not a comprehensive capability suite.",
                      "DeepSeek judge scores are diagnostic and are not directly comparable to paper GPT judge scores.",
                      "Training pseudo-label rates are not benchmark hallucination rates.",
                      "A monotonic increase requires the same metric to worsen across the checkpoint sequence."]}
        if self.local_objects:
            report["object_mode"] = "local"
        if not has_baseline:
            report["baseline_comparison"] = "unavailable_without_fresh_step0_evaluation"
            report["limitations"].append("Only the selected checkpoint is evaluated; no fresh step 0 baseline or baseline deltas are reported.")
        dump(self.root / "results.json", report)
        steps = [row["step"] for row in rows]
        text = ["# Capability and hallucination checkpoint comparison", "", f"Status: **{self.state['status']}**. Judge: `{self.protocol['judge']['model']}`.", "",
                "QA90 (90), MMHal (96), POPE adversarial (3000), AMBER generative (1004), ObjectHal (300).",
                "", "| Metric | " + " | ".join(f"Step {step}" for step in steps) + " |",
                "| --- | " + " | ".join("---:" for _ in steps) + " |"]
        for key, title, scale in self.report_metrics:
            cells = []
            for row in rows:
                value = row["metrics"].get(key)
                delta = row["deltas_from_step0"].get(key)
                cell = "—" if value is None else f"{value * scale:.2f}"
                if delta is not None and row["step"] != 0:
                    cell += f" ({delta * scale:+.2f})"
                cells.append(cell)
            text.append("| " + title + " | " + " | ".join(cells) + " |")
        baseline_note = ("Parentheses show change from step 0, in the displayed units." if has_baseline else
                         "No fresh step 0 baseline was evaluated. Baseline deltas are unavailable.")
        text += ["", baseline_note, "",
                 "## Response length", "", "| Benchmark / mean words | " + " | ".join(f"Step {step}" for step in steps) + " |",
                 "| --- | " + " | ".join("---:" for _ in steps) + " |"]
        for bench in BENCHMARKS:
            text.append("| " + bench + " | " + " | ".join(
                f"{row['response_lengths'][bench]['mean_words']:.1f}" if bench in row["response_lengths"] else "—" for row in rows) + " |")
        failed = [key for key, value in self.state["stages"].items() if value["status"] == "failed"]
        if failed:
            text += ["", "Failed stages: " + ", ".join(f"`{key}`" for key in failed) + ". See `details/status.json` and stage logs."]
        text += ["", *["- " + line for line in report["limitations"]], ""]
        write(self.root / "results.md", "\n".join(text))

    def run(self):
        self.state["status"] = "running"
        self.save()
        for bench in BENCHMARKS:
            ready = []
            for info in self.protocol["checkpoints"]:
                if self.generate(bench, info):
                    ready.append(info)
            for info in ready:
                self.score(bench, info)
        completed = {name for name, record in self.state["stages"].items() if record["status"] == "completed"}
        if self.local_objects:
            names = (*[bench + "_generate" for bench in BENCHMARKS], "qa_review", *self.score_names)
            expected = {f"{info['step']:06d}/{name}" for info in self.protocol["checkpoints"] for name in names}
            finished = completed == expected == self.state["stages"].keys()
        else:
            finished = len(completed) == len(self.protocol["checkpoints"]) * 12
        self.state["status"] = "completed" if finished else "incomplete"
        self.save()
        if self.state["status"] == "completed" and not self.local_objects and not getattr(self.args, "no_register", False):
            registered = register_retention_results(self.root / "results.json",
                output_dir=REPO / "output/evaluations/comparison")
            print(f"Registered {len(registered)} complete checkpoint results", flush=True)
        return 0 if self.state["status"] == "completed" else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--training-dir", type=Path)
    selected.add_argument("--checkpoint", type=Path,
                          help="Exact sealed snapshot path, including attempt-suffixed final checkpoints")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--model-base")
    parser.add_argument("--scorer-python", type=Path,
                        help="Optional existing Python environment for unchanged benchmark scoring scripts")
    parser.add_argument("--env-file", type=Path, default=REPO / ".env")
    parser.add_argument("--steps", default=None)
    parser.add_argument("--single-checkpoint", action="store_true",
                        help="Evaluate exactly one selected checkpoint without a fresh step 0 baseline")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--object-mode", choices=("both", "local"), default="both",
                        help="Use only lexical ObjectHal scoring and publish the 11 primary metrics")
    parser.add_argument("--no-register", action="store_true",
                        help="Write the evaluation results without updating the legacy comparison registry")
    args = parser.parse_args(argv)
    if args.checkpoint is not None:
        if not args.single_checkpoint or args.steps is not None or args.batch_size < 1:
            parser.error("--checkpoint requires --single-checkpoint, no --steps, and a positive batch-size")
        args.steps = None
        for name in ("checkpoint", "output_dir", "data_root", "env_file"):
            setattr(args, name, getattr(args, name).expanduser().resolve())
        return args
    try:
        args.steps = [int(item) for item in (args.steps or "0,500,1000").split(",")]
    except ValueError:
        parser.error("--steps must be comma-separated integer update counts")
    if args.single_checkpoint:
        if len(args.steps) != 1 or args.steps[0] < 0 or args.batch_size < 1:
            parser.error("--single-checkpoint requires exactly one nonnegative --steps value and a positive batch-size")
    elif not args.steps or args.steps[0] != 0 or args.steps != sorted(set(args.steps)) or args.batch_size < 1:
        parser.error("--steps must start with 0, be unique and increasing; batch-size must be positive")
    for name in ("training_dir", "output_dir", "data_root", "env_file"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    env = load_environment(args.env_file)
    protocol = make_protocol(args, env)
    details = args.output_dir / "details"
    details.mkdir(parents=True, exist_ok=True)
    with run_lock(details):
        path = details / "protocol.json"
        if path.exists():
            require(read(path) == protocol, "Evaluation protocol, adapter, questions or implementation changed; use a new output directory")
        else:
            dump(path, protocol)
        return Evaluation(args, protocol, env).run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"Retention evaluation: {exc}", file=sys.stderr)
        raise SystemExit(2)
