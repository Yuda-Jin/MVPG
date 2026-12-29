"""Re-evaluate one pinned public model without inventing training-step state.

Uses the same five benchmark sources, answer validators and scoring programs as
the current retention evaluation. It never registers a released model as one of
our trained checkpoints. Queue/table registration belongs to the caller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mvpg_run.released_models import EFUF_FILENAMES, validate_spec
from run import evaluate_retention as retention
from run.evaluate_checkpoint import read, require, run_lock, sha, write
from run.summarize_eval_results import parse_log, validate_artifact

BENCHMARKS = retention.BENCHMARKS
COUNTS = {"qa": 90, "mmhal": 96, "pope": 3000, "amber": 1004, "object": 300}
OBJECT_MODES = ("gpt", "local")
STAGES = tuple(name for bench in BENCHMARKS for name in (
    ("qa_generate", "qa_review", "qa_score") if bench == "qa" else
    ("object_generate", "object_score_local", "object_score_gpt") if bench == "object" else
    (bench + "_generate", bench + "_score")))
COMMON_REQUIRED_METRICS = (
    "llava_bench_gpt_score", "mmhal_avg_score", "mmhal_hallucination_rate",
    "pope_adv_accuracy", "pope_adv_precision", "amber_chair", "amber_cover",
    "amber_hal", "amber_cog",
)
REQUIRED_METRICS = COMMON_REQUIRED_METRICS + ("object_hal_gpt_chairs", "object_hal_gpt_chairi")
_CONFIG_FILES = {
    "config.json", "adapter_config.json", "generation_config.json",
    "preprocessor_config.json", "processor_config.json", "tokenizer_config.json",
    "tokenizer.json", "special_tokens_map.json", "added_tokens.json", "vocab.json",
    "merges.txt", "tokenizer.model", "spiece.model", "chat_template.jinja",
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
}


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _public_text(value, name):
    require(isinstance(value, str) and value.strip(), f"Missing {name}")
    require(not re.search(r"[\r\n\x00]", value), f"Invalid {name}")
    return value


def _relative_file(value):
    require(isinstance(value, str) and value and "\\" not in value,
            "Artifact file paths must be relative POSIX paths")
    p = PurePosixPath(value)
    require(not p.is_absolute() and ".." not in p.parts and ":" not in value,
            "Unsafe artifact file path")
    return value


def _inference_file(path):
    name = path.name
    return (name in _CONFIG_FILES or name in EFUF_FILENAMES or name.endswith(".safetensors") or
            (name.endswith(".bin") and not any(word in name.lower() for word in
                ("optimizer", "training_args", "scheduler", "rng_state"))))


def artifact_identity(artifact, name):
    """Hash actual inference files; a repository name alone is not identity."""
    require(isinstance(artifact, dict), f"Missing {name} artifact")
    repo = _public_text(artifact.get("repo_id"), name + " repo_id")
    require(re.fullmatch(r"[\w.-]+/[\w.-]+", repo), f"Invalid {name} repository ID")
    revision = artifact.get("revision")
    require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
            f"{name} needs a pinned 40-character revision")
    local = Path(_public_text(artifact.get("local_path"), name + " local_path")).expanduser().resolve()
    require(local.is_dir(), f"{name} local directory is missing")
    files = sorted(p for p in local.rglob("*") if p.is_file() and
                   not any(part.startswith(".") for part in p.relative_to(local).parts) and
                   _inference_file(p))
    require(files, f"{name} has no inference files")
    digests = {p.relative_to(local).as_posix(): sha(p) for p in files}
    require(any(p.endswith((".bin", ".safetensors")) or
                (artifact.get("format") == "projector" and p in EFUF_FILENAMES) for p in digests),
            f"{name} has no model parameters")
    declared = artifact.get("files")
    require(isinstance(declared, list) and declared, f"{name} needs an audited file manifest")
    seen = set()
    for item in declared:
        require(isinstance(item, dict), f"Invalid {name} file metadata")
        relative = _relative_file(item.get("path"))
        require(relative not in seen, f"Duplicate {name} artifact file")
        seen.add(relative)
        file = local / relative
        require(file.is_file(), f"Missing declared {name} inference file: {relative}")
        size = item.get("size", item.get("bytes"))
        require(type(size) is int and size > 0 and file.stat().st_size == size,
                f"{name} artifact size differs: {relative}")
        require(isinstance(item.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", item["sha256"]),
                f"Invalid published {name} SHA256")
        actual = digests[relative] if relative in digests else sha(file)
        require(actual == item["sha256"], f"{name} artifact SHA256 differs: {relative}")
        digests[relative] = actual
    require(not (set(digests) - seen), f"{name} has unmanifested inference files")
    source = {key: _public_text(artifact[key], key) for key in ("subfolder", "provider") if key in artifact}
    return {"repo_id": repo, "revision": revision, "local_path": str(local),
            "format": artifact.get("format"), "files_sha256": digests, **source}


def model_identity(spec):
    require(isinstance(spec, dict), "Model spec must be an object")
    ident = _public_text(spec.get("id"), "model id")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", ident), "Unsafe model ID")
    require(spec.get("backend") in {"llava15", "qwen25vl"}, "Unsupported released-model backend")
    require(spec.get("dtype", "bfloat16") == "bfloat16", "Unified evaluation requires bfloat16")
    release = spec.get("release")
    options = spec.get("load_options", {})
    require(isinstance(options, dict), "load_options must be an object")
    validate_spec(spec)
    # These are the loader's public settings, never environment/API credentials.
    def public_options(value):
        if isinstance(value, dict):
            return all(not re.search(r"secret|password|api.?key|access.?token", str(k), re.I)
                       and public_options(v) for k, v in value.items())
        if isinstance(value, list):
            return all(public_options(v) for v in value)
        return value is None or isinstance(value, (str, bool, int, float))
    require(public_options(options), "Credentials do not belong in model specs")
    extra_artifacts = {key: artifact_identity(spec[key], label) for key, label in
                       (("pre_adapter", "preceding adapter"), ("sft_model", "SFT model")) if spec.get(key)}
    return {"id": ident, "backend": spec["backend"], "dtype": "bfloat16",
            "base_model": artifact_identity(spec.get("base_model"), "base model"),
            "release": artifact_identity(release, "release") if release is not None else None,
            "vision_model": artifact_identity(spec.get("vision_model"), "vision model")
                            if spec["backend"] == "llava15" else None,
            "load_options": options, **extra_artifacts}


def _read_rows(path):
    if path.suffix == ".json":
        rows = read(path)
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(isinstance(rows, list), "Benchmark source must be a list")
    return rows


def _child(root, relative):
    _relative_file(relative)
    return root / relative


def image_identity(data_root, paths):
    """Fingerprint image bytes, not just questions or file modification dates.

    ObjectHal embeds its image bytes in the question JSONL, already covered by
    sources_sha256. Repeated QA/POPE images are hashed once.
    """
    files = set()
    for bench, source in paths.items():
        rows = _read_rows(source)
        require(len(rows) == COUNTS[bench], f"Unexpected {bench} question count")
        if bench == "object":
            continue
        for row in rows:
            if bench == "mmhal":
                name = Path(row["image_src"]).name
                image = _child(data_root / "mmhal/images", name)
            elif bench == "amber":
                image = _child(data_root / "AMBER/image", row["image"])
            elif bench == "pope":
                image = _child(data_root / "coco/val2014", row["image"])
            else:
                image = _child(data_root / "coco/train2017", row["image"])
                if not image.is_file():
                    image = _child(data_root / "coco/val2017", row["image"])
            require(image.is_file(), f"Missing benchmark image for {bench}: {image.name}")
            files.add(image.resolve())
    return {str(p): sha(p) for p in sorted(files)}


def generation_settings(backend):
    return {"temperature": 0.0, "num_beams": 1, "top_p": None,
            "image_aspect_ratio": "pad" if backend == "llava15" else "native_processor",
            "conv_mode": "llava_v1" if backend == "llava15" else "native_chat_template",
            "precision": "bf16", "caption_max_new_tokens": 1024, "pope_max_new_tokens": 64,
            "test_prompts": {b: ("\nAnswer the question using a single word or phrase."
                                   if b == "pope" else "") for b in BENCHMARKS}}


def make_protocol(args, env):
    spec = read(args.model_spec)
    model = model_identity(spec)
    paths = retention.sources(args.data_root)
    base = REPO / "eval_llava_rlhf_coco"
    data_files = list(paths.values()) + [base / name for name in (
        "llava/qa90_gpt4_answer.jsonl", "table/caps_boxes_coco2014_val_80.jsonl", "table/rule.json",
        "AMBER_data/annotations.json", "AMBER_data/relation.json", "AMBER_data/safe_words.txt",
        "AMBER_data/metrics.txt", "object_hal/synonyms_refine.txt")]
    data_files += [args.data_root / "coco/annotations" / name for name in (
        "captions_train2014.json", "captions_val2014.json", "instances_train2014.json", "instances_val2014.json")]
    scorer_files = [base / name for name in (
        "eval_gpt_review_visual.py", "summarize_gpt_review.py", "eval_gpt_mmhal.py",
        "eval_gpt_obj_halbench.py", "summarize_eval_pope.py", "AMBER_eval.py")]
    implementation = scorer_files + [Path(__file__), REPO / "run/evaluate_retention.py",
        REPO / "run/evaluate_checkpoint.py", REPO / "run/summarize_eval_results.py",
        REPO / "mvpg_run/released_models.py", REPO / "mvpg_run/released_generation.py",
        REPO / "mvpg_run/eval_batch.py", REPO / "mvpg_run/llava_inference.py"]
    require(all(p.is_file() for p in data_files + implementation),
            "Required benchmark data or released-model implementation is missing")
    endpoint = env.get("OPENAI_ENDPOINT") or env.get("OPENAI_BASE_URL") or None
    if endpoint:
        uri = urlsplit(endpoint)
        require(uri.scheme in {"http", "https"} and uri.netloc and
                not (uri.username or uri.password or uri.query or uri.fragment),
                "Judge endpoint must be an HTTP(S) URL without credentials or query parameters")
    require(bool(env.get("OPENAI_API_KEY")), "Judge API key is missing; no evaluation was started")
    protocol = {"schema": "released_model_evaluation_v1", "model": model,
        "model_spec_sha256": sha(args.model_spec), "training_step": None,
        "data_root": str(args.data_root), "batch_size": args.batch_size,
        "object_mode": args.object_mode,
        "generation": generation_settings(model["backend"]),
        "scope": {"qa": 90, "mmhal": 96, "pope_adversarial": 3000,
                  "amber_generative": 1004, "object": 300},
        "judge": {"model": env.get("GPT_MODEL") or "gpt-4", "endpoint": endpoint,
                  "thinking": env.get("JUDGE_THINKING") or None},
        "sources_sha256": {str(p.resolve()): sha(p) for p in data_files},
        "images_sha256": image_identity(args.data_root, paths),
        "auxiliary_models_sha256": model.get("vision_model"),
        "scoring_implementation_sha256": {str(p.resolve()): sha(p) for p in scorer_files},
        "implementation_sha256": {str(p.resolve()): sha(p) for p in implementation}}
    protocol["protocol_sha256"] = canonical_sha(protocol)
    return protocol


class ReleasedEvaluation:
    def __init__(self, args, protocol, env):
        self.args, self.protocol, self.env = args, protocol, env
        self.object_mode = protocol.get("object_mode", "gpt")
        require(self.object_mode in OBJECT_MODES, "Unknown ObjectHal scoring mode")
        self.stages = STAGES
        self.required_metrics = REQUIRED_METRICS
        if self.object_mode == "local":
            self.stages = tuple(name for name in STAGES if name != "object_score_gpt")
            self.required_metrics = COMMON_REQUIRED_METRICS + ("object_hal_local_chairs", "object_hal_local_chairi")
        self.root = args.output_dir
        self.details = self.root / "details"
        self.paths = retention.sources(args.data_root)
        self.state_path = self.details / "status.json"
        self.state = read(self.state_path) if self.state_path.exists() else {
            "stages": {}, "status": "running", "model_id": protocol["model"]["id"],
            "protocol_sha256": protocol["protocol_sha256"]}
        require(self.state.get("protocol_sha256") == protocol["protocol_sha256"] and
                self.state.get("model_id") == protocol["model"]["id"],
                "Evaluation state belongs to another model or protocol")
        require(set(self.state.get("stages", {})) <= set(self.stages), "Unexpected evaluation stages")

    def paths_for(self, bench):
        for name in ("answers", "reviews", "logs"):
            (self.details / name).mkdir(parents=True, exist_ok=True)
        return self.details / "answers" / (bench + ".jsonl")

    def save(self):
        self.state["updated_at_unix"] = time.time()
        retention.dump(self.state_path, self.state)
        self.publish()

    def stage(self, name, command, inputs, outputs, validate, env=None):
        require(name in self.stages, "Unknown released evaluation stage")
        self.paths_for(name.split("_")[0])
        log = self.details / "logs" / (name + ".log")
        fingerprint = {"command": command, "protocol_sha256": self.protocol["protocol_sha256"],
                       "inputs_sha256": {str(p): sha(p) for p in inputs}}
        prior = self.state["stages"].get(name, {})
        try:
            if prior.get("status") == "completed" and prior.get("fingerprint") == fingerprint:
                validate()
                require(prior.get("outputs_sha256") == {str(p): sha(p) for p in outputs},
                        "Completed stage output changed")
                print(f"Reused {name}", flush=True)
                return True
        except (ValueError, OSError, KeyError, TypeError):
            pass
        if name.endswith("_generate"):
            bench = name.removesuffix("_generate")
            for dependent, record in self.state["stages"].items():
                if dependent.startswith(bench + "_") and dependent != name:
                    record["status"] = "blocked"
            for review in (self.details / "reviews").glob(bench + "*"):
                if ".incomplete." not in review.name:
                    retention.preserve(review)
            for output in outputs:
                retention.preserve(output)
        elif prior.get("status") == "completed" or (prior and prior.get("fingerprint") != fingerprint):
            for output in outputs:
                if output != log:
                    retention.preserve(output)
                    retention.preserve(Path(str(output) + ".meta.json"))
                    retention.preserve(Path(str(output) + ".gpt_objects.jsonl"))
        retention.preserve(log)
        record = {"status": "running", "fingerprint": fingerprint, "log": str(log),
                  "started_at_unix": time.time()}
        self.state["stages"][name] = record
        self.save()
        try:
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command, cwd=REPO, env=env or self.env,
                                        stdout=stream, stderr=subprocess.STDOUT)
            require(result.returncode == 0, f"Stage {name} exited with {result.returncode}; see its log")
            validate()
            record.update(status="completed", exit_code=0,
                          outputs_sha256={str(p): sha(p) for p in outputs})
        except (ValueError, OSError, KeyError, TypeError) as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        record["finished_at_unix"] = time.time()
        self.save()
        return record["status"] == "completed"

    def generate(self, bench):
        answer = self.paths_for(bench)
        receipt = Path(str(answer) + ".generation.json")
        command = [sys.executable, "-u", "-m", "mvpg_run.released_generation",
                   "--model-spec", str(self.args.model_spec), "--benchmark", bench,
                   "--data-root", str(self.args.data_root), "--output", str(answer),
                   "--batch-size", str(self.args.batch_size)]
        return self.stage(bench + "_generate", command, [self.args.model_spec, self.paths[bench]],
                          [answer, receipt], lambda: self.validate_generation(bench, answer, receipt))

    def validate_generation(self, bench, answer, receipt):
        retention.validate_answers(bench, answer, self.paths[bench])
        meta = read(receipt)
        expected = {"schema": "released_generation_v1", "benchmark": bench,
            "answer_count": COUNTS[bench], "model_spec_sha256": self.protocol["model_spec_sha256"],
            "source_sha256": sha(self.paths[bench]), "answer_sha256": sha(answer),
            "model_id": self.protocol["model"]["id"], "backend": self.protocol["model"]["backend"],
            "batch_size_requested": self.args.batch_size,
            "batch_size_effective": 1 if bench in {"mmhal", "object"} else self.args.batch_size}
        require(isinstance(meta, dict) and all(meta.get(k) == v for k, v in expected.items()),
                "Generated answers have missing or mismatched model/input provenance")
        generation = meta.get("generation", {})
        expected_generation = {"temperature": 0.0, "num_beams": 1,
            "image_aspect_ratio": self.protocol["generation"]["image_aspect_ratio"],
            "max_new_tokens": 64 if bench == "pope" else 1024, "precision": "bfloat16"}
        require(all(generation.get(k) == v for k, v in expected_generation.items()),
                "Generation receipt has different decode settings")
        require(isinstance(meta.get("load_audit"), dict) and meta["load_audit"],
                "Generation lacks a parameter-loading audit")

    def score(self, bench):
        answer = self.paths_for(bench)
        prefix = [sys.executable, "-u"]
        base = REPO / "eval_llava_rlhf_coco"
        judge = self.protocol["judge"]["model"]
        review = self.details / "reviews" / (bench + ".jsonl")
        if bench == "qa":
            inputs = [self.paths[bench], base / "table/caps_boxes_coco2014_val_80.jsonl",
                      base / "llava/qa90_gpt4_answer.jsonl", answer, base / "table/rule.json"]
            command = prefix + [str(base / "eval_gpt_review_visual.py"), "--question", str(inputs[0]),
                "--context", str(inputs[1]), "--answer-list", str(inputs[2]), str(answer),
                "--rule", str(inputs[4]), "--output", str(review), "--gpt-model", judge]
            if not self.stage("qa_review", command, inputs, [review, Path(str(review) + ".meta.json")],
                              lambda: validate_artifact("qa_review", str(review), str(self.paths[bench]))):
                return False
            command = prefix + [str(base / "summarize_gpt_review.py"), "-d", str(review.parent), "-f", review.name]
            keys, name, inputs, outputs = ["llava_bench_gpt_score"], "qa_score", [review], []
        elif bench == "mmhal":
            command = prefix + [str(base / "eval_gpt_mmhal.py"), "--response", str(answer),
                                "--evaluation", str(review), "--gpt-model", judge]
            keys = ["mmhal_avg_score", "mmhal_hallucination_rate"]
            name, inputs, outputs = "mmhal_score", [answer], [review, Path(str(review) + ".meta.json")]
        elif bench == "pope":
            command = prefix + [str(base / "summarize_eval_pope.py"), "--answers-file", str(answer),
                                "--label-file", str(self.paths[bench])]
            keys = ["pope_adv_" + k for k in ("accuracy", "precision", "recall", "f1", "yes_ratio")]
            name, inputs, outputs = "pope_score", [answer, self.paths[bench]], []
        elif bench == "amber":
            command = prefix + [str(base / "AMBER_eval.py"), "--inference_data", str(answer), "--evaluation_type", "g"]
            keys = ["amber_" + k for k in ("chair", "cover", "hal", "cog")]
            name, inputs, outputs = "amber_score", [answer], []
        else:
            modes = ("local", "gpt") if self.object_mode == "gpt" else ("local",)
            for mode in modes:
                object_review = self.details / "reviews" / ("object_" + mode + ".json")
                name = "object_score_" + mode
                log = self.details / "logs" / (name + ".log")
                command = prefix + [str(base / "eval_gpt_obj_halbench.py"), "--answers_file", str(answer),
                    "--evaluation_file", str(object_review), "--coco_path", str(self.args.data_root / "coco/annotations")]
                if mode == "gpt":
                    command += ["--gpt-model", judge, "--use_gpt"]
                if not self.stage(name, command, [answer], [object_review, log],
                    lambda log=log: retention.valid_metrics(log, ["object_hal_" + k for k in
                                                                 ("chairs", "chairi", "chairs_refine")])):
                    return False
            return True
        log = self.details / "logs" / (name + ".log")
        def validate():
            retention.valid_metrics(log, keys)
            if bench == "mmhal":
                retention.exact_mmhal_metrics(review)
        return self.stage(name, command, inputs, [*outputs, log], validate)

    def _metrics(self):
        metrics = {}
        for name in ("qa_score", "mmhal_score", "pope_score", "amber_score", "object_score_local", "object_score_gpt"):
            record = self.state["stages"].get(name, {})
            if not self.record_valid(name):
                continue
            parsed = parse_log(self.details / "logs" / (name + ".log"))
            if name == "mmhal_score":
                parsed.update(retention.exact_mmhal_metrics(self.details / "reviews/mmhal.jsonl"))
            if name.startswith("object_score_"):
                mode = name.removeprefix("object_score_")
                parsed = {k.replace("object_hal_", "object_hal_" + mode + "_"): v for k, v in parsed.items()}
            metrics.update(parsed)
        return metrics

    def record_valid(self, name):
        record = self.state["stages"].get(name, {})
        if record.get("status") != "completed" or not isinstance(record.get("outputs_sha256"), dict):
            return False
        try:
            return record["outputs_sha256"] == {p: sha(p) for p in record["outputs_sha256"]}
        except OSError:
            return False

    def publish(self):
        metrics = self._metrics()
        lengths = {bench: retention.answer_lengths(bench, self.details / "answers" / (bench + ".jsonl"))
                   for bench in BENCHMARKS if self.record_valid(bench + "_generate")}
        complete = self.state["status"] == "completed"
        if complete:
            require(set(self.state["stages"]) == set(self.stages) and
                    all(v.get("status") == "completed" for v in self.state["stages"].values()),
                    f"A complete {self.object_mode} evaluation needs exactly {len(self.stages)} completed stages")
            require(all(k in metrics and math.isfinite(metrics[k]) for k in self.required_metrics),
                    "A complete released evaluation needs all eleven metrics")
            for stage in self.state["stages"].values():
                require(stage["outputs_sha256"] == {p: sha(p) for p in stage["outputs_sha256"]},
                        "Completed stage output changed before publication")
        report = {"schema": "released_model_evaluation_v1", "status": self.state["status"],
            "result_source": "officialweights_retest", "model": self.protocol["model"], "training_step": None,
            "model_spec_sha256": self.protocol["model_spec_sha256"], "judge": self.protocol["judge"],
            "scope": self.protocol["scope"], "generation": self.protocol["generation"],
            "object_mode": self.object_mode,
            "batch_size": self.protocol["batch_size"], "metrics": metrics, "response_lengths": lengths,
            "protocol_sha256": self.protocol["protocol_sha256"],
            "sources_sha256": self.protocol["sources_sha256"],
            "images_sha256": self.protocol["images_sha256"],
            "scoring_implementation_sha256": self.protocol["scoring_implementation_sha256"],
            "stages": self.state["stages"],
            "limitations": ["Official released weights were re-evaluated; training was not reproduced.",
                "Paper results using another judge/protocol must remain labelled paper-reported.",
                "QA90 is a small capability diagnostic, not a comprehensive general capability evaluation."]}
        retention.dump(self.root / "results.json", report)
        text = ["# Official model re-evaluation", "", f"Model: `{self.protocol['model']['id']}`. Status: **{self.state['status']}**.",
                f"QA90 and MMHal judge: `{self.protocol['judge']['model']}`. ObjectHal scoring: `{self.object_mode}`.",
                "", "| Metric | Value |", "| --- | ---: |"]
        for key, title, scale in retention.METRICS:
            if key in self.required_metrics:
                text.append(f"| {title} | {'—' if key not in metrics else f'{metrics[key] * scale:.2f}'} |")
        text += ["", "| Benchmark | Mean answer words |", "| --- | ---: |"]
        text += [f"| {b} | {lengths[b]['mean_words']:.2f} |" for b in BENCHMARKS if b in lengths]
        text += ["", *["- " + note for note in report["limitations"]], ""]
        write(self.root / "results.md", "\n".join(text))

    def run(self):
        self.state["status"] = "running"
        self.save()
        for bench in BENCHMARKS:
            if not self.generate(bench) or not self.score(bench):
                self.state["status"] = "incomplete"
                self.save()
                return 1
        self.state["status"] = "completed"
        try:
            self.save()
        except (ValueError, OSError, KeyError, TypeError):
            self.state["status"] = "incomplete"
            self.save()
            raise
        return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-spec", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--env-file", type=Path, default=REPO / ".env")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--object-mode", choices=OBJECT_MODES, default="gpt",
                        help="ObjectHal scoring mode. Local uses the COCO vocabulary. GPT also computes the local diagnostic.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for name in ("model_spec", "output_dir", "data_root", "env_file"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    env = retention.load_environment(args.env_file)
    protocol = make_protocol(args, env)
    details = args.output_dir / "details"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        require((details / "protocol.json").is_file(), "Output directory lacks a released evaluation protocol")
        require(not ({p.name for p in args.output_dir.iterdir()} - {"results.json", "results.md", "details"}),
                "Output directory contains unrelated files")
    details.mkdir(parents=True, exist_ok=True)
    with run_lock(details):
        path = details / "protocol.json"
        if path.exists():
            require(read(path) == protocol, "Model, judge, benchmark data/images or code changed; use a new output directory")
        else:
            retention.dump(path, protocol)
        return ReleasedEvaluation(args, protocol, env).run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Released evaluation: {exc}", file=sys.stderr)
        raise SystemExit(2)
