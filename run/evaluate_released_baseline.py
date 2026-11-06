"""Re-evaluate a verified official release with the retained twelve-stage protocol.

An internal stage slot is used by the shared runner. It is not a training step:
published results and registry records always use steps=null for releases.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from run import evaluate_retention as retained
from run.compare_experiments import DEFAULT_OUTPUT, file_hash, update_registry, validate_row
from run.evaluate_checkpoint import PAPER_COLUMNS, read, require, run_lock, write
from run.register_retention_results import PAPER_METRICS, REQUIRED_STAGES, _completed_stages

SCHEMA = "mvpg_official_release_evaluation_v1"
MODE = "official_release_reevaluation"


def verify_release(path):
    manifest = read(path)
    require(isinstance(manifest, dict) and manifest.get("schema") in {
        "mvpg_official_release_v1", "released_baseline_v1"}, "Unsupported official release manifest schema")
    for key in ("method", "model_family", "repository", "revision", "local_dir"):
        require(isinstance(manifest.get(key), str) and manifest[key].strip(), f"Release needs {key}")
    require(re.fullmatch(r"[0-9a-f]{40}", manifest["revision"]), "Release revision must be a full immutable commit hash")
    require(manifest.get("format") in {"lora", "full"}, "Release format must be lora or full")
    root = Path(manifest["local_dir"]).expanduser().resolve()
    require(root.is_dir(), "Official release directory does not exist")
    files = manifest.get("files")
    require(isinstance(files, dict) and files, "Release needs sealed inference files")
    for name, record in files.items():
        require(isinstance(name, str) and name and "\\" not in name
                and not PurePosixPath(name).is_absolute() and not PureWindowsPath(name).drive
                and ".." not in PurePosixPath(name).parts, "Unsafe release file path")
        item = (root / name).resolve()
        require(root in item.parents and item.is_file(), f"Missing or unsafe release file: {name}")
        require(isinstance(record, dict) and type(record.get("size")) is int and record["size"] >= 0,
                f"Release file lacks size: {name}")
        digest = record.get("sha256")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid release hash: {name}")
        require(item.stat().st_size == record["size"] and file_hash(item) == digest,
                f"Official release file size or hash differs: {name}")
        published = record.get("published_lfs_sha256")
        require(published is None or published == digest, f"Official LFS content hash differs: {name}")
    if manifest["format"] == "lora":
        require("adapter_config.json" in files and any(name in files for name in (
            "adapter_model.safetensors", "adapter_model.bin")), "LoRA release lacks adapter configuration or weights")
    else:
        require("config.json" in files, "Full release lacks model config.json")
        require(any(re.fullmatch(r"(?:model.*\.safetensors|pytorch_model.*\.bin)", name) for name in files),
                "Full release lacks model weights")
        require(any(name in files for name in ("tokenizer.model", "tokenizer.json")), "Full release lacks tokenizer")
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if name in files:
                index = read(root / name)
                shards = set((index.get("weight_map") or {}).values())
                require(shards and shards <= files.keys(), "Release manifest omits indexed weight shards")
    # A loader must not silently choose an unsealed alternative weight/config.
    for item in root.iterdir():
        if item.is_file() and (item.suffix in {".bin", ".safetensors", ".model"}
                or item.name in {"config.json", "adapter_config.json", "tokenizer.json", "tokenizer_config.json",
                                 "model.safetensors.index.json", "pytorch_model.bin.index.json"}):
            require(item.name in files, f"Unsealed inference file in release directory: {item.name}")
    result = {key: copy.deepcopy(manifest[key]) for key in (
        "schema", "method", "model_family", "format", "repository", "revision", "files")}
    result["local_dir"] = str(root)
    return result


def model_files_identity(directory):
    """Seal local model configuration, tokenizer, indexes and every weight shard."""
    root = Path(directory).expanduser().resolve()
    require(root.is_dir() and (root / "config.json").is_file(), f"Local model configuration is missing: {root}")
    weights = set(root.glob("pytorch_model*.bin")) | set(root.glob("model*.safetensors"))
    require(weights, f"Local model weights are missing: {root}")
    files = {root / name for name in ("config.json", "tokenizer_config.json", "tokenizer.model", "tokenizer.json",
        "special_tokens_map.json", "generation_config.json", "preprocessor_config.json") if (root / name).is_file()}
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = root / name
        if not index_path.is_file():
            continue
        files.add(index_path)
        mapping = read(index_path).get("weight_map")
        require(isinstance(mapping, dict) and mapping, f"Empty weight index: {index_path}")
        for name in mapping.values():
            require(isinstance(name, str) and name and "\\" not in name and ".." not in PurePosixPath(name).parts
                    and not PurePosixPath(name).is_absolute() and not PureWindowsPath(name).drive,
                    "Unsafe model weight index path")
            # HF snapshot shards may be symlinks into the local blob cache.
            # Their lexical names stay under this explicit model directory;
            # hashing follows the symlink and seals the actual bytes loaded.
            shard = root / name
            require(root in shard.parents and shard.is_file(), f"Missing indexed model shard: {name}")
            weights.add(shard)
    files.update(weights)
    return {str(path): {"sha256": file_hash(path), "size": path.stat().st_size} for path in sorted(files)}


def make_protocol(args, env):
    require(bool(env.get("OPENAI_API_KEY")), "Configure the existing benchmark judge before GPU evaluation")
    release = verify_release(args.release_manifest)
    require(Path(args.model_base).is_dir(), "--model-base must point to the existing local base model")
    endpoint = env.get("OPENAI_ENDPOINT") or env.get("OPENAI_BASE_URL") or None
    if endpoint:
        uri = urlsplit(endpoint)
        require(not (uri.username or uri.password or uri.query or uri.fragment), "Judge endpoint cannot contain credentials")
    base = REPO / "eval_llava_rlhf_coco"
    data = list(retained.sources(args.data_root).values()) + [base / name for name in (
        "llava/qa90_gpt4_answer.jsonl", "table/caps_boxes_coco2014_val_80.jsonl", "table/rule.json",
        "AMBER_data/annotations.json", "AMBER_data/relation.json", "AMBER_data/safe_words.txt", "AMBER_data/metrics.txt")]
    data += sorted((args.data_root / "coco/annotations").glob("*.json"))
    code = list(base.glob("*.py")) + [Path(__file__), REPO / "run/evaluate_retention.py",
        REPO / "run/evaluate_checkpoint.py", REPO / "run/summarize_eval_results.py",
        REPO / "mvpg_run/eval_batch.py", REPO / "mvpg_run/llava_inference.py",
        REPO / "mvpg_run/released_baseline_inference.py"]
    require(all(path.is_file() for path in data + code), "Required benchmark data or implementation is missing")
    base_root = Path(args.model_base)
    base_files = [base_root / name for name in ("config.json", "tokenizer_config.json", "tokenizer.model", "tokenizer.json")
                  if (base_root / name).is_file()]
    require(base_root / "config.json" in base_files, "Base model lacks config.json")
    base_config = read(base_root / "config.json")
    require("llava" in str(base_config.get("model_type", "")).lower()
            or any("llava" in str(name).lower() for name in base_config.get("architectures", [])),
            "Base model is not a LLaVA model")
    family_size = re.search(r"(?:^|[-_ ])(7|13)b(?:$|[-_ ])", release["model_family"], re.I)
    if family_size:
        width, layers = {"7": (4096, 32), "13": (5120, 40)}[family_size[1]]
        require(base_config.get("hidden_size") == width and base_config.get("num_hidden_layers") == layers,
                "Base model configuration differs from the release model family")
    base_identity = model_files_identity(base_root)
    loaded_root = base_root if release["format"] == "lora" else Path(release["local_dir"])
    vision_root = Path(env.get("LLAVA_CLIP_DIR") or loaded_root.parent / "clip-vit-large-patch14-336").expanduser().resolve()
    vision_identity = model_files_identity(vision_root)
    return {"schema": SCHEMA, "evaluation_mode": MODE, "steps": None,
        "release": release, "release_manifest_sha256": file_hash(args.release_manifest),
        "model_base": str(base_root.resolve()), "base_configuration_sha256": {str(p): file_hash(p) for p in base_files},
        "base_model_files": base_identity, "vision_model_path": str(vision_root), "vision_model_files": vision_identity,
        "data_root": str(args.data_root), "batch_size": args.batch_size,
        "scope": {"qa": 90, "mmhal": 96, "pope_adversarial": 3000, "amber_generative": 1004, "object": 300},
        "generation": {"temperature": 0.0, "image_aspect_ratio": "pad", "conv_mode": "llava_v1", "precision": "bf16",
                       "caption_max_new_tokens": 1024, "pope_max_new_tokens": 64},
        "judge": {"model": env.get("GPT_MODEL") or "gpt-4", "endpoint": endpoint,
                  "thinking": env.get("JUDGE_THINKING") or None},
        "sources_sha256": {str(path.resolve()): file_hash(path) for path in data},
        "implementation_sha256": {str(path.resolve()): file_hash(path) for path in code}}


def generation_command(bench, protocol, answer, source):
    release = protocol["release"]
    info = {"model_base": protocol["model_base"], "checkpoint": release["local_dir"]}
    command = retained.generation_command(bench, info, answer, source, Path(protocol["data_root"]), protocol["batch_size"])
    command += ["--released-format", release["format"]]
    if release["format"] == "full":
        command[command.index("--model-path") + 1] = release["local_dir"]
        for option in ("--use-qlora", "--qlora-path"):
            index = command.index(option)
            del command[index:index + 2]
    return command


class ReleasedEvaluation(retained.Evaluation):
    def paths_for(self, slot, bench):
        root = self.details / "model"
        for name in ("answers", "reviews", "logs"):
            (root / name).mkdir(parents=True, exist_ok=True)
        return root, root / f"answers/{bench}.jsonl"

    def generate(self, bench, info):
        _, answer = self.paths_for(0, bench)
        command = generation_command(bench, self.protocol, answer, self.paths[bench])
        return self.stage(0, bench + "_generate", command, [self.paths[bench], self.details / "protocol.json"],
            [answer], lambda: retained.validate_answers(bench, answer, self.paths[bench]),
            env=dict(self.env, MMHAL_DATA_ROOT=str(self.args.data_root / "mmhal")))

    def measurements(self):
        metrics, lengths = {}, {}
        root, _ = self.paths_for(0, "qa")
        for name in ("qa_score", "mmhal_score", "pope_score", "amber_score", "object_score_local", "object_score_gpt"):
            if self.state["stages"].get("000000/" + name, {}).get("status") == "completed":
                parsed = retained.parse_log(root / f"logs/{name}.log")
                if name == "mmhal_score":
                    parsed.update(retained.exact_mmhal_metrics(root / "reviews/mmhal.jsonl"))
                if name.startswith("object_score_"):
                    mode = name.removeprefix("object_score_")
                    parsed = {key.replace("object_hal_", f"object_hal_{mode}_"): value for key, value in parsed.items()}
                metrics.update(parsed)
        for bench in retained.BENCHMARKS:
            if self.state["stages"].get("000000/" + bench + "_generate", {}).get("status") == "completed":
                lengths[bench] = retained.answer_lengths(bench, root / f"answers/{bench}.jsonl")
        paper = {key: metrics.get(key) for key in PAPER_METRICS}
        paper.update(object_hal_chairs=metrics.get("object_hal_gpt_chairs"), object_hal_chairi=metrics.get("object_hal_gpt_chairi"))
        return paper, metrics, lengths

    def complete(self):
        stages = self.state["stages"]
        if set(stages) != {"000000/" + name for name in REQUIRED_STAGES}:
            return False
        if not _completed_stages(stages, 0, self.root.resolve()):
            return False
        metrics, _, lengths = self.measurements()
        if not all(type(value) in (int, float) and math.isfinite(value) for value in metrics.values()):
            return False
        for bench in retained.BENCHMARKS:
            _, answer = self.paths_for(0, bench)
            retained.validate_answers(bench, answer, self.paths[bench])
            expected = self.protocol["scope"][{"pope": "pope_adversarial", "amber": "amber_generative"}.get(bench, bench)]
            if lengths.get(bench, {}).get("count") != expected:
                return False
        return True

    def publish(self):
        metrics, auxiliary, lengths = self.measurements()
        release = self.protocol["release"]
        report = {"schema": SCHEMA, "status": self.state["status"], "evaluation_mode": MODE, "steps": None,
            "method": release["method"], "model": release["model_family"], "release": release,
            "judge": self.protocol["judge"], "scope": self.protocol["scope"], "metrics": metrics,
            "auxiliary_metrics": auxiliary, "response_lengths": lengths,
            "limitations": ["Official checkpoint reevaluation; the original training was not reproduced.",
                "Training steps are unknown and are not inferred from the evaluation stage slot.",
                "Judge, prompt and benchmark protocols must match before comparing scores with another run."]}
        retained.dump(self.root / "results.json", report)
        text = ["# Official release benchmark reevaluation", "", f"Method: **{release['method']}**. Status: **{self.state['status']}**.",
            f"Model: `{release['model_family']}`. Judge: `{self.protocol['judge']['model']}`.",
            f"Release: `{release['repository']}@{release['revision']}`.",
            "Training updates: **unknown (not inferred)**. Evaluation mode: official release reevaluation.",
            "", "| Metric | Score |", "| --- | ---: |"]
        for key, title, scale in PAPER_COLUMNS:
            value = metrics.get(key)
            text.append(f"| {title} | " + ("—" if value is None else f"{value * scale:.2f}") + " |")
        text += ["", "## Response length", "", "| Benchmark | Answers | Mean words | Empty answers |", "| --- | ---: | ---: | ---: |"]
        for bench, row in lengths.items():
            text.append(f"| {bench} | {row['count']} | {row['mean_words']:.2f} | {row['empty_answers']} |")
        failed = [name for name, value in self.state["stages"].items() if value.get("status") == "failed"]
        if failed:
            text += ["", "Failed stages: " + ", ".join(f"`{name}`" for name in failed) + "."]
        text += ["", *["- " + line for line in report["limitations"]], ""]
        write(self.root / "results.md", "\n".join(text))

    def register(self):
        require(self.state["status"] == "completed" and self.complete(), "Only all twelve verified stages can be registered")
        require(verify_release(self.args.release_manifest) == self.protocol["release"],
                "Official release changed during evaluation")
        report = read(self.root / "results.json")
        require(report.get("status") == "completed" and report.get("steps") is None
                and report.get("evaluation_mode") == MODE, "Release report identity differs")
        metrics, _, lengths = self.measurements()
        require(report.get("metrics") == metrics and report.get("response_lengths") == lengths,
                "Release report measurements differ from sealed stage outputs")
        release = self.protocol["release"]
        identity = json.dumps(self.protocol, sort_keys=True, ensure_ascii=False)
        run_id = "official_release_" + re.sub(r"[^A-Za-z0-9_-]", "_", release["method"]) + "_" + hashlib.sha256(identity.encode()).hexdigest()[:16]
        row = validate_row({"run_id": run_id, "source_type": "local_run", "method": "official-release:" + release["method"],
            "model": release["model_family"], "steps": None, "judge": self.protocol["judge"]["model"], "status": "complete",
            "metrics": metrics, "protocol": {**copy.deepcopy(self.protocol), "evaluation_status": "completed",
                "directly_comparable_to_paper": False, "response_lengths": lengths,
                "checkpoint_step_unit": "not_applicable_official_release",
                "object_hal_scoring": self.protocol["judge"]["model"] + " object extraction"},
            "source": {"results_json": str(self.root / "results.json"), "results_sha256": file_hash(self.root / "results.json"),
                "checkpoint": release["local_dir"], "repository": release["repository"], "revision": release["revision"],
                "release_manifest": str(self.args.release_manifest), "evaluation_manifest": str(self.details / "protocol.json"),
                "evaluation_manifest_sha256": file_hash(self.details / "protocol.json"),
                "completed_stage_outputs_sha256": {name: copy.deepcopy(self.state["stages"]["000000/" + name]["outputs_sha256"])
                    for name in REQUIRED_STAGES}}})
        update_registry(DEFAULT_OUTPUT, row)
        print(f"Registered {run_id}", flush=True)
        return row

    def run(self):
        self.state["status"] = "running"
        self.save()
        internal_slot = {"step": 0}  # Shared score/stage indexing only; never published as training metadata.
        for bench in retained.BENCHMARKS:
            if self.generate(bench, internal_slot):
                self.score(bench, internal_slot)
        self.state["status"] = "completed" if self.complete() else "incomplete"
        self.save()
        if self.state["status"] == "completed":
            self.register()
            return 0
        return 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest", required=True, type=Path)
    parser.add_argument("--model-base", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--env-file", type=Path, default=REPO / ".env")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for key in ("release_manifest", "model_base", "data_root", "output_dir", "env_file"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    return args


def seal_protocol(details, protocol):
    path = details / "protocol.json"
    if path.exists():
        require(read(path) == protocol, "Release, judge, data or implementation changed; use a new output directory")
    else:
        require(not (details / "status.json").exists(), "Existing stage state has no sealed protocol")
        retained.dump(path, protocol)


def main(argv=None):
    args = parse_args(argv)
    env = retained.load_environment(args.env_file)
    protocol = make_protocol(args, env)
    details = args.output_dir / "details"
    details.mkdir(parents=True, exist_ok=True)
    with run_lock(details):
        seal_protocol(details, protocol)
        return ReleasedEvaluation(args, protocol, env).run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"Released baseline evaluation: {exc}", file=sys.stderr)
        raise SystemExit(2)
