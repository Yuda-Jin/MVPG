"""Model-specific SpanCalib runs against the corresponding frozen online control.

This separate entry point leaves the already sealed LLaVA-7B experiment untouched.
Each model keeps its own native runtime, processor, initial adapter and evaluator.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run import run_spancalib_ablation as common

read, sha, require, dump = common.read, common.sha, common.require, common.dump

PROFILES = {
    "llava13b": {
        "model": "/root/autodl-tmp/cache/llava-v1.5-13b", "family": "llava15",
        "python": "/root/miniconda3/envs/mvpg/bin/python", "label": "LLaVA-13B",
        "initial_sha": "7c8e00afdb0807cd5c2a6f3798bd24d8aabcbd8c5574830498c4833a0fcc390d",
        "schema_model": "13b", "extra_args": [],
    },
    "qwen25vl7b": {
        "model": "/root/autodl-tmp/cache/released-baselines/Qwen--Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "family": "qwen25_vl", "python": "/root/autodl-tmp/envs/mvpg-qwen-release/bin/python",
        "label": "Qwen2.5-VL-7B",
        "initial_sha": "69dec06557c493a40ccdc2bbdc0a33833e069c94a5bc7d8ac3b73995882a19b7",
        "schema_model": "qwen25vl7b", "extra_args": ["--student-family", "qwen25_vl",
            "--qwen-min-pixels", "3136", "--qwen-max-pixels", "12845056",
            "--qwen-attention-implementation", "sdpa"],
    },
}


def adapt_model_evaluator(original, model_key):
    """Add detector identity checks without changing any benchmark implementation."""
    profile = PROFILES[model_key]
    identity = 'require(plan["config"]["model_name"] == "' + profile["model"] + '"'
    detector = ('\n                and plan["config"].get("verifier_execution") == "' + common.SPAN_EXECUTION + '"'
                '\n                and plan["config"]["span_feedback"]["model_root"] == "' + common.SPAN_ROOT + '"'
                '\n                and plan["config"]["span_feedback"]["detector"]["name"]'
                '\n                    == "released_spancalib_union_calibrated_strict_v1"')
    replacements = [
        (identity, identity + detector),
        (profile["label"] + " 逐样本纯 KL 两轮独立评估表", profile["label"] + " SpanCalib 双路两轮独立评估表"),
        ("mvpg_per_sample_purekl_" + profile["schema_model"] + "_epoch_evaluation_v1",
         "mvpg_spancalib_dual_" + model_key + "_epoch_evaluation_v1"),
    ]
    for old, new in replacements:
        require(original.count(old) == 1, "Control evaluator identity/display text changed")
        original = original.replace(old, new)
    return original


def model_file_hashes(directory, *, require_weights=True):
    directory = Path(directory)
    require(directory.is_dir(), "Model directory missing")
    weights = [p for p in directory.iterdir() if p.suffix in {".safetensors", ".bin", ".pt"}]
    require(weights if require_weights else (directory / "config.json").is_file(),
            "Model weights or encoder configuration missing")
    return {p.name: sha(p) for p in sorted(directory.iterdir())
            if p.is_file() and p.suffix in {".safetensors", ".bin", ".pt", ".json", ".model", ".txt"}}


class ModelSpanCalibExperiment(common.SpanCalibExperiment):
    def __init__(self, root, control, model_key):
        super().__init__(root, control)
        self.model_key = model_key
        self.profile = PROFILES[model_key]
        self.base_command[self.base_command.index("--model-name") + 1] = self.profile["model"]
        self.base_command += self.profile["extra_args"]

    def status(self, stage, **extra):
        dump(self.root / "job_status.json", {"schema": "mvpg_spancalib_dual_model_ablation_v1",
            "stage": stage, "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat(),
            "target_attempts": common.TARGET_ATTEMPTS, "epochs": 2, "model_key": self.model_key, **extra})

    def seal(self):
        from mvpg_run.claim_feedback.online_training import _initial_checkpoint
        require(sha(common.DATA) == common.INPUT_SHA, "Image manifest differs from the matched control")
        initial = _initial_checkpoint(self.initial)
        require(initial["state_sha256"] == self.profile["initial_sha"], "Wrong model's zero-update adapter")
        control_plan = read(self.control / "train/plan.json")
        require(control_plan["settings"]["initial_checkpoint"] == initial
                and control_plan["config"]["model_name"] == self.profile["model"]
                and control_plan["config"].get("student_family", "llava15") == self.profile["family"],
                "Control initialization/model family differs")
        original = {}
        for folder in ("mvpg_run", "run", "utils", "base_operations", "llava", "eval_llava_rlhf_coco"):
            for path in sorted((self.control / "source" / folder).rglob("*.py")):
                relative = path.relative_to(self.control / "source")
                if relative.as_posix() == "run/train_faithscore_online.py":
                    continue
                require((self.source / relative).is_file() and sha(path) == sha(self.source / relative),
                        f"Control implementation differs: {relative}")
                original[relative.as_posix()] = sha(path)
        evaluator = adapt_model_evaluator((self.control / "evaluate_epochs.py").read_text(encoding="utf-8"), self.model_key)
        evaluation_path = self.root / "evaluate_epochs.py"
        if evaluation_path.exists():
            require(evaluation_path.read_text(encoding="utf-8") == evaluator,
                    "Evaluator differs beyond training identity/display adaptation")
        else:
            evaluation_path.write_text(evaluator, encoding="utf-8")
        model_hashes = model_file_hashes(self.profile["model"])
        identity_path = self.control / "base_identity.json"
        identity_status = "same_control_path_fingerprinted_now_no_historical_weight_hash"
        vision_hashes = None
        if identity_path.is_file():
            identity = read(identity_path)
            require(identity["matched_existing_baseline"] is True
                    and identity.get("path", identity.get("model")) == self.profile["model"],
                    "Control model identity differs")
            if "verified_sha256" in identity:
                require(all(model_hashes.get(name) == value for name, value in identity["verified_sha256"].items()),
                        "Model files differ from the control's verified baseline")
                identity_status = "matched_control_historical_model_hashes"
        if self.profile["family"] == "llava15":
            # The unchanged mvpg_run.llava_inference loader explicitly replaces
            # stale config paths with this sibling local CLIP directory.
            vision = Path(self.profile["model"]).parent / "clip-vit-large-patch14-336"
            require(vision.is_dir(), "LLaVA local frozen vision tower is missing")
            vision_hashes = {"path": str(vision), "files": model_file_hashes(vision)}
        if self.profile["family"] == "qwen25_vl":
            probe = read(self.control / "backend_probe.json")
            require(probe["status"] == "passed"
                    and probe["backend_sha256"] == sha(self.source / "mvpg_run/claim_feedback/qwen_backend.py"),
                    "Qwen native backend differs from the validated control")
        detector_files = {}
        for folder in ("qwen35-shroom-4b", "spancalib-tagger", "xlm-roberta-large", "siglip-base-patch16-224"):
            detector_files[folder] = model_file_hashes(Path(common.SPAN_ROOT) / folder,
                require_weights=folder in {"qwen35-shroom-4b", "spancalib-tagger"})
        require(Path(self.profile["python"]).is_file() and Path(common.SPAN_PYTHON).is_file(), "Runtime environment missing")
        require(Path(sys.executable).resolve() == Path(self.profile["python"]).resolve(),
                "Supervisor must use the model's original Python environment for its evaluator")
        protocol = {"schema": "mvpg_spancalib_dual_model_ablation_v1", "model_key": self.model_key,
            "profile": self.profile, "control_root": str(self.control),
            "control_plan_sha256": sha(self.control / "train/plan.json"), "input_sha256": sha(common.DATA),
            "initial_checkpoint": initial, "target_attempts": common.TARGET_ATTEMPTS, "epochs": 2,
            "pilot_attempts": common.PILOT_ATTEMPTS, "generation_policy": "current_student_online",
            "feedback_policy": "released_spancalib_dual_with_strict_source_spans_and_abstentions",
            "single_valid_answer_single_adamw_step": True, "common_arguments": self.base_command,
            "original_source_sha256": original,
            "changed_source_sha256": {name: sha(self.source / name) for name in (
                "run/train_faithscore_online.py", "mvpg_run/claim_feedback/spancalib_online.py",
                "mvpg_run/claim_feedback/spancalib_verifier.py")},
            "detector_files_sha256": detector_files, "model_files_sha256": model_hashes,
            "model_identity_status": identity_status, "vision_identity": vision_hashes,
            "supervisor_sha256": sha(Path(__file__)), "common_supervisor_sha256": sha(Path(common.__file__)),
            "evaluator_sha256": sha(evaluation_path), "control_evaluator_sha256": sha(self.control / "evaluate_epochs.py"),
            "evaluator_changes": "SpanCalib training identity guard, report title and schema only; all benchmark code unchanged"}
        path = self.root / "experiment_protocol.json"
        if path.exists():
            require(read(path) == protocol, "Sealed experiment changed; refusing to resume")
        else:
            dump(path, protocol)

    def validate_plan(self, directory, attempts):
        from mvpg_run.claim_feedback.online_training import _digest
        manifest, plan = read(directory / "manifest.json"), read(directory / "plan.json")
        require(manifest["plan_sha256"] == _digest(plan), "Training plan hash changed")
        control = read(self.control / "train/plan.json")
        ignored = {"image_root", "target_attempts"}
        require({k: v for k, v in plan["settings"].items() if k not in ignored}
                == {k: v for k, v in control["settings"].items() if k not in ignored},
                "Optimization/generation settings differ from the matched control")
        config = plan["config"]
        require(config["model_name"] == self.profile["model"]
                and config.get("student_family", "llava15") == self.profile["family"]
                and config["verifier_execution"] == common.SPAN_EXECUTION
                and config["span_feedback"]["model_root"] == common.SPAN_ROOT
                and config["span_feedback"]["detector"]["name"] == "released_spancalib_union_calibrated_strict_v1",
                "Wrong student or frozen SpanCalib feedback")
        if self.profile["family"] == "qwen25_vl":
            require(config["qwen_processor"] == control["config"]["qwen_processor"], "Qwen native preprocessing changed")
        require(plan["image_count"] == 5000 and plan["settings"]["target_attempts"] == attempts
                and plan["routing_windows"]["start_attempt"] == 0
                and plan["routing_windows"]["window_size"] == 100,
                "Image budget or routing windows changed")
        return manifest

    def train(self, pilot):
        phase, attempts = ("pilot", common.PILOT_ATTEMPTS) if pilot else ("train", common.TARGET_ATTEMPTS)
        directory = self.root / phase
        completed = (directory / "manifest.json").exists() and read(directory / "manifest.json").get("status") == "completed"
        if not completed:
            self.child(phase, [self.profile["python"], "-u", "run/train_faithscore_online.py", *self.base_command,
                "--input", str(common.DATA), "--expected-images", "5000", "--output-dir", str(directory),
                "--init-checkpoint", str(self.initial), "--max-attempts", str(attempts)],
                initialized_directory=directory)
        self.validate_initialization(directory)
        manifest = self.validate_plan(directory, attempts)
        require(manifest["status"] == "completed" and manifest["counts"]["attempted"] == attempts,
                "Training did not finish its configured image-attempt budget")
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--model-key", choices=tuple(PROFILES), required=True)
    args = parser.parse_args()
    ModelSpanCalibExperiment(args.root, args.control, args.model_key).run()


if __name__ == "__main__":
    main()
