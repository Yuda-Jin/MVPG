"""Pilot, train and evaluate an isolated SpanCalib dual-feedback substitution.

The frozen online-control snapshot supplies all optimization and benchmark code.
Only the feedback adapter, trainer entry point and evaluator identity guard differ.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

PYTHON = "/root/miniconda3/envs/mvpg/bin/python"
MODEL = "/root/autodl-tmp/cache/llava-v1.5-7b"
SPAN_ROOT = "/root/autodl-tmp/cache/visual-verifiers"
SPAN_PYTHON = "/root/autodl-tmp/envs/spancalib/bin/python"
SPAN_EXECUTION = "independent_local_spancalib_dual_worker_v1"
DATA = Path("/root/autodl-tmp/data/coco_faithscore_train5000_20261104/images.jsonl")
INPUT_SHA = "1a0b8a4bb4022daf11828d90a405ffda75a1df1f2f7976cfc6c9c927ce25b50f"
INITIAL_SHA = "5000088e235c361fa871975f2adfcae8b7fe1cf20f05ed07dc070ae3ded8e464"
PILOT_ATTEMPTS = 24
TARGET_ATTEMPTS = 10_000


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def adapt_evaluator(original):
    """Replace only training identity and display text; leave all scoring unchanged."""
    before = ('and plan["config"]["verifier_model"] == str(VERIFIER)\n'
              '                and plan["config"].get("verifier_execution") is None')
    after = ('and plan["config"].get("verifier_execution") == "' + SPAN_EXECUTION + '"\n'
             '                and plan["config"]["span_feedback"]["model_root"] == "' + SPAN_ROOT + '"\n'
             '                and plan["config"]["span_feedback"]["detector"]["name"]\n'
             '                    == "released_spancalib_union_calibrated_strict_v1"')
    replacements = [(before, after),
        ("Expected LLaVA-7B per-sample pure KL with an independent frozen LLaVA-13B verifier",
         "Expected LLaVA-7B per-sample pure KL with the frozen SpanCalib dual worker"),
        ("LLaVA-7B 逐样本纯 KL 两轮独立评估表", "LLaVA-7B SpanCalib 双路两轮独立评估表"),
        ("mvpg_per_sample_purekl_llava7b_epoch_evaluation_v1", "mvpg_spancalib_dual_llava7b_epoch_evaluation_v1")]
    for old, new in replacements:
        require(original.count(old) == 1, "Control evaluator identity/display text changed")
        original = original.replace(old, new)
    return original


class SpanCalibExperiment:
    def __init__(self, root, control):
        self.root, self.control = root.resolve(), control.resolve()
        self.source = self.root / "source"
        self.initial = self.control / "pilot/checkpoint-000000"
        self.env = {key: value for key, value in os.environ.items()
            if not key.startswith(("OPENAI_", "DEEPSEEK_", "JUDGE_"))
            and key not in {"GPT_MODEL", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                           "http_proxy", "https_proxy", "all_proxy"}}
        self.env.update(PYTHONPATH=str(self.source), OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
            TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        self.base_command = ["--model-name", MODEL, "--spancalib-model-root", SPAN_ROOT,
            "--spancalib-python", SPAN_PYTHON, "--precision", "bf16",
            "--budget-unit", "attempts", "--seed", "42", "--max-new-tokens", "256",
            "--temperature", "0.7", "--top-p", "0.9", "--lr", "0.002",
            "--max-update-norm", "0.01", "--optimizer", "adamw",
            "--optimizer-beta1", "0.9", "--optimizer-beta2", "0.999", "--optimizer-eps", "1e-8",
            "--lora-rank", "16", "--lora-alpha", "32", "--weight-decay", "0.0",
            "--tensorboard", "--audit-loss-change", "--resume", "auto",
            "--positive-objective", "nll", "--alpha", "1.0", "--beta", "1.0",
            "--feedback-routing", "split_nll_kl", "--retention-kl-coefficient", "0.1",
            "--retention-objective", "reference_kl", "--checkpoint-every", "1000",
            "--checkpoint-every-attempts", "1000", "--routing-window-size", "100",
            "--log-every", "100", "--rollout-batch-size", "4",
            "--decomposition-batch-size", "1", "--batch-update-schedule", "per_sample_routed",
            "--verifier-batch-size", "1"]

    def status(self, stage, **extra):
        dump(self.root / "job_status.json", {"schema": "mvpg_spancalib_dual_ablation_v1",
            "stage": stage, "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat(),
            "target_attempts": TARGET_ATTEMPTS, "epochs": 2, **extra})

    def seal(self):
        from mvpg_run.claim_feedback.online_training import _initial_checkpoint
        require(sha(DATA) == INPUT_SHA, "The 5000-image input differs from the online control")
        initial = _initial_checkpoint(self.initial)
        require(initial["state_sha256"] == INITIAL_SHA, "Expected the control's zero-update adapter")
        require(read(self.control / "train/plan.json")["settings"]["initial_checkpoint"] == initial,
                "Student initialization differs from the online control")
        original = {}
        for folder in ("mvpg_run", "run", "utils", "base_operations", "llava", "eval_llava_rlhf_coco"):
            for path in sorted((self.control / "source" / folder).rglob("*.py")):
                relative = path.relative_to(self.control / "source")
                if relative.as_posix() == "run/train_faithscore_online.py":
                    continue
                require((self.source / relative).is_file() and sha(path) == sha(self.source / relative),
                        f"Control implementation differs: {relative}")
                original[relative.as_posix()] = sha(path)
        evaluator = adapt_evaluator((self.control / "evaluate_epochs.py").read_text(encoding="utf-8"))
        evaluation_path = self.root / "evaluate_epochs.py"
        if evaluation_path.exists():
            require(evaluation_path.read_text(encoding="utf-8") == evaluator,
                    "Evaluator differs beyond the permitted training identity/display changes")
        else:
            evaluation_path.write_text(evaluator, encoding="utf-8")
        identity = read(self.control / "base_identity.json")
        require(identity["matched_existing_baseline"] is True and identity["model"] == MODEL,
                "Missing original base identity")
        for relative, checksum in identity["files_sha256"].items():
            kind, suffix = relative.split("/", 1)
            directory = identity["model"] if kind == "base_model" else identity["vision_model"]
            require(sha(Path(directory) / suffix) == checksum, "Base or vision weights changed")
        detector_files = {}
        for folder in ("qwen35-shroom-4b", "spancalib-tagger", "xlm-roberta-large", "siglip-base-patch16-224"):
            directory = Path(SPAN_ROOT) / folder
            require(directory.is_dir(), f"Missing frozen detector component: {folder}")
            weights = [p for p in directory.iterdir() if p.suffix in {".safetensors", ".bin", ".pt"}]
            # The tagger checkpoint contains both encoder weights. Its encoder
            # directories only supply configurations/tokenizers/processors.
            if folder in {"qwen35-shroom-4b", "spancalib-tagger"}:
                require(weights, f"Missing detector weights: {folder}")
            else:
                require((directory / "config.json").is_file(), f"Missing encoder config: {folder}")
            for path in sorted(directory.iterdir()):
                if path.is_file() and (path.suffix in {".safetensors", ".bin", ".pt", ".json", ".model"}):
                    detector_files[str(path.relative_to(SPAN_ROOT))] = sha(path)
        require(Path(PYTHON).is_file() and Path(SPAN_PYTHON).is_file(), "Runtime environment missing")
        protocol = {"schema": "mvpg_spancalib_dual_ablation_v1", "control_root": str(self.control),
            "control_plan_sha256": sha(self.control / "train/plan.json"), "input_sha256": sha(DATA),
            "initial_checkpoint": initial, "target_attempts": TARGET_ATTEMPTS, "epochs": 2,
            "pilot_attempts": PILOT_ATTEMPTS, "generation_policy": "current_student_online",
            "feedback_policy": "released_spancalib_dual_with_strict_source_spans_and_abstentions",
            "single_valid_answer_single_adamw_step": True, "common_arguments": self.base_command,
            "original_source_sha256": original,
            "changed_source_sha256": {name: sha(self.source / name) for name in (
                "run/train_faithscore_online.py", "mvpg_run/claim_feedback/spancalib_online.py")},
            "detector_files_sha256": detector_files,
            "supervisor_sha256": sha(Path(__file__)), "evaluator_sha256": sha(evaluation_path),
            "control_evaluator_sha256": sha(self.control / "evaluate_epochs.py"),
            "evaluator_changes": "training verifier identity guard, report title and schema only; benchmark code unchanged",
            "base_identity_sha256": sha(self.control / "base_identity.json")}
        path = self.root / "experiment_protocol.json"
        if path.exists():
            require(read(path) == protocol, "Sealed experiment changed; refusing to resume")
        else:
            dump(path, protocol)

    def child(self, stage, command, *, initialized_directory=None):
        log_path = self.root / f"{stage}.log"
        with log_path.open("ab") as log:
            child = subprocess.Popen(command, cwd=self.source, env=self.env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            self.status(stage, child_pid=child.pid, log=str(log_path))
            checked = initialized_directory is None
            try:
                while child.poll() is None:
                    if not checked and (initialized_directory / "checkpoint-000000/online_state.json").is_file():
                        self.validate_initialization(initialized_directory)
                        checked = True
                    time.sleep(2)
                require(child.returncode == 0, f"{stage} exited with code {child.returncode}; inspect {log_path.name}")
                if not checked:
                    self.validate_initialization(initialized_directory)
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=10)
                raise

    def wait_for_gpu(self):
        while True:
            result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True)
            if not result.stdout.strip():
                return
            self.status("waiting_for_gpu")
            time.sleep(15)

    def validate_initialization(self, directory):
        from mvpg_run.claim_feedback.online_training import _initial_checkpoint
        import torch
        original = _initial_checkpoint(self.initial)
        current = _initial_checkpoint(directory / "checkpoint-000000")
        plan = read(directory / "plan.json")
        require(plan["settings"]["initial_checkpoint"] == original and not plan.get("continuation"),
                "Student did not start from the online-control zero adapter")
        configs = [read(path / "adapter_config.json") for path in (self.initial, directory / "checkpoint-000000")]
        for config in configs:
            config["target_modules"] = sorted(config["target_modules"])
        require(configs[0] == configs[1], "Initial adapter configuration changed")
        before = torch.load(self.initial / "adapter_model.bin", map_location="cpu", weights_only=True)
        after = torch.load(directory / "checkpoint-000000/adapter_model.bin", map_location="cpu", weights_only=True)
        require(before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before),
                "Initial student tensors differ from the control")
        dump(directory.with_name(directory.name + ".initialization.json"), {
            "zero_update_initialization": True, "exact_equal_tensors": len(before),
            "initial_state_sha256": original["state_sha256"], "student_state_sha256": current["state_sha256"]})

    def validate_plan(self, directory, attempts):
        from mvpg_run.claim_feedback.online_training import _digest
        manifest, plan = read(directory / "manifest.json"), read(directory / "plan.json")
        require(manifest["plan_sha256"] == _digest(plan), "Training plan hash changed")
        control = read(self.control / "train/plan.json")
        ignored = {"image_root", "target_attempts"}
        require({k: v for k, v in plan["settings"].items() if k not in ignored}
                == {k: v for k, v in control["settings"].items() if k not in ignored},
                "Optimization/generation settings differ from the control")
        config = plan["config"]
        require(config["model_name"] == MODEL and config.get("student_family", "llava15") == "llava15"
                and config["verifier_execution"] == SPAN_EXECUTION
                and config["span_feedback"]["model_root"] == SPAN_ROOT
                and config["span_feedback"]["detector"]["name"] == "released_spancalib_union_calibrated_strict_v1",
                "Wrong student or frozen SpanCalib dual feedback")
        require(plan["image_count"] == 5000 and plan["settings"]["target_attempts"] == attempts
                and plan["routing_windows"]["start_attempt"] == 0
                and plan["routing_windows"]["window_size"] == 100,
                "Image budget or routing windows changed")
        return manifest

    def train(self, pilot):
        phase, attempts = ("pilot", PILOT_ATTEMPTS) if pilot else ("train", TARGET_ATTEMPTS)
        directory = self.root / phase
        completed = (directory / "manifest.json").exists() and read(directory / "manifest.json").get("status") == "completed"
        if not completed:
            self.child(phase, [PYTHON, "-u", "run/train_faithscore_online.py", *self.base_command,
                "--input", str(DATA), "--expected-images", "5000", "--output-dir", str(directory),
                "--init-checkpoint", str(self.initial), "--max-attempts", str(attempts)],
                initialized_directory=directory)
        self.validate_initialization(directory)
        manifest = self.validate_plan(directory, attempts)
        require(manifest["status"] == "completed" and manifest["counts"]["attempted"] == attempts,
                "Training did not finish the configured image-attempt budget")
        return manifest

    def validate_pilot(self, manifest):
        rows = [json.loads(line) for line in (self.root / "pilot/steps.jsonl").read_text().splitlines()]
        accepted = [row for row in rows if not row["skipped"]]
        corrections = [row for row in accepted if row["update_branch"] == "correction"]
        retention = [row for row in accepted if row["update_branch"] == "retention"]
        require(len(rows) == PILOT_ATTEMPTS and corrections and retention,
                "Pilot must exercise correction and independent pure KL within 24 images")
        require(manifest["counts"]["optimizer_steps"] == manifest["counts"]["updated"] == len(accepted)
                == manifest["routing_counts"]["correction_updates"] + manifest["routing_counts"]["retention_updates"],
                "Pilot failed independent per-answer update accounting")
        require([row["routed_optimizer_step"] for row in accepted] == list(range(1, len(accepted) + 1)),
                "Valid answers were not updated individually in rollout order")
        for row in corrections:
            require(row["positive_objective"] == "nll" and row["actual_correction_sign_ok"] is True
                    and (row.get("actual_positive_dot") is None or row["actual_positive_dot"] <= 0)
                    and row["actual_update_norm"] <= 0.01000001
                    and row.get("negative_loss_after_batch") is not None,
                    "Correction failed sample-local direction, cap or batch-end audit")
        for row in retention:
            require(row["positive_objective"] == "reference_kl" and row["negative_loss"] is None
                    and row["positive_guard_satisfied"] is True and row["actual_positive_dot"] <= 0
                    and row["actual_update_norm"] <= 0.001000001
                    and row.get("projection_applied") is False and "kl_nll_dot_before" not in row,
                    "Retention must be independent pure reference KL")
            require(math.isclose(row["positive_loss"], .1 * row["positive_reference_kl"], rel_tol=1e-5, abs_tol=1e-10),
                    "KL coefficient differs")
        for row in accepted:
            for key in ("positive_loss", "negative_loss", "actual_update_norm"):
                value = row.get(key)
                require(value is None or math.isfinite(value), "Non-finite pilot loss/update")
        final = Path(manifest["final_checkpoint"])
        require((final / "optimizer_state.pt").is_file(), "Pilot lacks resumable optimizer state")
        require(sha(final / "adapter_model.bin") != sha(self.initial / "adapter_model.bin"),
                "Pilot did not change the adapter")
        dump(self.root / "pilot_summary.json", {"passed": True, "attempts": PILOT_ATTEMPTS,
            "counts": manifest["counts"], "routing_counts": manifest["routing_counts"],
            "correction_steps": len(corrections), "pure_kl_steps": len(retention),
            "training_process_peak_allocated_gib": max(row.get("gpu_peak_allocated_bytes", 0) for row in rows) / 2**30,
            "verifier_in_separate_process": True, "formal_uses_pilot_updated_adapter": False})

    def evaluate(self):
        self.status("training_completed")
        os.environ.clear()
        os.environ.update(self.env)
        spec = importlib.util.spec_from_file_location("spancalib_epoch_evaluator", self.root / "evaluate_epochs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        evaluation = module.EpochEvaluation(self.root, self.root / "epoch_evaluation", self.source)
        evaluation.run()
        aggregate = read(self.root / "epoch_evaluation/epoch_results.json")
        require(aggregate["status"] == "completed" and len(aggregate["epochs"]) == 2
                and [row["image_attempts"] for row in aggregate["epochs"]] == [5000, 10000]
                and all(row["status"] == "completed" and row["stages_completed"] == 11 for row in aggregate["epochs"]),
                "Both exact epoch checkpoints must finish all benchmark stages")
        self.status("completed", evaluations=str(self.root / "epoch_evaluation/epoch_results.json"))

    def run(self):
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(self.source))
        with (self.root / "job.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.status("validating_protocol")
                self.seal()
                self.wait_for_gpu()
                pilot = self.train(True)
                self.validate_pilot(pilot)
                self.train(False)
                self.evaluate()
            except BaseException as exc:
                previous = read(self.root / "job_status.json")
                self.status("failed", failed_stage=previous["stage"], error_type=type(exc).__name__,
                            error=str(exc) if isinstance(exc, RuntimeError) else "Inspect the phase log")
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    SpanCalibExperiment(args.root, args.control).run()


if __name__ == "__main__":
    main()
