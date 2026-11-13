"""Run a sealed 7B frozen-rollout ablation, with a separate pilot and epoch evaluation.

The online control's training implementation and evaluator are copied unchanged.
Only the three offline preparation/replay entry points are added to its snapshot.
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
VERIFIER = "/root/autodl-tmp/cache/llava-v1.5-13b"
DATA = Path("/root/autodl-tmp/data/coco_faithscore_train5000_20261104/images.jsonl")
ENV_FILE = "/root/MVPG/.env"
INPUT_SHA = "1a0b8a4bb4022daf11828d90a405ffda75a1df1f2f7976cfc6c9c927ce25b50f"
INITIAL_SHA = "5000088e235c361fa871975f2adfcae8b7fe1cf20f05ed07dc070ae3ded8e464"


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


class OfflineExperiment:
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
        self.base_command = ["--model-name", MODEL, "--verifier-model", VERIFIER,
            "--verifier-max-new-tokens", "64", "--env-file", ENV_FILE,
            "--decomposer-model", "deepseek-flash", "--canonicalize-uncertainty",
            "--precision", "bf16", "--budget-unit", "attempts", "--seed", "42",
            "--max-new-tokens", "256", "--temperature", "0.7", "--top-p", "0.9",
            "--lr", "0.002", "--max-update-norm", "0.01", "--optimizer", "adamw",
            "--optimizer-beta1", "0.9", "--optimizer-beta2", "0.999", "--optimizer-eps", "1e-8",
            "--lora-rank", "16", "--lora-alpha", "32", "--weight-decay", "0.0",
            "--tensorboard", "--audit-loss-change", "--resume", "auto",
            "--positive-objective", "nll", "--alpha", "1.0", "--beta", "1.0",
            "--feedback-routing", "split_nll_kl", "--retention-kl-coefficient", "0.1",
            "--retention-objective", "reference_kl", "--checkpoint-every", "1000",
            "--checkpoint-every-attempts", "1000", "--routing-window-size", "100",
            "--log-every", "100", "--rollout-batch-size", "4",
            "--decomposition-batch-size", "1", "--batch-update-schedule", "per_sample_routed",
            "--verifier-batch-size", "4"]

    def status(self, stage, **extra):
        dump(self.root / "job_status.json", {"schema": "mvpg_offline_frozen_ablation_v1",
            "stage": stage, "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat(),
            "fresh_rollout_images": 5000, "target_fixed_example_presentations": 10000,
            "epochs": 2, **extra})

    def seal(self):
        from mvpg_run.claim_feedback.online_training import _initial_checkpoint
        require(sha(DATA) == INPUT_SHA, "The 5000-image input differs from the online control")
        initial = _initial_checkpoint(self.initial)
        require(initial["state_sha256"] == INITIAL_SHA, "Expected the same zero-update online-control adapter")
        control_plan = read(self.control / "train/plan.json")
        require(control_plan["settings"]["initial_checkpoint"] == initial,
                "Offline initialization is not identical to the online control")
        original = {}
        for folder in ("mvpg_run", "run", "utils", "base_operations", "llava", "eval_llava_rlhf_coco"):
            for path in sorted((self.control / "source" / folder).rglob("*.py")):
                relative = path.relative_to(self.control / "source")
                require((self.source / relative).is_file() and sha(path) == sha(self.source / relative),
                        f"An original source file differs: {relative}")
                original[str(relative)] = sha(path)
        require(sha(self.root / "evaluate_epochs.py") == sha(self.control / "evaluate_epochs.py"),
                "Epoch evaluator must be the unchanged online-control evaluator")
        identity = read(self.control / "base_identity.json")
        require(identity["matched_existing_baseline"] is True and identity["model"] == MODEL,
                "Missing original-base identity")
        # CPU-only identity verification; does not reserve a CUDA context.
        for relative, checksum in identity["files_sha256"].items():
            kind, suffix = relative.split("/", 1)
            directory = identity["model"] if kind == "base_model" else identity["vision_model"]
            require(sha(Path(directory) / suffix) == checksum, "Original base or vision weights changed")
        protocol = {"schema": "mvpg_offline_frozen_ablation_v1", "control_root": str(self.control),
            "control_plan_sha256": sha(self.control / "train/plan.json"), "input_sha256": sha(DATA),
            "initial_checkpoint": initial, "fresh_rollouts": 5000, "student_presentations": 10000,
            "epochs": 2, "pilot_images": 24, "pilot_presentations": 48,
            "generation_policy": "original_frozen_base_without_lora",
            "feedback_policy": "once_then_immutable_replay_including_skips",
            "single_valid_answer_single_adamw_step": True,
            "common_arguments": self.base_command, "original_source_sha256": original,
            "new_source_sha256": {str(p.relative_to(self.source)): sha(p) for p in (
                self.source / "run/prepare_faithscore_offline.py",
                self.source / "run/train_faithscore_offline.py",
                self.source / "mvpg_run/claim_feedback/offline_feedback.py")},
            "supervisor_sha256": sha(Path(__file__)),
            "evaluator_sha256": sha(self.root / "evaluate_epochs.py"),
            "base_identity_sha256": sha(self.control / "base_identity.json")}
        path = self.root / "experiment_protocol.json"
        if path.exists():
            require(read(path) == protocol, "Sealed experiment changed; refusing to resume")
        else:
            dump(path, protocol)
        raw = DATA.read_text(encoding="utf-8").splitlines()
        pilot_text = "\n".join(raw[:24]) + "\n"
        pilot_input = self.root / "pilot_images.jsonl"
        if pilot_input.exists():
            require(pilot_input.read_text(encoding="utf-8") == pilot_text, "Pilot input changed")
        else:
            pilot_input.write_text(pilot_text, encoding="utf-8")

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

    def wait_parallel_gate(self):
        """Let the last serial sweep node launch before adding another GPU resident."""
        path = self.control / "checkpoint_evaluation_20261113/status.json"
        while True:
            sweep = read(path)
            if sweep.get("stage") == "completed":
                break
            require(sweep.get("stage") != "failed", "Current checkpoint sweep failed; inspect before starting the ablation")
            # The final newly evaluated node is 9000; 10000 is reused from its sealed evaluation.
            if sweep.get("image_attempts") == 9000 and sweep.get("child_pid"):
                if Path(f"/proc/{sweep['child_pid']}").is_dir():
                    break
            require(Path(f"/proc/{sweep['pid']}").is_dir(), "Checkpoint sweep supervisor exited without completion")
            self.status("waiting_for_last_sweep_node", reason="prevent the serial sweep's GPU-idle gate from blocking")
            time.sleep(15)
        while True:
            memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                              "--format=csv,noheader,nounits"], text=True)
            free = int(memory.strip().splitlines()[0])
            if free >= 50 * 1024:
                dump(self.root / "parallel_start_receipt.json", {"free_mib": free,
                    "sweep_stage": sweep.get("stage"), "sweep_image_attempts": sweep.get("image_attempts"),
                    "sweep_child_pid": sweep.get("child_pid"), "memory_gate_mib": 50 * 1024})
                return
            self.status("waiting_for_memory", free_mib=free, required_free_mib=50 * 1024)
            time.sleep(15)

    def collect(self, pilot):
        phase = "pilot_corpus" if pilot else "corpus"
        count = 24 if pilot else 5000
        source_input = self.root / "pilot_images.jsonl" if pilot else DATA
        path = self.root / phase
        if (path / "manifest.json").exists() and read(path / "manifest.json").get("status") == "completed":
            from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus
            FrozenCorpus(path, source_input, expected_images=count).assert_integrity()
        else:
            self.child(phase, [PYTHON, "-u", "run/prepare_faithscore_offline.py", *self.base_command,
                "--input", str(source_input), "--expected-images", str(count), "--output-dir", str(path)])
        manifest = read(path / "manifest.json")
        require(manifest["status"] == "completed", "Frozen corpus was not completed")
        require(manifest["feedback_protocol"] == read(self.control / "train/plan.json")["feedback"],
                "Frozen corpus feedback protocol differs from the online control")

    def train(self, pilot):
        phase = "pilot_train" if pilot else "train"
        path = self.root / phase
        count, attempts = (24, 48) if pilot else (5000, 10000)
        source_input = self.root / "pilot_images.jsonl" if pilot else DATA
        corpus = self.root / ("pilot_corpus" if pilot else "corpus")
        completed = (path / "manifest.json").exists() and read(path / "manifest.json").get("status") == "completed"
        if not completed:
            command = [PYTHON, "-u", "run/train_faithscore_offline.py", *self.base_command,
                "--input", str(source_input), "--expected-images", str(count), "--corpus", str(corpus),
                "--output-dir", str(path), "--init-checkpoint", str(self.initial),
                "--max-attempts", str(attempts)]
            self.child(phase, command, initialized_directory=path)
        self.validate_initialization(path)
        manifest, plan = read(path / "manifest.json"), read(path / "plan.json")
        from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus
        frozen = FrozenCorpus(corpus, source_input, expected_images=count)
        require(frozen.provenance == plan["config"]["offline_feedback"],
                "Completed training is bound to a different frozen corpus")
        frozen.assert_integrity()
        control = read(self.control / "train/plan.json")
        ignored = {"image_root", "target_attempts"}
        require({k: v for k, v in plan["settings"].items() if k not in ignored}
                == {k: v for k, v in control["settings"].items() if k not in ignored},
                "Offline optimization/generation settings differ from the online control")
        require(manifest["status"] == "completed" and manifest["counts"]["attempted"] == attempts,
                "Offline training did not finish the presentation budget")
        require(plan["config"]["data_source"] == "offline_frozen_base"
                and plan["config"]["offline_feedback"]["fresh_rollouts_during_student_training"] == 0,
                "Offline training must not generate new responses")
        return manifest

    def validate_initialization(self, directory):
        from mvpg_run.claim_feedback.online_training import _initial_checkpoint
        import torch
        original = _initial_checkpoint(self.initial)
        current = _initial_checkpoint(directory / "checkpoint-000000")
        plan = read(directory / "plan.json")
        require(plan["settings"]["initial_checkpoint"] == original and not plan.get("continuation"),
                "Student was not initialized from the online-control zero adapter")
        config_before = read(self.initial / "adapter_config.json")
        config_after = read(directory / "checkpoint-000000/adapter_config.json")
        for config in (config_before, config_after):
            config["target_modules"] = sorted(config["target_modules"])
        require(config_before == config_after, "Student initial adapter configuration changed")
        name = "adapter_model.bin"
        before = torch.load(self.initial / name, map_location="cpu", weights_only=True)
        after = torch.load(directory / "checkpoint-000000" / name, map_location="cpu", weights_only=True)
        require(before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before),
                "Initial student tensors differ from the online control")
        dump(directory.with_name(directory.name + ".initialization.json"), {
            "zero_update_initialization": True, "exact_equal_tensors": len(before),
            "initial_state_sha256": original["state_sha256"], "student_state_sha256": current["state_sha256"]})

    def validate_pilot(self, manifest):
        rows = [json.loads(line) for line in (self.root / "pilot_train/steps.jsonl").read_text().splitlines()]
        accepted = [row for row in rows if not row["skipped"]]
        correction = [row for row in accepted if row["update_branch"] == "correction"]
        retention = [row for row in accepted if row["update_branch"] == "retention"]
        require(len(rows) == 48 and correction and retention, "Pilot must exercise correction and pure KL on two cached passes")
        require(manifest["counts"]["optimizer_steps"] == len(accepted)
                and [row["routed_optimizer_step"] for row in accepted] == list(range(1, len(accepted) + 1)),
                "Expected one AdamW update per valid answer")
        for row in correction:
            require(row["positive_objective"] == "nll" and row["actual_correction_sign_ok"] is True
                    and (row.get("actual_positive_dot") is None or row["actual_positive_dot"] <= 0),
                    "Correction failed its sample-local direction guard")
        for row in retention:
            require(row["positive_objective"] == "reference_kl" and row["negative_loss"] is None
                    and row["positive_guard_satisfied"] is True and row["actual_positive_dot"] <= 0
                    and row["actual_update_norm"] <= 0.001000001
                    and row.get("projection_applied") is False and "kl_nll_dot_before" not in row,
                    "Retention must be independent pure reference KL")
            require(math.isclose(row["positive_loss"], 0.1 * row["positive_reference_kl"], rel_tol=1e-5, abs_tol=1e-10),
                    "KL coefficient differs")
        for row in accepted:
            for key in ("positive_loss", "negative_loss", "actual_update_norm"):
                value = row.get(key)
                require(value is None or math.isfinite(value), "Non-finite pilot loss/update")
        require(sha(Path(manifest["final_checkpoint"]) / "adapter_model.bin") != sha(self.initial / "adapter_model.bin"),
                "Pilot did not change the adapter")
        dump(self.root / "pilot_summary.json", {"passed": True, "fixed_images": 24, "presentations": 48,
            "counts": manifest["counts"], "routing_counts": manifest["routing_counts"],
            "correction_steps": len(correction), "pure_kl_steps": len(retention),
            "training_peak_allocated_gib": max(row.get("gpu_peak_allocated_bytes", 0) for row in rows) / 2**30,
            "corpus_gpu_memory_peaks": read(self.root / "pilot_corpus/manifest.json")["gpu_memory_peaks"],
            "formal_uses_pilot_updated_adapter": False})

    def evaluate(self):
        self.status("training_completed")
        os.environ.clear()
        os.environ.update(self.env)
        spec = importlib.util.spec_from_file_location("offline_epoch_evaluator", self.root / "evaluate_epochs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        evaluation = module.EpochEvaluation(self.root, self.root / "epoch_evaluation", self.source)
        # No CUDA model remains resident after the training subprocess exits.
        evaluation.run()
        aggregate = read(self.root / "epoch_evaluation/epoch_results.json")
        require(aggregate["status"] == "completed" and len(aggregate["epochs"]) == 2,
                "Both offline epochs must finish the unchanged evaluation protocol")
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
                self.child("cpu_tests", [PYTHON, "-m", "pytest", "-q",
                    "tests/test_offline_corpus_preparation.py", "tests/test_offline_faithscore_training.py"])
                self.wait_parallel_gate()
                self.collect(True)
                pilot = self.train(True)
                self.validate_pilot(pilot)
                self.collect(False)
                self.train(False)
                self.evaluate()
            except BaseException as exc:
                # The message contains only local validation text; never log API exception strings here.
                previous = read(self.root / "job_status.json")
                self.status("failed", failed_stage=previous["stage"], error_type=type(exc).__name__,
                            error=str(exc) if isinstance(exc, RuntimeError) else "Inspect the phase log")
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    args = parser.parse_args()
    OfflineExperiment(args.root, args.control_root).run()


if __name__ == "__main__":
    main()
