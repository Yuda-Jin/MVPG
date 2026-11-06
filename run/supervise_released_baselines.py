"""Serially evaluate downloaded releases and keep one restartable job status.

Downloads are launched separately and may run concurrently. GPU evaluation is
serial, preserving the existing judge configuration and benchmark protocol.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from run.download_released_baseline import dump
from run.evaluate_checkpoint import env_settings, run_lock
from run.compare_experiments import file_hash
from run.evaluate_released_baseline import MODE, SCHEMA
from run.register_retention_results import PAPER_METRICS, REQUIRED_STAGES, _completed_stages


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def process_alive(pid):
    try:
        if int(pid) <= 0:
            return False
        status = Path(f"/proc/{int(pid)}/status")
        if status.exists() and "State:\tZ" in status.read_text():
            return False
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def gpu_available():
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and not result.stdout.strip()


def validate_methods(methods):
    if (not methods or len(methods) != len(set(methods))
            or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
                   for name in methods)):
        raise ValueError("Unique method names using only letters, numbers, underscores and hyphens are required")


def job_path(root, *parts):
    path = root.joinpath(*parts).resolve()
    if root not in path.parents:
        raise ValueError("Job artifact path escapes the job directory")
    return path


def judge_configuration(env_file):
    # env_settings exposes only allowlisted settings and a key-presence boolean;
    # the API key itself is never returned, hashed or written by this supervisor.
    settings = env_settings(env_file)
    if not settings.get("key_present"):
        raise ValueError("The existing evaluation configuration needs an API key")
    endpoint = settings.get("OPENAI_ENDPOINT") or settings.get("OPENAI_BASE_URL") or None
    if endpoint:
        parsed = urlsplit(endpoint)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Judge endpoint must not contain credentials or URL parameters")
    return {"model": settings.get("GPT_MODEL") or "gpt-4", "endpoint": endpoint,
            "thinking": settings.get("JUDGE_THINKING") or None}


def evaluation_complete(output, manifest, method):
    """Verify the runner's twelve sealed stages, not merely its exit code."""
    try:
        report = json.loads((output / "results.json").read_text())
        protocol = json.loads((output / "details/protocol.json").read_text())
        state = json.loads((output / "details/status.json").read_text())
        release = protocol.get("release")
        stages = state.get("stages")
        return (report.get("schema") == protocol.get("schema") == SCHEMA
                and report.get("evaluation_mode") == protocol.get("evaluation_mode") == MODE
                and report.get("status") == state.get("status") == "completed"
                and "steps" in report and report["steps"] is None
                and isinstance(release, dict) and release.get("method") == method
                and report.get("release") == release
                and report.get("judge") == protocol.get("judge")
                and protocol.get("release_manifest_sha256") == file_hash(manifest)
                and isinstance(stages, dict)
                and set(stages) == {"000000/" + name for name in REQUIRED_STAGES}
                and _completed_stages(stages, 0, output.resolve())
                and isinstance(report.get("metrics"), dict)
                and all(type(report["metrics"].get(key)) in (int, float)
                        and math.isfinite(report["metrics"][key]) for key in PAPER_METRICS))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def source_identity():
    names = ["run/supervise_released_baselines.py", "run/download_released_baseline.py",
             "run/evaluate_released_baseline.py", "run/evaluate_retention.py", "run/evaluate_checkpoint.py",
             "run/register_retention_results.py", "run/summarize_eval_results.py", "run/released_baselines.json",
             "mvpg_run/released_baseline_inference.py", "mvpg_run/llava_inference.py", "mvpg_run/eval_batch.py"]
    paths = [REPO / name for name in names] + sorted((REPO / "eval_llava_rlhf_coco").glob("*.py"))
    return {str(path.relative_to(REPO)): file_hash(path) for path in paths}


def supervise(args):
    validate_methods(args.methods)
    root = args.job_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "job_status.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "schema": "mvpg_released_baselines_job_v1", "started_utc": timestamp(),
        "evaluation_mode": "official_checkpoint_reevaluation_not_retrained",
        "methods": {method: {"status": "waiting_download"} for method in args.methods}}
    if set(state["methods"]) != set(args.methods):
        raise ValueError("Methods differ from the existing job")
    judge = judge_configuration(args.env_file)
    if state.get("judge") is not None and state["judge"] != judge:
        raise ValueError("Judge configuration differs from the existing job; use a new job directory")
    state["judge"] = judge
    identity = source_identity()
    seal = root / "evaluation_sources.json"
    if seal.exists():
        if json.loads(seal.read_text()) != identity:
            raise ValueError("Evaluation source changed after this job was sealed")
    else:
        dump(seal, identity)
    processes = json.loads((root / "download_processes.json").read_text())
    download_pids = {item["method"]: item["pid"] for item in processes}

    def save():
        state.update(updated_utc=timestamp(), owner_pid=os.getpid())
        dump(state_path, state)

    env = dict(os.environ, PYTHONPATH=str(REPO), LLAVA_CLIP_DIR=str(args.clip_dir),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    terminal = {"completed", "evaluation_failed", "download_failed"}
    while True:
        if source_identity() != identity:
            state.update(status="failed", error="Evaluation source changed; inspect before resuming")
            save()
            return 2
        pending = [method for method in args.methods if state["methods"][method]["status"] not in terminal]
        if not pending:
            state.update(status="completed" if all(item["status"] == "completed" for item in state["methods"].values()) else "incomplete",
                         finished_utc=timestamp(), child_pid=None)
            save()
            return 0 if state["status"] == "completed" else 1
        # A restarted supervisor can find an evaluator still loading on CPU;
        # nvidia-smi alone cannot detect it before it creates its CUDA context.
        if state.get("child_pid") and process_alive(state["child_pid"]):
            state.update(status="waiting_for_existing_evaluator")
            save()
            time.sleep(15)
            continue
        ready = []
        for method in pending:
            prepared = job_path(root, "downloads", method)
            if (prepared / "release_manifest.json").is_file():
                ready.append(method)
                continue
            if (prepared / "download_error.json").is_file() or not process_alive(download_pids[method]):
                try:
                    error = json.loads((prepared / "download_error.json").read_text()) if (prepared / "download_error.json").is_file() else {
                        "error": "Download process ended without a verified release manifest"}
                except (OSError, ValueError):
                    error = {"error": "Download failed; its diagnostic JSON could not be read"}
                state["methods"][method].update(status="download_failed", error=error, finished_utc=timestamp())
        if not ready:
            state.update(status="waiting_downloads", child_pid=None)
            save()
            time.sleep(15)
            continue
        if not gpu_available():
            state.update(status="waiting_for_free_gpu", child_pid=None)
            save()
            time.sleep(15)
            continue
        if judge_configuration(args.env_file) != judge:
            state.update(status="failed", error="Judge configuration changed before the next model evaluation")
            save()
            return 2
        method = ready[0]
        output = job_path(root, "evaluation", method)
        manifest = job_path(root, "downloads", method, "release_manifest.json")
        command = [sys.executable, "-u", "run/evaluate_released_baseline.py", "--release-manifest", str(manifest),
                   "--model-base", str(args.model_base), "--data-root", str(args.data_root),
                   "--output-dir", str(output), "--env-file", str(args.env_file), "--batch-size", str(args.batch_size)]
        state["methods"][method].update(status="evaluating", started_utc=timestamp(), output_dir=str(output),
                                         release_manifest=str(manifest), command=command)
        state.update(status="evaluating", current_method=method)
        with (root / f"eval_{method}.log").open("ab") as stream:
            child = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state["child_pid"] = child.pid
            save()
            code = child.wait()
        success = code == 0 and evaluation_complete(output, manifest, method)
        state["methods"][method].update(status="completed" if success else "evaluation_failed", exit_code=code,
                                        finished_utc=timestamp(), results_json=str(output / "results.json"))
        state["child_pid"] = None
        save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--model-base", type=Path, required=True)
    parser.add_argument("--clip-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=REPO / ".env")
    parser.add_argument("--methods", nargs="+", default=["OPA-DPO", "HALVA", "RLAIF-V"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    for name in ("job_dir", "model_base", "clip_dir", "data_root", "env_file"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.batch_size < 1:
        parser.error("Positive batch size is required")
    try:
        validate_methods(args.methods)
    except ValueError as exc:
        parser.error(str(exc))
    args.job_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(args.job_dir):
        try:
            return supervise(args)
        except Exception as exc:
            dump(args.job_dir / "supervisor_error.json", {"status": "failed", "updated_utc": timestamp(),
                                                         "error_type": type(exc).__name__, "error": str(exc)})
            raise


if __name__ == "__main__":
    raise SystemExit(main())
