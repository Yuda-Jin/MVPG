"""Continue a sealed 10K main run on Linux, using its original Python environment.

Use the mvpg interpreter for LLaVA and mvpg-qwen-release for Qwen.
Example: python run/continue_main_20k.py all --model llava7b --output-dir /path/to/new_run
The original experiment directory must contain its trusted launch.py, frozen
source tree, protocol, training inputs and checkpoint. Qwen evaluation also
requires the evaluation_recovery_20261112/source snapshot.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace


EXPERIMENTS = Path("/root/autodl-tmp/output/mvpg_routedkl_experiments")
PARENTS = {
    "llava7b": "per_sample_purekl_coco7b_2epoch_20261111",
    "llava13b": "per_sample_purekl_coco13b_2epoch_20261110",
    "qwen25vl7b": "per_sample_purekl_coco_qwen25vl7b_2epoch_20261111",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(root, stage, **info):
    tmp = root / "status.tmp"
    tmp.write_text(json.dumps(dict(stage=stage, time=time.ctime(), **info), indent=2))
    tmp.replace(root / "status.json")


def execute(root, stage, cmd, source, env):
    with (root / f"{stage}.log").open("a") as log:
        proc = subprocess.Popen(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        save(root, stage, pid=proc.pid)
        return proc.wait()


def continue_run(model, action, previous, root):
    launch = SimpleNamespace(**runpy.run_path(str(previous / "launch.py")))
    protocol = read(previous / "experiment_protocol.json")
    require(protocol["command"] == launch.COMMAND, "Use the original model interpreter and launcher")
    require(sha(launch.DATA) == protocol["input_sha256"], "Training input changed")
    latest = read(previous / "train/latest_checkpoint.json")
    parent = previous / "train" / latest["path"]
    require(parent.name.endswith("-attempt-00010000"), "Expected the 10K checkpoint")
    if model == "llava7b":
        require(parent.name == "checkpoint-009043-attempt-00010000", "Unexpected LLaVA-7B parent")
    state = parent / "online_state.json"
    require(sha(state) == latest["state_sha256"] and read(state)["counts"]["attempted"] == 10000,
            "Invalid parent state")

    train = root / "train"
    cmd = launch.COMMAND + ["--output-dir", str(train), "--max-attempts", "20000",
                            "--continue-from", str(parent)]
    record = root / "command.json"
    if record.exists():
        require(read(record) == cmd, "Output directory belongs to another run")
    manifest = train / "manifest.json"
    if not manifest.exists() or read(manifest)["status"] != "completed":
        require(action != "eval", "Finish training before evaluation")
        record.write_text(json.dumps(cmd, indent=2))
        if execute(root, "train", cmd, launch.SOURCE, launch.ENV):
            raise RuntimeError("Training stopped")
    result = read(manifest)
    require(result["status"] == "completed" and result["continuation"]["parent_checkpoint"] == str(parent)
            and result["counts"]["attempted"] == 20000, "Invalid continuation manifest")
    if action == "train":
        save(root, "trained")
        return

    source = launch.SOURCE
    python = launch.OLD_PYTHON if model == "llava7b" else sys.executable
    if model == "qwen25vl7b":
        source = previous / "evaluation_recovery_20261112/source"
    env = dict(launch.ENV, PYTHONPATH=str(source))
    rows, failed = [], []
    for epoch, attempts in ((3, 15000), (4, 20000)):
        checkpoint, = train.glob(f"checkpoint-*-attempt-{attempts:08d}")
        state = read(checkpoint / "online_state.json")
        require(state["counts"]["attempted"] == attempts
                and sha(checkpoint / "adapter_model.bin") == state["files"]["adapter_model.bin"],
                f"Invalid checkpoint at {attempts} attempts")
        dest = root / "epoch_evaluation" / f"epoch_{epoch:02d}"
        cmd = [python, "-u", "run/evaluate_retention.py", "--checkpoint", str(checkpoint),
               "--single-checkpoint", "--output-dir", str(dest), "--data-root", "/root/autodl-tmp/data/eval",
               "--env-file", str(launch.ENVIRONMENT_FILE), "--batch-size", "4",
               "--object-mode", "local", "--no-register"]
        if model == "qwen25vl7b":
            cmd.extend(["--scorer-python", launch.OLD_PYTHON])
        for retry in range(3):
            if execute(root, f"eval_{attempts}", cmd, source, env) == 0:
                break
            if retry < 2:
                time.sleep(30)
        else:
            failed.append(attempts)
            continue
        report = read(dest / "results.json")
        row, = report["checkpoints"]
        require(report["status"] == "completed" and report["judge"]["model"] == "deepseek-flash"
                and report["object_mode"] == "local" and Path(row["checkpoint"]).resolve() == checkpoint
                and len(row["metrics"]) == 11, f"Unexpected evaluation at {attempts} attempts")
        rows.append(dict(epoch=epoch, attempts=attempts, updates=row["step"], **row["metrics"]))
        with (root / "summary.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    save(root, "incomplete" if failed else "completed", failed=failed, completed=len(rows))
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "eval", "all"))
    parser.add_argument("--model", required=True, choices=PARENTS)
    parser.add_argument("--parent-dir", type=Path, help="Override the original experiment directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("The historical launchers require Linux")
    import fcntl

    previous = (args.parent_dir or EXPERIMENTS / PARENTS[args.model]).resolve()
    root = args.output_dir.resolve()
    require(previous != root, "Use a separate continuation directory")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            continue_run(args.model, args.action, previous, root)
        except Exception as exc:
            save(root, "failed", reason=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
