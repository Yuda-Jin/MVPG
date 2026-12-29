"""Run the archived 2K-interval LLaVA sweep, reusing validated evaluations."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoints(root, out):
    for model in ("7b", "13b"):
        experiment, = root.glob(f"per_sample_purekl_coco{model}_2epoch*")
        for attempts in range(2000, 10001, 2000):
            ckpt, = (experiment / "train").glob(f"checkpoint-*-attempt-{attempts:08d}")
            state = read(ckpt / "online_state.json")
            if state["counts"]["attempted"] != attempts:
                raise ValueError(f"Unexpected inference count in {ckpt}")
            for name in ("adapter_config.json", "adapter_model.bin"):
                if hashlib.sha256((ckpt / name).read_bytes()).hexdigest() != state["files"][name]:
                    raise ValueError(f"Hash mismatch for {ckpt / name}")
            previous = (experiment / "epoch_evaluation/epoch_02" if attempts == 10000
                        else experiment / f"checkpoint_evaluation_20261113/attempt_{attempts:08d}")
            destination = previous if previous.is_dir() else out / f"{model}_{attempts}"
            yield model, attempts, ckpt, destination, experiment / "source"


def verified_result(path, ckpt, model, attempts):
    if not path.is_file():
        return None
    result = read(path)
    if result.get("status") != "completed":
        return None
    row, = result["checkpoints"]
    if (result["judge"]["model"] != "deepseek-flash" or result["object_mode"] != "local"
            or Path(row["checkpoint"]).resolve() != ckpt.resolve()
            or row["attempted"] != attempts or len(row["metrics"]) != 11):
        raise ValueError(f"Checkpoint or evaluation protocol mismatch in {path}")
    return dict(model=model, attempts=attempts, updates=row["step"],
                **row["metrics"], source=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent of the original experiment directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", default="/root/autodl-tmp/data/eval")
    parser.add_argument("--env-file", default="/root/MVPG/.env")
    parser.add_argument("--collect-only", action="store_true", help="Check existing results without starting inference")
    args = parser.parse_args()
    import fcntl

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, missing = [], []
        for model, n, ckpt, dest, src in checkpoints(args.root.resolve(), out):
            result = dest / "results.json"
            row = verified_result(result, ckpt, model, n)
            if row is None and not args.collect_only:
                cmd = [sys.executable, "-u", "run/evaluate_retention.py",
                       "--checkpoint", str(ckpt), "--single-checkpoint", "--output-dir", str(dest),
                       "--data-root", str(Path(args.data_root).resolve()),
                       "--env-file", str(Path(args.env_file).resolve()), "--batch-size", "4",
                       "--object-mode", "local", "--no-register"]
                with (out / f"{model}_{n}.log").open("a") as log:
                    for retry in range(3):
                        if retry:
                            time.sleep(20)
                        proc = subprocess.run(cmd, cwd=src, env=dict(os.environ, PYTHONPATH=str(src),
                                              HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                                              stdout=log, stderr=subprocess.STDOUT)
                        if proc.returncode == 0:
                            row = verified_result(result, ckpt, model, n)
                            if row is not None:
                                break
            if row is None:
                missing.append(f"{model}_{n}")
                continue
            rows.append(row)
            tmp = out / "summary.csv.tmp"
            with tmp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(out / "summary.csv")
        status = dict(stage="incomplete" if missing else "completed", failed=missing, completed=len(rows))
        (out / "status.json").write_text(json.dumps(status, indent=2))
        if missing:
            raise SystemExit("Missing evaluations: " + ", ".join(missing))


if __name__ == "__main__":
    main()
