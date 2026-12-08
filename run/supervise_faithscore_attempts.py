"""Train a fixed number of image-generation attempts, then evaluate its snapshot.

Skipped updates consume the attempt budget. Evaluation uses the final sealed
checkpoint path and its actual update count, never a guessed checkpoint name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run.evaluate_checkpoint import checkpoint_info
from run.supervise_faithscore_experiment import (
    Supervisor, atomic_write, command_option, now, read, require, sha,
)

SCHEMA = "faithscore_attempt_budget_experiment_v1"
STAGE_NAMES = (
    "qa_generate", "qa_review", "qa_score", "mmhal_generate", "mmhal_score",
    "pope_generate", "pope_score", "amber_generate", "amber_score",
    "object_generate", "object_score_local", "object_score_gpt",
)


def validate_config(config):
    require(isinstance(config, dict) and config.get("schema") == SCHEMA,
            "Unsupported attempt-budget experiment schema")
    for name in ("train_command", "eval_command_template"):
        command = config.get(name)
        require(isinstance(command, list) and command and command[0]
                and all(isinstance(item, str) and "\0" not in item for item in command),
                f"{name} must be a nonempty argv array")
    for name in ("target_attempts", "image_count"):
        require(type(config.get(name)) is int and config[name] > 0,
                f"{name} must be a positive integer")
    train = config["train_command"]
    require(command_option(train, "--budget-unit") == "attempts",
            "Training command must use --budget-unit attempts")
    require(command_option(train, "--max-attempts") == str(config["target_attempts"]),
            "Training command and target_attempts differ")
    require(command_option(train, "--resume") == "auto",
            "Resumable experiment training requires --resume auto")
    evaluation = config["eval_command_template"]
    require(command_option(evaluation, "--checkpoint") == "{checkpoint_dir}"
            and "--single-checkpoint" in evaluation,
            "Evaluation must select the sealed {checkpoint_dir} explicitly")
    require(isinstance(config.get("optimizer"), dict), "Missing optimizer settings")
    require(isinstance(config.get("init_checkpoint"), str) and config["init_checkpoint"],
            "Missing initial checkpoint identity")
    return config


def output_path(config, name, repo, fallback):
    key = "train_command" if name == "train" else "eval_command_template"
    value = config.get(name + "_dir") or command_option(config[key], "--output-dir")
    path = Path(value).expanduser() if value else fallback
    return (repo / path).resolve() if not path.is_absolute() else path.resolve()


class AttemptsSupervisor(Supervisor):
    """Reuse single-owner retries, recovery checks and stop handling."""

    def __init__(self, job_dir, config, repo, *, max_restarts=2, poll_seconds=10,
                 stop_grace_seconds=20, resume_stopped=False):
        self.root, self.repo = Path(job_dir).resolve(), Path(repo).resolve()
        self.config = validate_config(config)
        self.max_restarts = max_restarts
        self.poll_seconds, self.stop_grace_seconds = poll_seconds, stop_grace_seconds
        self.resume_stopped = resume_stopped
        self.train_dir = output_path(config, "train", self.repo, self.root / "train")
        self.eval_dir = output_path(config, "eval", self.repo, self.root / "evaluation")
        require(self.train_dir != self.eval_dir, "Training and evaluation directories must differ")
        self.state_path = self.root / "job_status.json"
        self.state = read(self.state_path) if self.state_path.exists() else {
            "schema": "faithscore_attempt_budget_experiment_status_v1", "started_utc": now(),
            "attempts_started": {"train": 0, "eval": 0}}
        require(self.state.get("schema") == "faithscore_attempt_budget_experiment_status_v1"
                and isinstance(self.state.get("attempts_started"), dict),
                "Invalid attempt-budget supervisor journal")
        self.child = None
        self.stop_requested, self.stop_signal = False, None
        self.old_handlers = {}

    def save(self, status=None, stage=None, **extra):
        if status is not None:
            self.state["status"] = status
        if stage is not None:
            self.state["stage"] = stage
        self.progress()
        self.state.update(updated_utc=now(), owner_pid=os.getpid(),
            budget_unit="attempts", target_attempts=self.config["target_attempts"],
            image_count=self.config["image_count"], train_dir=str(self.train_dir),
            eval_dir=str(self.eval_dir), **extra)
        atomic_write(self.state_path, self.state)
        counts = self.state.get("counts", {})
        text = ["# FaithScore 固定推理次数实验", "",
            f"状态：**{self.state.get('status', 'starting')}**；阶段：`{self.state.get('stage', 'starting')}`。", "",
            f"更新时间：{self.state['updated_utc']}（UTC）。", "",
            f"目标：{self.config['target_attempts']} 次图片推理尝试；图像池：{self.config['image_count']} 张。跳过更新也计入预算。", "",
            "| 进度 | 数量 |", "| --- | ---: |",
            f"| 已完成推理尝试 | {counts.get('attempted', 0)} |",
            f"| 实际参数更新 | {counts.get('updated', 0)} |",
            f"| 已跳过更新 | {counts.get('skipped', 0)} |", "",
            "优化器设置：`" + json.dumps(self.config["optimizer"], ensure_ascii=False, sort_keys=True) + "`。", "",
            "推理预算用尽后，校验最后完整检查点，并以其实际更新数启动评测。", ""]
        if self.state.get("final_checkpoint"):
            text += [f"最终检查点：`{self.state['final_checkpoint']}`；实际更新 {self.state['final_update_count']} 次。", ""]
        try:
            relative = (self.eval_dir / "results.md").relative_to(self.root).as_posix()
        except ValueError:
            relative = str(self.eval_dir / "results.md")
        text += [f"[评测汇总]({relative})；训练日志 `train.log`；评测日志 `eval.log`。", ""]
        if self.state.get("error"):
            text += ["最近错误：" + str(self.state["error"]), ""]
        path = self.root / "experiment.md"
        temporary = path.with_name(".experiment.md.tmp")
        temporary.write_text("\n".join(text), encoding="utf-8", newline="\n")
        os.replace(temporary, path)

    def training_complete(self):
        path = self.train_dir / "manifest.json"
        if not path.is_file():
            return False
        manifest = read(path)
        if manifest.get("status") != "completed":
            return False
        counts = manifest.get("counts", {})
        require(set(counts) == {"attempted", "updated", "skipped"}
                and all(type(value) is int and value >= 0 for value in counts.values())
                and counts["attempted"] == counts["updated"] + counts["skipped"],
                "Completed training counters are invalid")
        require(counts["attempted"] == self.config["target_attempts"],
                "Completed training did not reach the exact inference-attempt budget")
        require(manifest.get("budget_unit") == "attempts"
                and manifest.get("target_attempts") == self.config["target_attempts"],
                "Training manifest has another inference-attempt target")
        pointer = read(self.train_dir / "latest_checkpoint.json")
        checkpoint = (self.train_dir / pointer["path"]).resolve()
        require(checkpoint.parent == self.train_dir, "Latest checkpoint escapes the training directory")
        require(pointer.get("state_sha256") == sha(checkpoint / "online_state.json"),
                "Latest checkpoint state hash changed")
        sealed = read(checkpoint / "online_state.json")
        require(sealed.get("counts") == counts, "Final checkpoint counters differ from the completed attempt budget")
        require(sealed.get("budget_unit") == "attempts"
                and sealed.get("target_attempts") == self.config["target_attempts"],
                "Final checkpoint has another inference-attempt target")
        require(pointer.get("updated") == counts["updated"] and pointer.get("attempted") == counts["attempted"],
                "Latest checkpoint pointer counters differ")
        info = checkpoint_info(checkpoint)
        require(info["step"] == counts["updated"], "Sealed checkpoint update count differs")
        self.state.update(final_checkpoint=info["checkpoint"], final_update_count=info["step"],
                          final_adapter_sha256=info["adapter_sha256"])
        return True

    def child_command(self, name):
        if name == "train":
            return self.config["train_command"]
        require(name == "eval" and self.training_complete(),
                "Cannot evaluate before the inference budget and final snapshot are verified")
        command = [item.replace("{checkpoint_dir}", self.state["final_checkpoint"])
                       .replace("{checkpoint_step}", str(self.state["final_update_count"]))
                   for item in self.config["eval_command_template"]]
        require(all("{" not in item and "}" not in item for item in command),
                "Unresolved evaluation command placeholder")
        return command

    def run_child(self, name):
        # Same process ownership and stop semantics as the update-budget runner;
        # the evaluation argv is derived only after its exact snapshot is sealed.
        if self.stop_requested:
            return 130
        command = self.child_command(name)
        attempts = self.state["attempts_started"]
        attempts[name] = attempts.get(name, 0) + 1
        self.save("running", "training" if name == "train" else "evaluation", child_pid=None)
        with (self.root / f"{name}.log").open("ab") as stream:
            stream.write(f"\n--- {now()} supervisor attempt {attempts[name]} ---\n".encode())
            stream.flush()
            self.child = subprocess.Popen(command, cwd=self.repo, env=self.environment(),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            self.save(child_pid=self.child.pid,
                child_command_sha256=hashlib.sha256(json.dumps(command).encode()).hexdigest())
            next_update = time.monotonic() + self.poll_seconds
            stop_started = None
            while self.child.poll() is None:
                if self.stop_requested:
                    if stop_started is None:
                        stop_started = time.monotonic()
                        self.save("stopped_by_user", "stopping")
                        self.forward_signal(self.stop_signal or signal.SIGTERM)
                    if time.monotonic() - stop_started >= self.stop_grace_seconds:
                        self.forward_signal(signal.SIGKILL if os.name != "nt" else signal.SIGTERM)
                if time.monotonic() >= next_update:
                    self.save()
                    next_update = time.monotonic() + self.poll_seconds
                time.sleep(min(.2, self.poll_seconds))
            code = self.child.wait()
        self.child = None
        self.save(child_pid=None, child_exit_code=code)
        return code

    def evaluation_complete(self):
        result_path = self.eval_dir / "results.json"
        state_path = self.eval_dir / "details/status.json"
        if not result_path.is_file() or not state_path.is_file():
            return False
        result, state = read(result_path), read(state_path)
        if result.get("status") != "completed" or state.get("status") != "completed":
            return False
        require(self.training_complete(), "Final training snapshot must remain valid during evaluation")
        checkpoints = result.get("checkpoints", [])
        require(len(checkpoints) == 1
                and checkpoints[0].get("step") == self.state["final_update_count"]
                and Path(checkpoints[0].get("checkpoint", "")).resolve() == Path(self.state["final_checkpoint"]),
                "Evaluation did not use the exact final inference-budget checkpoint")
        protocol = read(self.eval_dir / "details/protocol.json")
        require(protocol.get("checkpoints") == [checkpoint_info(self.state["final_checkpoint"])],
                "Evaluation checkpoint provenance differs")
        stages = state.get("stages", {})
        expected = {f"{self.state['final_update_count']:06d}/{name}" for name in STAGE_NAMES}
        require(set(stages) == expected
                and all(item.get("status") == "completed" for item in stages.values()),
                "Evaluation has incomplete or mismatched stages")
        for name, record in stages.items():
            require(isinstance(record.get("outputs_sha256"), dict) and record["outputs_sha256"],
                    f"Stage lacks artifact hashes: {name}")
            for filename, digest in record["outputs_sha256"].items():
                path = Path(filename).resolve()
                require(self.eval_dir in path.parents and path.is_file() and sha(path) == digest,
                        f"Evaluation artifact changed: {name}")
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path("/root/MVPG"))
    parser.add_argument("--max-restarts", type=int, default=2)
    parser.add_argument("--resume-stopped", action="store_true")
    args = parser.parse_args(argv)
    if args.max_restarts < 0:
        parser.error("--max-restarts must be nonnegative")
    try:
        return AttemptsSupervisor(args.job_dir, read(args.config), args.repo,
            max_restarts=args.max_restarts, resume_stopped=args.resume_stopped).run()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Attempt-budget experiment supervisor: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
