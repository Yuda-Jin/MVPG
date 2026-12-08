"""Run a bounded, resumable FaithScore training job followed by evaluation.

The experiment configuration contains argv arrays, never a shell command or
credentials. Only this supervisor starts/retries its owned child process group.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from run.evaluate_checkpoint import checkpoint_info, run_lock

SCHEMA = "faithscore_optimizer_experiment_v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def command_option(command, flag):
    values = []
    for index, item in enumerate(command):
        if item == flag:
            require(index + 1 < len(command), f"Missing value after {flag}")
            values.append(command[index + 1])
        elif item.startswith(flag + "="):
            values.append(item.split("=", 1)[1])
    require(len(values) <= 1, f"Repeated {flag} in experiment command")
    return values[0] if values else None


def validate_config(config):
    require(isinstance(config, dict) and config.get("schema") == SCHEMA,
            "Unsupported experiment configuration schema")
    for name in ("train_command", "eval_command"):
        command = config.get(name)
        require(isinstance(command, list) and command
                and all(isinstance(item, str) and "\0" not in item for item in command)
                and command[0], f"{name} must be a nonempty argv array")
    for name in ("target_updates", "image_count"):
        require(type(config.get(name)) is int and config[name] > 0,
                f"{name} must be a positive integer")
    require(config.get("eval_steps") == [0, config["target_updates"]],
            "eval_steps must contain the initial model and target checkpoint")
    require(isinstance(config.get("optimizer"), dict), "Missing optimizer configuration")
    require(isinstance(config.get("init_checkpoint"), str) and config["init_checkpoint"],
            "Missing initial checkpoint identity")
    return config


def resolve_output(config, name, repo, fallback):
    value = config.get(name + "_dir") or command_option(config[name + "_command"], "--output-dir")
    path = Path(value).expanduser() if value else fallback
    return (repo / path).resolve() if not path.is_absolute() else path.resolve()


def freeze_config(directory, config):
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    path = directory / "experiment_config.json"
    if path.exists():
        require(read(path) == config, "Experiment configuration changed; use a new job directory")
    else:
        atomic_write(path, config)
    marker = directory / "config.sha256"
    if marker.exists():
        require(marker.read_text(encoding="ascii").strip() == digest, "Experiment configuration hash changed")
    else:
        marker.write_text(digest + "\n", encoding="ascii")
    return digest


class Supervisor:
    def __init__(self, job_dir, config, repo, *, max_restarts=2, poll_seconds=10,
                 stop_grace_seconds=20, resume_stopped=False):
        self.root, self.repo = Path(job_dir).resolve(), Path(repo).resolve()
        self.config = validate_config(config)
        self.max_restarts = max_restarts
        self.poll_seconds, self.stop_grace_seconds = poll_seconds, stop_grace_seconds
        self.resume_stopped = resume_stopped
        self.train_dir = resolve_output(config, "train", self.repo, self.root / "train")
        self.eval_dir = resolve_output(config, "eval", self.repo, self.root / "eval")
        require(self.train_dir != self.eval_dir, "Training and evaluation directories must differ")
        self.state_path = self.root / "job_status.json"
        self.state = read(self.state_path) if self.state_path.exists() else {
            "schema": "faithscore_optimizer_experiment_status_v1", "started_utc": now(),
            "attempts_started": {"train": 0, "eval": 0}}
        require(isinstance(self.state.get("attempts_started"), dict), "Invalid supervisor retry journal")
        self.child = None
        self.stop_requested = False
        self.stop_signal = None
        self.old_handlers = {}

    def environment(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false")
        return env

    def progress(self):
        path = self.train_dir / "manifest.json"
        if path.is_file():
            try:
                manifest = read(path)
                counts = manifest.get("counts", {})
                if all(type(counts.get(key)) is int and counts[key] >= 0
                       for key in ("attempted", "updated", "skipped")):
                    self.state["counts"] = {key: counts[key] for key in ("attempted", "updated", "skipped")}
                self.state["training_status"] = manifest.get("status")
                self.state["training_stage"] = manifest.get("stage")
            except (ValueError, OSError, TypeError):
                # A temporarily unavailable progress read must not kill training.
                pass
        path = self.eval_dir / "details/status.json"
        if path.is_file():
            try:
                evaluation = read(path)
                stages = evaluation.get("stages", {})
                self.state["evaluation_status"] = evaluation.get("status")
                self.state["evaluation_completed_stages"] = sum(
                    item.get("status") == "completed" for item in stages.values())
                self.state["evaluation_failed_stages"] = [
                    name for name, item in stages.items() if item.get("status") == "failed"]
            except (ValueError, OSError, TypeError):
                pass

    def save(self, status=None, stage=None, **extra):
        if status is not None:
            self.state["status"] = status
        if stage is not None:
            self.state["stage"] = stage
        self.progress()
        self.state.update(updated_utc=now(), owner_pid=os.getpid(),
            target_updates=self.config["target_updates"], image_count=self.config["image_count"],
            train_dir=str(self.train_dir), eval_dir=str(self.eval_dir), **extra)
        atomic_write(self.state_path, self.state)
        counts = self.state.get("counts", {})
        text = ["# FaithScore 优化器实验", "", f"状态：**{self.state.get('status', 'starting')}**；阶段：`{self.state.get('stage', 'starting')}`。", "",
            f"更新时间：{self.state['updated_utc']}（UTC）。", "",
            f"目标：{self.config['target_updates']} 次成功更新；图像池：{self.config['image_count']} 张。", "",
            "| 进度 | 数量 |", "| --- | ---: |",
            f"| 已尝试 | {counts.get('attempted', 0)} |",
            f"| 已更新 | {counts.get('updated', 0)} |",
            f"| 已跳过 | {counts.get('skipped', 0)} |", "",
            "优化器设置：`" + json.dumps(self.config["optimizer"], ensure_ascii=False, sort_keys=True) + "`。", "",
            f"初始适配器：`{self.config['init_checkpoint']}`。", "",
            "训练完成且检查点校验通过后，自动评估原始模型与目标检查点。", ""]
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

    def forward_signal(self, signum):
        child = self.child
        if child is None or child.poll() is not None:
            return
        try:
            if os.name != "nt":
                # start_new_session makes this process the group owner.
                if os.getpgid(child.pid) == child.pid:
                    os.killpg(child.pid, signum)
            else:
                child.send_signal(signum)
        except ProcessLookupError:
            pass

    def request_stop(self, signum=signal.SIGTERM, frame=None):
        self.stop_requested, self.stop_signal = True, signum
        self.forward_signal(signum)

    def install_handlers(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            self.old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self.request_stop)

    def restore_handlers(self):
        for signum, handler in self.old_handlers.items():
            signal.signal(signum, handler)

    def run_child(self, name):
        if self.stop_requested:
            return 130
        attempts = self.state["attempts_started"]
        attempts[name] = attempts.get(name, 0) + 1
        self.save("running", "training" if name == "train" else "evaluation", child_pid=None)
        command = self.config[name + "_command"]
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

    def training_complete(self):
        path = self.train_dir / "manifest.json"
        if not path.is_file():
            return False
        manifest = read(path)
        if manifest.get("status") != "completed":
            return False
        require(manifest.get("counts", {}).get("updated") == self.config["target_updates"],
                "Completed training manifest does not match the target update count")
        pointer = read(self.train_dir / "latest_checkpoint.json")
        checkpoint = (self.train_dir / pointer["path"]).resolve()
        require(checkpoint.parent == self.train_dir, "Latest checkpoint escapes the training directory")
        require(pointer.get("state_sha256") == sha(checkpoint / "online_state.json"),
                "Latest checkpoint state hash changed")
        info = checkpoint_info(checkpoint)
        require(info["step"] == self.config["target_updates"], "Sealed checkpoint update count differs")
        self.state["final_checkpoint"] = info["checkpoint"]
        self.state["final_adapter_sha256"] = info["adapter_sha256"]
        return True

    def evaluation_complete(self):
        result_path = self.eval_dir / "results.json"
        state_path = self.eval_dir / "details/status.json"
        if not result_path.is_file() or not state_path.is_file():
            return False
        result, state = read(result_path), read(state_path)
        if result.get("status") != "completed" or state.get("status") != "completed":
            return False
        require([row.get("step") for row in result.get("checkpoints", [])] == self.config["eval_steps"],
                "Evaluation did not compare the configured checkpoints")
        stages = state.get("stages", {})
        require(len(stages) == len(self.config["eval_steps"]) * 12
                and all(item.get("status") == "completed" for item in stages.values()),
                "Evaluation has incomplete or failed stages")
        expected = {f"{step:06d}/" + name for step in self.config["eval_steps"] for name in (
            "qa_generate", "qa_review", "qa_score", "mmhal_generate", "mmhal_score",
            "pope_generate", "pope_score", "amber_generate", "amber_score",
            "object_generate", "object_score_local", "object_score_gpt")}
        require(set(stages) == expected, "Evaluation stage identities differ")
        for name, record in stages.items():
            require(isinstance(record.get("outputs_sha256"), dict), f"Stage lacks artifact hashes: {name}")
            for filename, digest in record["outputs_sha256"].items():
                path = Path(filename).resolve()
                require(self.eval_dir in path.parents and path.is_file() and sha(path) == digest,
                        f"Evaluation artifact changed: {name}")
        return True

    def target_exhausted(self):
        path = self.train_dir / "manifest.json"
        return path.is_file() and read(path).get("status") == "target_not_reached"

    def stopped(self):
        self.save("stopped_by_user", "stopped", child_pid=None)
        return 130 if self.stop_signal == signal.SIGINT else 143

    def run(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with run_lock(self.root):
            digest = freeze_config(self.root, self.config)
            previous_hash = self.state.get("config_sha256")
            require(previous_hash is None or previous_hash == digest, "Supervisor configuration hash differs")
            self.state["config_sha256"] = digest
            if self.state.get("status") == "stopped_by_user" and not self.resume_stopped:
                return 143
            # Do not duplicate a live worker left by an uncatchable supervisor kill.
            prior_pid = self.state.get("child_pid")
            if type(prior_pid) is int and os.name != "nt":
                command_path = Path(f"/proc/{prior_pid}/cmdline")
                require(not command_path.exists() or not command_path.read_bytes(),
                        "A prior experiment child is still active; refusing to launch a duplicate")
            self.install_handlers()
            try:
                self.save("running", "checking_training", child_pid=None, error=None)
                while not self.training_complete():
                    if self.stop_requested:
                        return self.stopped()
                    if self.target_exhausted():
                        self.save("target_not_reached", "training", error="Training exhausted its attempt budget")
                        return 1
                    if self.state["attempts_started"].get("train", 0) >= self.max_restarts + 1:
                        self.save("failed", "training", error="Training restart budget exhausted")
                        return 1
                    code = self.run_child("train")
                    if self.stop_requested:
                        return self.stopped()
                    if code == 0 and not self.training_complete():
                        self.save("failed", "training", error="Training exited successfully without a verified target checkpoint")
                        return 1
                self.save("running", "checking_evaluation")
                while not self.evaluation_complete():
                    if self.stop_requested:
                        return self.stopped()
                    if self.state["attempts_started"].get("eval", 0) >= self.max_restarts + 1:
                        self.save("failed", "evaluation", error="Evaluation restart budget exhausted")
                        return 1
                    code = self.run_child("eval")
                    if self.stop_requested:
                        return self.stopped()
                    if code == 0 and not self.evaluation_complete():
                        self.save("failed", "evaluation", error="Evaluation exited successfully without verified complete results")
                        return 1
                if self.stop_requested:
                    return self.stopped()
                self.save("completed", "finished", child_pid=None, error=None)
                return 0
            except (ValueError, OSError, KeyError, TypeError) as exc:
                if self.child is not None and self.child.poll() is None:
                    self.request_stop(signal.SIGTERM)
                    try:
                        self.child.wait(timeout=self.stop_grace_seconds)
                    except subprocess.TimeoutExpired:
                        self.forward_signal(signal.SIGKILL if os.name != "nt" else signal.SIGTERM)
                        self.child.wait()
                    self.child = None
                self.save("failed", self.state.get("stage", "failed"), error=f"{type(exc).__name__}: {exc}", child_pid=None)
                return 1
            finally:
                self.restore_handlers()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path("/root/MVPG"))
    parser.add_argument("--max-restarts", type=int, default=2)
    parser.add_argument("--resume-stopped", action="store_true",
                        help="Explicitly resume a job previously stopped by the user")
    args = parser.parse_args(argv)
    if args.max_restarts < 0:
        parser.error("--max-restarts must be nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return Supervisor(args.job_dir, read(args.config), args.repo,
                          max_restarts=args.max_restarts, resume_stopped=args.resume_stopped).run()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Experiment supervisor: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
