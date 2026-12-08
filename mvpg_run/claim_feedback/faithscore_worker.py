"""Persistent local IPC to the unchanged FaithScore verifier in its own environment."""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import threading


class FaithScoreVerifierProcess:
    """Keep the old LLaVA runtime separate from a newer student Transformers build.

    Only paths and textual claims cross the local pipe. Predictions are returned
    verbatim by FaithScoreVerifier; no second parser or prompt is introduced.
    """

    def __init__(self, model_name, *, python_executable, device="cuda", precision="bf16",
                 max_new_tokens=64, log_path=None, startup_timeout=600,
                 request_timeout=600, worker_script=None):
        if min(startup_timeout, request_timeout) <= 0:
            raise ValueError("Worker timeouts must be positive")
        if precision not in ("bf16", "fp16", "fp32") or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Invalid verifier precision/token budget")
        self.model_name, self.max_new_tokens = str(model_name), max_new_tokens
        self.request_timeout = float(request_timeout)
        self._request_lock = threading.Lock()
        self._messages = queue.Queue()
        self._request_id = 0
        self._closed = False
        self._process = None
        self._log = None
        source = Path(__file__).resolve().parents[2]
        script = Path(worker_script) if worker_script is not None else source / "run/faithscore_verifier_worker.py"
        command = [str(python_executable), "-u", str(script), "--model-name", self.model_name,
                   "--device", device, "--precision", precision, "--max-new-tokens", str(max_new_tokens)]
        # An overlay/new venv must not leak its packages into the old interpreter.
        environment = dict(os.environ)
        environment.pop("PYTHONHOME", None)
        environment["PYTHONPATH"] = str(source)
        environment["PYTHONNOUSERSITE"] = "1"
        environment["TOKENIZERS_PARALLELISM"] = "false"
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = log_path.open("ab", buffering=0)
        try:
            self._process = subprocess.Popen(command, cwd=source, env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log, text=True, encoding="utf-8", bufsize=1)
            self._reader = threading.Thread(target=self._read_messages, daemon=True,
                                            name="faithscore-verifier-ipc")
            self._reader.start()
            ready = self._receive(float(startup_timeout))
            if (ready.get("type") != "ready" or ready.get("model_name") != self.model_name
                    or ready.get("max_new_tokens") != self.max_new_tokens):
                raise RuntimeError("FaithScore worker did not confirm the requested verifier")
            self.worker_pid = self._process.pid
            atexit.register(self.close)
        except BaseException:
            self.close()
            raise

    def _read_messages(self):
        try:
            for line in self._process.stdout:
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("Non-object verifier response")
                except (ValueError, TypeError) as exc:
                    self._messages.put(RuntimeError("Malformed FaithScore worker protocol frame"))
                    return
                self._messages.put(value)
        except Exception as exc:
            self._messages.put(RuntimeError(f"FaithScore worker pipe failed: {type(exc).__name__}"))
        finally:
            self._messages.put(RuntimeError("FaithScore worker exited before returning a result"))

    def _receive(self, timeout):
        try:
            message = self._messages.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("FaithScore worker exceeded its bounded response timeout") from exc
        if isinstance(message, Exception):
            raise message
        if message.get("type") == "error":
            raise RuntimeError("FaithScore worker failed: " + str(message.get("error", "unknown error")))
        return message

    def __call__(self, path, question, response):
        return self.verify_batch([(path, question, response)], batch_size=1)[0]

    def verify_batch(self, items, *, batch_size):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Verifier batch size must be positive")
        normalized = []
        for item in items:
            if len(item) != 3:
                raise ValueError("Verification rows must be (path, question, claim)")
            path, question, claim = item
            if not isinstance(question, str) or not isinstance(claim, str) or not claim.strip():
                raise ValueError("Verification needs textual questions and nonempty claims")
            normalized.append([str(path), question, claim])
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Concurrent calls to one FaithScore worker are not supported")
        try:
            if self._closed:
                raise RuntimeError("FaithScore worker is closed")
            if not normalized:
                return []
            self._request_id += 1
            request = {"op": "verify_batch", "request_id": self._request_id,
                       "items": normalized, "batch_size": batch_size}
            try:
                self._process.stdin.write(json.dumps(request, ensure_ascii=True, allow_nan=False) + "\n")
                self._process.stdin.flush()
                message = self._receive(self.request_timeout)
                predictions = message.get("predictions")
                if (message.get("type") != "predictions" or message.get("request_id") != self._request_id
                        or not isinstance(predictions, list) or len(predictions) != len(normalized)
                        or not all(isinstance(prediction, dict) for prediction in predictions)):
                    raise RuntimeError("FaithScore worker returned mismatched prediction identities or count")
                return predictions
            except BaseException:
                self.close()
                raise
        finally:
            self._request_lock.release()

    def close(self):
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        process = self._process
        if process is not None:
            if process.poll() is None:
                # EOF permits graceful cleanup when idle. A busy CUDA operation
                # is terminated after a bounded wait; it is never left orphaned.
                try:
                    process.stdin.close()
                except (OSError, ValueError):
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self._log is not None:
            self._log.close()


def serve(config, input_stream, output_stream, *, verifier_factory=None):
    """Worker loop, injectable only for deterministic protocol unit tests."""
    def send(payload):
        output_stream.write(json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n")
        output_stream.flush()

    try:
        if verifier_factory is None:
            from .faithscore_verifier import FaithScoreVerifier
            verifier_factory = FaithScoreVerifier
        verifier = verifier_factory(config["model_name"], device=config["device"],
            precision=config["precision"], max_new_tokens=config["max_new_tokens"])
        send({"type": "ready", "model_name": verifier.model_name,
              "max_new_tokens": verifier.max_new_tokens})
        for line in input_stream:
            request = json.loads(line)
            if request.get("op") != "verify_batch":
                raise ValueError("Unsupported verifier operation")
            predictions = verifier.verify_batch(request["items"], batch_size=request["batch_size"])
            send({"type": "predictions", "request_id": request["request_id"], "predictions": predictions})
    except Exception as exc:
        send({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        raise
