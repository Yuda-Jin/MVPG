"""Direct whole-answer SpanCalib feedback for the online trainer."""
from __future__ import annotations

from contextlib import redirect_stdout
from itertools import groupby
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

from .spancalib_verifier import PROTOCOL, SpanCalibVerifier


def _feedback_claims(response, prediction, positive_weight, negative_weight):
    # Unflagged text is a weak preservation anchor. Tagger-only proposals and
    # repeated generative quotes are excluded from both training objectives.
    labels = ["?" if prediction["error"] else "+"] * len(response)
    if not prediction["error"]:
        for spans, label in ((prediction["tagger_spans"], "?"),
                             (prediction["fused_spans"], "-"),
                             (prediction["ambiguous_spans"], "?")):
            for span in spans:
                start, end = span["start"], span["end"]
                labels[start:end] = [label] * (end - start)
    weights = {"+": positive_weight, "-": negative_weight, "?": 0.0}
    kinds = {"+": "unflagged_preservation_anchor", "-": "spancalib_negative_span",
             "?": "spancalib_abstention"}
    claims = []
    for label, group in groupby(enumerate(labels), key=lambda item: item[1]):
        positions = [index for index, _ in group]
        start, end = positions[0], positions[-1] + 1
        phrase = response[start:end]
        if not phrase.strip():
            continue
        spans = [[start, end]]
        claim = {"id": f"span-{start:04d}", "text": phrase, "source_spans": spans,
                 "kind": kinds[label], "label": label, "weight": weights[label]}
        if label == "-":
            claim["error_spans"] = spans
        claims.append(claim)
    return claims


class OnlineSpanCalib:
    """Run the two frozen detector branches in their own Transformers environment."""

    def __init__(self, python, model_root, *, image_root, device, positive_weight, negative_weight,
                 startup_timeout=600, request_timeout=600):
        if min(startup_timeout, request_timeout) <= 0:
            raise ValueError("SpanCalib worker timeouts must be positive")
        python, model_root = Path(python), Path(model_root)
        self.image_root = Path(image_root).resolve()
        self.positive_weight = positive_weight
        self.negative_weight = negative_weight
        self.stage_callback = lambda stage: None
        self.worker = None
        self._messages = queue.Queue()
        self.startup_timeout, self.request_timeout = startup_timeout, request_timeout
        self.command = [str(python.absolute()), "-u", "-m", __name__, str(model_root.resolve()), device]
        self.configuration = {
            "model_root": str(model_root.resolve()), "worker_python": str(python.absolute()),
            "device": device, "precision": "bf16", "max_new_tokens": 512,
            "detector": PROTOCOL, "input": "image_question_original_response",
            "negative_scope": "fused_exact_source_spans",
            "retention": "both_detectors_unflagged",
            "unresolved": "tagger_only_or_ambiguous_quote_or_invalid_output",
            "positive_weight": positive_weight, "negative_weight": negative_weight,
            "batch_execution": "sequential_whole_answers_preserving_rollout_order",
        }
        self.protocol = self.configuration

    def __enter__(self):
        environment = dict(os.environ)
        environment.pop("PYTHONHOME", None)
        environment.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                           PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false")
        self.worker = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True, encoding="utf-8", bufsize=1, env=environment)
        threading.Thread(target=self._read_messages, daemon=True,
                         name="spancalib-verifier-ipc").start()
        try:
            if not self._receive(self.startup_timeout).get("ready"):
                raise RuntimeError("SpanCalib worker did not report readiness")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.worker is None:
            return
        worker, self.worker = self.worker, None
        try:
            worker.stdin.close()
        except BrokenPipeError:
            pass
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
        worker.stdout.close()

    def _read_messages(self):
        worker = self.worker
        try:
            for line in worker.stdout:
                reply = json.loads(line)
                if not isinstance(reply, dict):
                    raise ValueError("Non-object SpanCalib protocol message")
                self._messages.put(reply)
        except Exception as exc:
            self._messages.put(RuntimeError(f"SpanCalib protocol failed: {type(exc).__name__}"))
        finally:
            self._messages.put(RuntimeError("SpanCalib worker stopped; see training log"))

    def _receive(self, timeout=None):
        try:
            reply = self._messages.get(timeout=self.request_timeout if timeout is None else timeout)
        except queue.Empty as exc:
            raise TimeoutError("SpanCalib worker exceeded its bounded response timeout") from exc
        if isinstance(reply, Exception):
            raise reply
        return reply

    def set_stage_callback(self, callback):
        self.stage_callback = callback

    def __call__(self, generated):
        self.stage_callback("spancalib_feedback")
        response = generated["response"]
        request = {"image": str(self.image_root / generated["image"]),
                   "question": generated["question"], "response": response}
        self.worker.stdin.write(json.dumps(request) + "\n")
        self.worker.stdin.flush()
        prediction = self._receive()
        claims = _feedback_claims(response, prediction, self.positive_weight, self.negative_weight)
        metadata = dict(generated.get("metadata", {}), spancalib_feedback=prediction,
                        feedback_protocol=PROTOCOL["name"])
        return dict(generated, claims=claims, metadata=metadata)

    def feedback_batch(self, generated_batch):
        # The actor may generate four images at once. Frozen detector requests
        # remain sequential, and training keeps one update per valid answer.
        return [self(generated) for generated in generated_batch]


def _prediction(verifier, request):
    if not request["response"].strip():
        return {"error": "empty_response"}
    try:
        result = verifier(request["image"], request["question"], request["response"])
    except ValueError as exc:
        if not str(exc).startswith("Tagger input exceeds the released"):
            raise
        return {"error": str(exc)}
    generator = result["generator"]
    return {
        "error": result["error"], "raw_answer": result["raw_answer"],
        "generated_tokens": generator["generated_tokens"], "finish_reason": generator["finish_reason"],
        "fused_spans": result["fused_spans"], "tagger_spans": result["tagger"]["spans"],
        "ambiguous_spans": [span for span in generator["spans"] or [] if span["occurrences"] > 1],
    }


def _worker(model_root, device):
    model_root = Path(model_root)
    protocol_out = sys.stdout
    # Reserve stdout for the JSON-lines protocol even when model loaders log.
    with redirect_stdout(sys.stderr):
        verifier = SpanCalibVerifier(
            generative_root=model_root / "qwen35-shroom-4b",
            tagger_checkpoint=model_root / "spancalib-tagger/best_model.pt",
            text_root=model_root / "xlm-roberta-large",
            vision_root=model_root / "siglip-base-patch16-224",
            device=device,
        )
        print(json.dumps({"ready": True}), file=protocol_out, flush=True)
        for line in sys.stdin:
            prediction = _prediction(verifier, json.loads(line))
            print(json.dumps(prediction, allow_nan=False), file=protocol_out, flush=True)


if __name__ == "__main__":
    _worker(*sys.argv[1:])
