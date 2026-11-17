"""Native frozen Qwen collection and replay preserve the online control policy."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_offline_corpus_preparation import Feedback, FrozenBackend, options
from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus, FrozenFeedback, ReplayBackend
from run import prepare_faithscore_offline as prepare
from run import train_faithscore_offline as train


PROCESSOR = dict(min_pixels=3136, max_pixels=12845056, padding_side="left",
    attn_implementation="sdpa", chat_template_sha256="a" * 64,
    training_sampling_defaults=dict(repetition_penalty=1.0, top_k=50),
    training_logits="native_frozen_vision_mrope_decoder_response_only_head_v1")
RUNTIME = dict(torch="2.8.0+cu128", transformers="4.51.3", peft="0.15.2")


def qwen_backend():
    backend = FrozenBackend()
    backend.model.config = SimpleNamespace()
    backend.model.generation_config = SimpleNamespace(repetition_penalty=1.05, top_k=20)
    backend.processor_config = copy.deepcopy(PROCESSOR)
    backend.runtime_versions = dict(RUNTIME)
    return backend


def collect(tmp_path):
    args = options(tmp_path, count=4)
    args.student_family = "qwen25_vl"
    args.verifier_python = sys.executable
    backend = qwen_backend()
    prepare.prepare_corpus(backend, Feedback(), args)
    corpus = FrozenCorpus(args.output_dir, args.input, expected_images=4)
    return args, backend, corpus


def arguments(args, corpus, tmp_path):
    return ["--input", args.input, "--corpus", str(corpus.directory),
        "--output-dir", str(tmp_path / "train"), "--model-name", corpus.manifest["model_name"],
        "--verifier-model", corpus.manifest["verifier_model"], "--student-family", "qwen25_vl",
        "--expected-images", "4", "--init-checkpoint", str(tmp_path / "zero")]


def test_frozen_qwen_uses_no_adapter_and_matches_online_sampling(monkeypatch):
    from mvpg_run.claim_feedback import qwen_backend as module
    backend = qwen_backend()
    release_config = backend.model.generation_config
    calls = []
    def create(model, **kw):
        calls.append((model, kw))
        return backend
    monkeypatch.setattr(module, "Qwen25VLBackend", create)
    args = SimpleNamespace(student_family="qwen25_vl", model_name="base", device="cuda",
        precision="bf16", qwen_min_pixels=3136, qwen_max_pixels=12845056,
        qwen_attention_implementation="sdpa")
    assert prepare.make_frozen_backend(args) is backend
    assert calls == [("base", dict(device="cuda", precision="bf16", train=False,
        min_pixels=3136, max_pixels=12845056, attn_implementation="sdpa"))]
    assert backend.model.generation_config is not release_config
    assert release_config.repetition_penalty == 1.05 and release_config.top_k == 20
    assert backend.model.generation_config.repetition_penalty == 1.0
    assert backend.model.generation_config.top_k == 50
    assert not any(p.requires_grad for p in backend.model.parameters())


def test_qwen_collection_uses_separate_faithscore_worker_and_closes_it(tmp_path, monkeypatch):
    from mvpg_run.claim_feedback import faithscore_runtime, faithscore_worker, qwen_backend as module
    args = options(tmp_path, count=4)
    backend = qwen_backend()
    workers = []
    class Worker:
        def __init__(self, model, **kw):
            self.model, self.kw, self.closed = model, kw, False
            workers.append(self)
        def close(self):
            self.closed = True
    def feedback(parsed, verifier=None):
        assert verifier is workers[0]
        return Feedback()
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None))
    monkeypatch.setattr(module, "Qwen25VLBackend", lambda *a, **kw: backend)
    monkeypatch.setattr(faithscore_worker, "FaithScoreVerifierProcess", Worker)
    monkeypatch.setattr(faithscore_runtime, "make_feedback", feedback)
    assert prepare.main(["--input", args.input, "--output-dir", args.output_dir,
        "--model-name", args.model_name, "--student-family", "qwen25_vl",
        "--verifier-model", args.verifier_model, "--verifier-python", sys.executable,
        "--expected-images", "4"]) == 0
    assert workers[0].closed and workers[0].kw["python_executable"] == sys.executable
    corpus = FrozenCorpus(args.output_dir, args.input, expected_images=4)
    assert corpus.manifest["qwen_processor"] == PROCESSOR
    assert corpus.manifest["student_runtime"] == RUNTIME
    assert corpus.manifest["verifier_execution"] == "independent_oldenv_faithscore_worker_v1"
    assert "qwen_backend.py" in " ".join(corpus.manifest["source_sha256"])
    assert "faithscore_worker.py" in " ".join(corpus.manifest["source_sha256"])
    assert corpus.validate_alignments(backend.tokenizer)["cache_masks_verified"]


def test_qwen_collection_requires_oldenv_worker_before_loading_models(tmp_path):
    args = options(tmp_path, count=4)
    with pytest.raises(SystemExit):
        prepare.main(["--input", args.input, "--output-dir", args.output_dir,
            "--model-name", args.model_name, "--student-family", "qwen25_vl",
            "--verifier-model", args.verifier_model])


@pytest.mark.parametrize("field", ["qwen_processor", "student_runtime", "qwen_sampling_overrides"])
def test_qwen_corpus_requires_native_processor_and_sampling_identity(tmp_path, field):
    args, _, corpus = collect(tmp_path)
    path = corpus.manifest_path
    manifest = corpus.manifest
    del manifest[field]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Qwen"):
        FrozenCorpus(args.output_dir, args.input, expected_images=4)


@pytest.mark.parametrize("extra", [["--student-family", "llava15"], ["--qwen-min-pixels", "100"],
    ["--qwen-max-pixels", "5000"], ["--qwen-attention-implementation", "eager"],
    ["--verifier-python", sys.executable]])
def test_replay_rejects_model_family_processor_drift_and_live_verifier(tmp_path, extra):
    args, _, corpus = collect(tmp_path)
    parsed = train.build_parser().parse_args(arguments(args, corpus, tmp_path) + extra)
    with pytest.raises(ValueError):
        train.validate_configuration(parsed, corpus)


def test_qwen_replay_never_generates_or_calls_verifier(tmp_path, monkeypatch):
    from mvpg_run.claim_feedback import online_training, faithscore_runtime, faithscore_worker
    args, backend, corpus = collect(tmp_path)
    def forbidden(*a, **kw):
        raise AssertionError("Offline replay instantiated feedback or generated new text")
    backend.generate = backend.generate_batch = forbidden
    monkeypatch.setattr(train, "make_backend", lambda args: backend)
    monkeypatch.setattr(faithscore_runtime, "make_feedback", forbidden)
    monkeypatch.setattr(faithscore_worker, "FaithScoreVerifierProcess", forbidden)
    def run(replay, sources, feedback, root, **kw):
        assert isinstance(replay, ReplayBackend) and isinstance(feedback, FrozenFeedback)
        first = replay.generate_batch(sources)
        assert first == replay.generate_batch(sources)
        assert feedback.feedback_batch(first) == feedback.feedback_batch(first)
        assert kw["config"]["qwen_processor"] == PROCESSOR
        assert kw["config"]["student_runtime"] == RUNTIME
        assert kw["config"]["verifier_execution"] == "offline_frozen_faithscore_replay_v1"
        assert kw["batch_update_schedule"] == "per_sample_routed"
        assert kw["retention_objective"] == "reference_kl"
        root.mkdir()
        return dict(status="completed", counts=dict(attempted=8), final_checkpoint="test")
    monkeypatch.setattr(online_training, "train_online", run)
    assert train.main(arguments(args, corpus, tmp_path)) == 0


@pytest.mark.parametrize("field", ["processor_config", "runtime_versions"])
def test_actual_qwen_student_must_match_sealed_generator(tmp_path, monkeypatch, field):
    args, backend, corpus = collect(tmp_path)
    getattr(backend, field)["changed"] = "unexpected"
    monkeypatch.setattr(train, "make_backend", lambda args: backend)
    with pytest.raises(ValueError, match="Student.*differs"):
        train.main(arguments(args, corpus, tmp_path))
