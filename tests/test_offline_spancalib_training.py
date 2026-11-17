"""SpanCalib offline collection and replay retain the exact local feedback contract."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from test_offline_corpus_preparation import FrozenBackend, options, rows
from mvpg_run.claim_feedback.offline_feedback import (
    FrozenCorpus, FrozenFeedback, ReplayBackend, SPAN_CORPUS_SCHEMA,
)
from mvpg_run.claim_feedback.spancalib_online import OnlineSpanCalib, _feedback_claims
from run.prepare_faithscore_offline import prepare_corpus


def span_options(tmp_path, name="corpus"):
    args = options(tmp_path, name=name, count=4)
    args.spancalib_model_root = tmp_path / "span-models"
    args.spancalib_python = Path(sys.executable)
    args.verifier_model = None
    args.verifier_batch_size = 1
    args.canonicalize_uncertainty = False
    return args


def protocol(args):
    return OnlineSpanCalib(args.spancalib_python, args.spancalib_model_root,
        image_root=args.image_root, device="cuda", positive_weight=1., negative_weight=1.).configuration


class SpanFeedback:
    def __init__(self, args, fail_on_call=None):
        self.protocol = protocol(args)
        self.calls = 0
        self.fail_on_call = fail_on_call

    def feedback_batch(self, generated):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("interrupt local detector")
        result = []
        for row in generated:
            prediction = dict(error="invalid_json" if row["id"] == "3" else None,
                fused_spans=[dict(start=2, end=5)] if row["id"] == "0" else [],
                tagger_spans=[dict(start=2, end=5)] if row["id"] == "2" else [],
                ambiguous_spans=[], raw_answer="local detector evidence")
            result.append(dict(row,
                claims=_feedback_claims(row["response"], prediction, 1., 1.),
                metadata=dict(spancalib_feedback=prediction)))
        return result


def collect(tmp_path):
    args = span_options(tmp_path)
    backend = FrozenBackend()
    prepare_corpus(backend, SpanFeedback(args), args)
    corpus = FrozenCorpus(args.output_dir, args.input, expected_images=4)
    corpus.validate_alignments(backend.tokenizer)
    return args, backend, corpus


def test_span_collection_retains_all_routes_exact_masks_and_raw_predictions(tmp_path):
    args, backend, corpus = collect(tmp_path)
    manifest = corpus.manifest
    assert manifest["schema"] == SPAN_CORPUS_SCHEMA
    assert manifest["feedback_protocol"] == protocol(args)
    assert "verifier_model" not in manifest
    assert manifest["spancalib_model_root"] == str(args.spancalib_model_root.resolve())
    assert manifest["generated_count"] == manifest["verified_count"] == 4
    result = rows(args)
    assert any(c["label"] == "-" for c in result[0]["feedback"]["claims"])
    assert all(c["label"] == "+" for c in result[1]["feedback"]["claims"])
    assert any(c["label"] == "?" for c in result[2]["feedback"]["claims"])
    assert all(c["label"] == "?" for c in result[3]["feedback"]["claims"])
    assert result[3]["feedback"]["metadata"]["spancalib_feedback"]["error"] == "invalid_json"
    assert "spancalib_online.py" in " ".join(manifest["source_sha256"])
    assert "spancalib_verifier.py" in " ".join(manifest["source_sha256"])
    assert FrozenFeedback(corpus).protocol["kind"] == "frozen_spancalib_replay_v1"
    for row in result:
        assert row["generated"]["response_ids"] == row["token_alignment"]["ids"]
    seal = json.loads((Path(args.output_dir) / "batches/batch-000000/generated/seal.json").read_text())
    assert seal["schema"] == SPAN_CORPUS_SCHEMA


def test_span_resume_reuses_frozen_generation_after_detector_interruption(tmp_path):
    args = span_options(tmp_path)
    with pytest.raises(RuntimeError, match="interrupt local detector"):
        prepare_corpus(FrozenBackend(), SpanFeedback(args, fail_on_call=1), args)
    args.resume = "auto"
    backend = FrozenBackend(fail_on_call=1)
    prepare_corpus(backend, SpanFeedback(args), args)
    assert backend.calls == []
    assert FrozenCorpus(args.output_dir, args.input, expected_images=4).manifest["status"] == "completed"


@pytest.mark.parametrize("change", ["detector", "root", "schema", "verifier"])
def test_span_corpus_rejects_contradictory_feedback_identity(tmp_path, change):
    args, _, _ = collect(tmp_path)
    path = Path(args.output_dir) / "manifest.json"
    manifest = json.loads(path.read_text())
    if change == "detector":
        manifest["feedback_protocol"]["detector"]["final_threshold"] = .9
    elif change == "root":
        manifest["spancalib_model_root"] += "-other"
    elif change == "schema":
        manifest["schema"] = "mvpg_frozen_faithscore_corpus_v1"
    else:
        manifest["verifier_model"] = "pretend_faithscore"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        FrozenCorpus(args.output_dir, args.input, expected_images=4)


def arguments(args, corpus, tmp_path):
    return ["--input", args.input, "--corpus", str(corpus.directory),
        "--output-dir", str(tmp_path / "train"), "--model-name", corpus.manifest["model_name"],
        "--spancalib-model-root", str(args.spancalib_model_root), "--spancalib-python", sys.executable,
        "--expected-images", "4", "--init-checkpoint", str(tmp_path / "zero")]


def test_offline_training_does_not_load_detector_or_call_api_or_generate(tmp_path, monkeypatch):
    from run import train_faithscore_offline as entry
    from mvpg_run.claim_feedback import online_training, spancalib_online, faithscore_runtime
    args, backend, corpus = collect(tmp_path)
    observed = {}
    def forbidden(*a, **kw):
        raise AssertionError("Offline student training used generation or fresh feedback")
    backend.generate = backend.generate_batch = forbidden
    monkeypatch.setattr(spancalib_online, "OnlineSpanCalib", forbidden)
    monkeypatch.setattr(faithscore_runtime, "make_feedback", forbidden)
    monkeypatch.setattr(entry, "make_backend", lambda args: backend)
    def train(replay, sources, feedback, root, **kwargs):
        assert isinstance(replay, ReplayBackend) and isinstance(feedback, FrozenFeedback)
        a = replay.generate_batch(sources)
        assert a == replay.generate_batch(sources)
        assert feedback.feedback_batch(a) == feedback.feedback_batch(a)
        config = kwargs["config"]
        assert config["verifier_execution"] == "offline_frozen_spancalib_replay_v1"
        assert config["span_feedback"] == corpus.manifest["feedback_protocol"]
        assert config["offline_feedback"]["fresh_rollouts_during_student_training"] == 0
        assert "verifier_model" not in config
        assert config["counter_unit"] == "fixed_example_presentations"
        assert kwargs["retention_objective"] == "reference_kl"
        assert kwargs["batch_update_schedule"] == "per_sample_routed"
        observed["called"] = True
        root.mkdir()
        return dict(status="completed", counts=dict(attempted=8), final_checkpoint="test")
    monkeypatch.setattr(online_training, "train_online", train)
    assert entry.main(arguments(args, corpus, tmp_path)) == 0
    assert observed == {"called": True}


@pytest.mark.parametrize("extra", [["--verifier-model", "judge"], ["--canonicalize-uncertainty"],
    ["--verifier-batch-size", "4"], ["--positive-weight", ".5"]])
def test_span_replay_rejects_changed_feedback_settings(tmp_path, extra):
    from run.train_faithscore_offline import build_parser, validate_configuration
    args, _, corpus = collect(tmp_path)
    parsed = build_parser().parse_args(arguments(args, corpus, tmp_path) + extra)
    with pytest.raises(ValueError):
        validate_configuration(parsed, corpus)


def test_collection_cli_uses_local_detector_and_frozen_base_only(tmp_path, monkeypatch):
    from run import prepare_faithscore_offline as entry
    from mvpg_run.claim_feedback import backends, spancalib_online, faithscore_runtime
    args = span_options(tmp_path)
    instances = []
    class Worker(SpanFeedback):
        def __init__(self, python, root, **kwargs):
            super().__init__(args)
            self.closed = False
            instances.append(self)
        def __enter__(self):
            return self
        def close(self):
            self.closed = True
    backend = FrozenBackend()
    backend.model.config = SimpleNamespace()
    def create(*a, **kwargs):
        assert kwargs["train"] is False
        return backend
    def forbidden(*a, **kwargs):
        raise AssertionError("Span collection called API feedback")
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None))
    monkeypatch.setattr(backends, "LlavaBackend", create)
    monkeypatch.setattr(spancalib_online, "OnlineSpanCalib", Worker)
    monkeypatch.setattr(faithscore_runtime, "make_feedback", forbidden)
    assert entry.main(["--input", args.input, "--output-dir", args.output_dir,
        "--model-name", args.model_name, "--spancalib-model-root", str(args.spancalib_model_root),
        "--spancalib-python", sys.executable, "--expected-images", "4"]) == 0
    assert len(instances) == 1 and instances[0].closed
    assert not backend.model.training and not any(p.requires_grad for p in backend.model.parameters())
