"""Direct detector spans must preserve labels, response identity and routing."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from mvpg_run.claim_feedback.data import align_claims, validate_record
from mvpg_run.claim_feedback.online_training import _answer_route
from mvpg_run.claim_feedback.spancalib_online import OnlineSpanCalib, _feedback_claims, _prediction
from run.train_faithscore_online import _validate_feedback_args, build_parser


def prediction(*, negative=(), tagger=(), ambiguous=(), error=None):
    spans = lambda values: [dict(start=a, end=b) for a, b in values]
    return dict(error=error, fused_spans=spans(negative), tagger_spans=spans(tagger),
                ambiguous_spans=spans(ambiguous))


def feedback(response="blue car", **kwargs):
    return validate_record(dict(id="one", image="one.jpg", question="Describe.",
        response=response, response_ids=list(map(ord, response)),
        claims=_feedback_claims(response, prediction(**kwargs), 1., 1.)))


def test_negative_span_preserves_rest_and_routes_to_correction():
    record = feedback(negative=[(0, 4)], tagger=[(0, 4)])
    assert _answer_route(record) == ("correction", None)
    units, stats = align_claims(record, [(i, i + 1) for i in range(8)])
    assert stats["n_negative_tokens"] == 4
    assert stats["n_positive_tokens"] == 3
    assert next(u for u in units if u["label"] == "-")["token_indices"] == [0, 1, 2, 3]
    assert record["claims"][0]["error_spans"] == [[0, 4]]


def test_no_flags_routes_to_retention_as_weak_unflagged_anchor():
    record = feedback()
    assert _answer_route(record) == ("retention", None)
    assert record["claims"][0]["kind"] == "unflagged_preservation_anchor"


@pytest.mark.parametrize("kwargs", [
    {"tagger": [(0, 4)]},
    {"negative": [(0, 4)], "ambiguous": [(0, 4)]},
    {"error": "invalid_json"},
    {"error": "token_limit"},
])
def test_abstentions_never_become_clean_retention(kwargs):
    record = feedback(**kwargs)
    assert _answer_route(record) == ("skip", "unresolved_without_negative")
    assert all(c["weight"] == 0 for c in record["claims"] if c["label"] == "?")


def test_other_uncertainty_does_not_discard_a_known_negative():
    record = feedback(negative=[(0, 4)], tagger=[(5, 8)])
    assert _answer_route(record) == ("correction", None)
    assert [c["label"] for c in record["claims"]] == ["-", "?"]


def test_empty_text_has_no_invented_positive_anchor():
    assert _answer_route(feedback("")) == ("skip", "no_verifiable_claims")


def test_repeated_quote_occurrences_are_abstentions_in_training():
    record = feedback("blue and blue car", negative=[(0, 4), (9, 13)],
                      ambiguous=[(0, 4), (9, 13)])
    assert not any(c["label"] == "-" for c in record["claims"])
    assert _answer_route(record)[0] == "skip"


def test_token_crossing_a_label_boundary_is_excluded_not_expanded():
    record = feedback("bluecar", negative=[(0, 4)])
    record["response_ids"] = [123]
    units, stats = align_claims(record, [(0, 7)])
    assert not units
    assert stats["n_boundary_crossing_claims"] == 2
    assert stats["n_negative_tokens"] == 0


def test_prediction_keeps_repeated_span_evidence_and_tagger_abstention():
    span = dict(start=0, end=4, occurrences=2)
    class Verifier:
        def __call__(self, *args):
            return dict(error=None, raw_answer="[]", generator=dict(generated_tokens=2,
                finish_reason="eos", spans=[span]), tagger=dict(spans=[span]), fused_spans=[span])
    result = _prediction(Verifier(), dict(image="one.jpg", question="Describe.", response="blue blue"))
    assert result["ambiguous_spans"] == [span]
    assert result["tagger_spans"] == [span]


def test_batch_keeps_order_and_original_response_and_ids():
    class Stub(OnlineSpanCalib):
        def __call__(self, generated):
            self.calls.append(generated["id"])
            return dict(generated, claims=[])
    detector = object.__new__(Stub)
    detector.calls = []
    records = [dict(id=str(i), response=str(i), response_ids=[i]) for i in range(4)]
    results = detector.feedback_batch(records)
    assert detector.calls == [str(i) for i in range(4)]
    assert all(r["response"] == s["response"] and r["response_ids"] == s["response_ids"]
               for r, s in zip(results, records))


def arguments(extra=()):
    return build_parser().parse_args(["--input", "images", "--output-dir", "out", "--model-name", "base", *extra])


SPAN_ARGS = ["--spancalib-model-root", "models", "--spancalib-python", sys.executable,
             "--feedback-routing", "split_nll_kl"]


def test_valid_span_and_existing_faithscore_configurations():
    _validate_feedback_args(arguments(SPAN_ARGS))
    _validate_feedback_args(arguments(["--verifier-model", "judge"]))


@pytest.mark.parametrize("extra", [
    [], ["--spancalib-python", "python"], ["--spancalib-model-root", "models"],
    SPAN_ARGS + ["--verifier-model", "judge"],
    SPAN_ARGS + ["--canonicalize-uncertainty"],
    SPAN_ARGS + ["--decomposer-model", "api-model"],
    SPAN_ARGS + ["--share-verifier-backbone"],
    SPAN_ARGS + ["--verifier-batch-size", "4"],
])
def test_incompatible_or_missing_feedback_configuration_fails_early(extra):
    with pytest.raises(ValueError):
        _validate_feedback_args(arguments(extra))


def test_span_launch_uses_local_worker_and_explicit_pure_kl_without_api(tmp_path, monkeypatch):
    from run import train_faithscore_online as entry
    from mvpg_run.claim_feedback import spancalib_online, faithscore_runtime, online_training, training
    source = tmp_path / "images.jsonl"
    source.write_text(json.dumps(dict(id="one", image="one.jpg", question="Describe.")) + "\n")
    observed = {}
    class Worker:
        configuration = {"test": "spancalib"}
        def __init__(self, *args, **kwargs):
            observed["worker"] = True
        def __enter__(self):
            return self
        def close(self):
            observed["closed"] = True
    def forbidden(*args, **kwargs):
        raise AssertionError("FaithScore/API path was used")
    def train(backend, records, feedback, output_dir, **kwargs):
        assert isinstance(feedback, Worker)
        assert kwargs["retention_objective"] == "reference_kl"
        assert kwargs["batch_update_schedule"] == "per_sample_routed"
        assert kwargs["rollout_batch_size"] == 4
        assert kwargs["config"]["span_feedback"] == Worker.configuration
        assert "verifier_model" not in kwargs["config"]
        assert str(Path("mvpg_run/claim_feedback/spancalib_online.py")) in kwargs["config"]["source_sha256"]
        return dict(status="test_completed")
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None))
    monkeypatch.setattr(training, "seed_everything", lambda seed: None)
    monkeypatch.setattr(spancalib_online, "OnlineSpanCalib", Worker)
    monkeypatch.setattr(faithscore_runtime, "make_feedback", forbidden)
    monkeypatch.setattr(entry, "make_backend", lambda args: object())
    monkeypatch.setattr(online_training, "train_online", train)
    assert entry.main(["--input", str(source), "--output-dir", str(tmp_path / "out"),
        "--model-name", "base", "--expected-images", "1", *SPAN_ARGS,
        "--rollout-batch-size", "4", "--batch-update-schedule", "per_sample_routed",
        "--retention-objective", "reference_kl"]) == 0
    assert observed == dict(worker=True, closed=True)
