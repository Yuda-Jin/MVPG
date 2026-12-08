"""Offline cache tests need only stdlib/pytest; torch tests import it lazily."""
import copy
import json
from pathlib import Path

import pytest

from mvpg_run.claim_feedback.backends import CharacterTokenizer
from mvpg_run.claim_feedback.data import validate_record
from mvpg_run.claim_feedback.offline_feedback import (
    CORPUS_SCHEMA, FrozenCorpus, FrozenFeedback, ReplayBackend,
    compute_token_alignment, file_sha256, source_records,
)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def fixture_feedback(record):
    if record["id"] == "3":
        return None
    result = dict(record, claims=[
        {"id": "a", "text": "a", "kind": "attribute", "label": "+", "weight": 1.,
         "source_spans": [[0, 1]]},
        {"id": "b", "text": "b", "kind": "attribute",
         "label": "-" if record["id"] == "1" else "+", "weight": 1.,
         "source_spans": [[1, 2]]}])
    if record["id"] == "2":
        result["metadata"] = {"decomposition": {"rejected": [{"text": "unverified"}]}}
    return validate_record(result)


def build_corpus(root):
    root.mkdir(parents=True)
    inputs = root / "images.jsonl"
    raw = [{"id": str(i), "image": f"{i}.jpg", "question": "Describe"} for i in range(4)]
    inputs.write_text("".join(json.dumps(row) + "\n" for row in raw), encoding="utf-8")
    sources = source_records(inputs, expected_images=4)
    rows = []
    for index, source in enumerate(sources):
        generated = dict(source, response="ab", response_ids=[97, 98])
        feedback = fixture_feedback(generated)
        rows.append({"source_index": index, "id": source["id"], "generated": generated,
            "feedback": feedback,
            "token_alignment": compute_token_alignment(CharacterTokenizer(), feedback)})
    corpus = root / "corpus"
    corpus.mkdir()
    records = corpus / "records.jsonl"
    records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = {"schema": CORPUS_SCHEMA, "status": "completed", "image_count": 4,
        "input": str(inputs.resolve()), "input_sha256": file_sha256(inputs),
        "model_name": str((root / "base").resolve()), "verifier_model": str((root / "judge").resolve()),
        "precision": "bf16", "records_file": "records.jsonl", "records_sha256": file_sha256(records),
        "generation": {"max_new_tokens": 256, "temperature": 0.7, "top_p": 0.9,
                       "batch_size": 4, "seed": 42},
        "feedback_protocol": {"kind": "test_faithscore"}, "source_sha256": {"collector": "test"}}
    dump(corpus / "manifest.json", manifest)
    return corpus, inputs


def load(root):
    directory, inputs = build_corpus(root)
    corpus = FrozenCorpus(directory, inputs, expected_images=4)
    corpus.validate_alignments(CharacterTokenizer())
    return corpus


def rewrite_rows(corpus, callback):
    records = corpus / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]
    callback(rows)
    records.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    manifest["records_sha256"] = file_sha256(records)
    dump(corpus / "manifest.json", manifest)


class NeverGenerate:
    tokenizer = CharacterTokenizer()

    def generate(self, *args, **kwargs):
        raise AssertionError("The student must never generate offline training samples")

    generate_batch = generate


def test_cache_two_epochs_are_identical_without_student_generation(tmp_path):
    corpus = load(tmp_path / "frozen")
    actor = ReplayBackend(NeverGenerate(), corpus)
    feedback = FrozenFeedback(corpus)
    expected = actor.generate_batch(corpus.records)
    labels = feedback.feedback_batch(expected)
    for _ in range(2):
        generated = actor.generate_batch(corpus.records)
        observed = feedback.feedback_batch(generated)
        assert generated == expected
        assert observed == labels
        # Mutations made by downstream code must never alter the sealed cache.
        generated[0]["response_ids"].clear()
        observed[0]["claims"][0]["label"] = "-"
    assert actor.generate(corpus.records[0]) == expected[0]
    assert feedback.feedback_batch(expected) == labels
    assert labels[3] is None
    assert labels[2]["metadata"]["decomposition"]["rejected"]
    assert feedback.protocol["original_feedback_protocol"] == {"kind": "test_faithscore"}
    assert feedback.protocol["offline"]["fresh_rollouts"] == 4
    assert corpus.provenance["fresh_rollouts_during_student_training"] == 0


@pytest.mark.parametrize("field,value", [("image", "other.jpg"), ("question", "Different prompt"),
                                         ("response", "precomputed"), ("id", "missing")])
def test_replay_rejects_changed_source_identity(tmp_path, field, value):
    corpus = load(tmp_path / "frozen")
    source = corpus.records[0]
    source[field] = value
    with pytest.raises(ValueError, match="Replay source"):
        corpus.generated(source)


def test_replay_rejects_changed_response_or_token_ids(tmp_path):
    corpus = load(tmp_path / "frozen")
    for field, value in (("response", "aa"), ("response_ids", [97, 97])):
        generated = corpus.generated(corpus.records[0])
        generated[field] = value
        with pytest.raises(ValueError, match="frozen response"):
            corpus.feedback(generated)


def test_replay_requires_alignment_preflight(tmp_path):
    directory, inputs = build_corpus(tmp_path / "frozen")
    corpus = FrozenCorpus(directory, inputs, expected_images=4)
    with pytest.raises(ValueError, match="Validate frozen token alignments"):
        ReplayBackend(NeverGenerate(), corpus)


def test_source_file_or_record_hash_tampering_is_rejected(tmp_path):
    directory, inputs = build_corpus(tmp_path / "source")
    inputs.write_text(inputs.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="input_sha256"):
        FrozenCorpus(directory, inputs, expected_images=4)
    directory, inputs = build_corpus(tmp_path / "record")
    (directory / "records.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="records_sha256"):
        FrozenCorpus(directory, inputs, expected_images=4)


@pytest.mark.parametrize("change", ["image", "question", "token_ids", "index", "id", "no_ids"])
def test_structurally_rehashed_invalid_cache_is_rejected(tmp_path, change):
    directory, inputs = build_corpus(tmp_path / "frozen")
    def mutate(rows):
        if change in ("image", "question"):
            rows[0]["generated"][change] = "different"
        elif change == "token_ids":
            rows[0]["feedback"]["response_ids"] = [98, 97]
        elif change == "no_ids":
            del rows[0]["generated"]["response_ids"]
        else:
            rows[0]["source_index" if change == "index" else "id"] = 1
    rewrite_rows(directory, mutate)
    with pytest.raises(ValueError):
        FrozenCorpus(directory, inputs, expected_images=4)


def test_cached_mask_mismatch_is_rejected_before_training(tmp_path):
    directory, inputs = build_corpus(tmp_path / "frozen")
    rewrite_rows(directory, lambda rows: rows[1]["token_alignment"]["units"][1].update(label="+"))
    corpus = FrozenCorpus(directory, inputs, expected_images=4)
    with pytest.raises(ValueError, match="token alignment changed"):
        corpus.validate_alignments(CharacterTokenizer())


def test_unknown_rejected_and_failed_feedback_remain_distinct(tmp_path):
    directory, inputs = build_corpus(tmp_path / "frozen")
    def make_unknown(rows):
        rows[0]["feedback"]["claims"][1]["label"] = "?"
        rows[0]["token_alignment"] = compute_token_alignment(CharacterTokenizer(), rows[0]["feedback"])
    rewrite_rows(directory, make_unknown)
    corpus = FrozenCorpus(directory, inputs, expected_images=4)
    corpus.validate_alignments(CharacterTokenizer())
    values = FrozenFeedback(corpus).feedback_batch([corpus.generated(row) for row in corpus.records])
    assert values[0]["claims"][1]["label"] == "?"
    assert values[2]["metadata"]["decomposition"]["rejected"]
    assert values[3] is None


def test_alignment_error_is_replayed_only_if_reproduced(tmp_path):
    directory, inputs = build_corpus(tmp_path / "frozen")
    def bad_sample(rows):
        # A sampled sequence that does not decode to the stored response is
        # retained as the same explicit alignment skip, never re-encoded.
        rows[1]["generated"]["response_ids"] = [97, 97]
        rows[1]["feedback"]["response_ids"] = [97, 97]
        rows[1]["token_alignment"] = compute_token_alignment(CharacterTokenizer(), rows[1]["feedback"])
    rewrite_rows(directory, bad_sample)
    corpus = FrozenCorpus(directory, inputs, expected_images=4)
    assert corpus.validate_alignments(CharacterTokenizer())["alignment_failed"] == 1
    rewrite_rows(directory, lambda rows: rows[1]["token_alignment"].update(error="invented skip"))
    corpus = FrozenCorpus(directory, inputs, expected_images=4)
    with pytest.raises(ValueError, match="token alignment changed"):
        corpus.validate_alignments(CharacterTokenizer())


def test_path_escape_and_pending_corpus_are_rejected(tmp_path):
    directory, inputs = build_corpus(tmp_path / "frozen")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["records_file"] = "../images.jsonl"
    dump(manifest_path, manifest)
    with pytest.raises(ValueError, match="escapes"):
        FrozenCorpus(directory, inputs, expected_images=4)
    manifest["status"] = "running"
    dump(manifest_path, manifest)
    with pytest.raises(ValueError, match="completed"):
        FrozenCorpus(directory, inputs, expected_images=4)


def test_cli_uses_current_per_sample_pure_kl_control_and_binds_corpus(tmp_path):
    from run.train_faithscore_offline import build_parser, training_configuration, validate_configuration
    corpus = load(tmp_path / "frozen")
    manifest = corpus.manifest
    args = build_parser().parse_args(["--input", str(corpus.input_path), "--corpus", str(corpus.directory),
        "--output-dir", str(tmp_path / "train"), "--model-name", manifest["model_name"],
        "--verifier-model", manifest["verifier_model"], "--expected-images", "4",
        "--init-checkpoint", str(tmp_path / "sealedzero")])
    validate_configuration(args, corpus)
    config = training_configuration(args, corpus)
    assert config["counter_unit"] == "fixed_example_presentations"
    assert config["offline_feedback"]["records_sha256"] == corpus.records_sha256
    assert config["offline_feedback"]["manifest_sha256"] == corpus.manifest_sha256
    assert args.max_attempts == 10000
    assert args.retention_objective == "reference_kl"
    assert args.batch_update_schedule == "per_sample_routed"
    assert args.optimizer == "adamw" and args.lr == 0.002
    assert config["verifier_execution"] == "offline_frozen_faithscore_replay_v1"
    args.init_checkpoint = None
    with pytest.raises(ValueError, match="zero-update"):
        validate_configuration(args, corpus)


def make_torch_backend(*, disallow_generation=False):
    # Kept local so cache-integrity tests can run on hosts without working torch.
    from test_faithscore_online_training import Backend
    class FixedBackend(Backend):
        def generate(self, record, **kwargs):
            if disallow_generation:
                raise AssertionError("Unexpected offline student generation")
            return super().generate(record, **kwargs)

        def generate_batch(self, records, **kwargs):
            return [self.generate(record, **kwargs) for record in records]

        def token_nll_and_reference_kl(self, record, ids, **kwargs):
            return self.token_nll(record, ids, **kwargs), self.model.weight[0].square()
    return FixedBackend()


def run_torch_training(backend, corpus, root, *, replay=True, resume=None):
    from mvpg_run.claim_feedback.online_training import train_online
    class FixedFeedback:
        protocol = {"kind": "test_faithscore"}

        def feedback_batch(self, records):
            return [fixture_feedback(record) for record in records]

    return train_online(ReplayBackend(backend, corpus) if replay else backend, corpus.records,
        FrozenFeedback(corpus) if replay else FixedFeedback(), root,
        max_attempts=8, budget_unit="attempts", checkpoint_every_attempts=4,
        feedback_routing="split_nll_kl", positive_objective="nll", retention_objective="reference_kl",
        optimizer_name="adamw", rollout_batch_size=4, batch_update_schedule="per_sample_routed",
        lr=.01, max_update_norm=.01, audit_loss_change=True, routing_window_size=4,
        config={"offline_feedback": corpus.provenance} if replay else {}, resume=resume)


def test_torch_replay_matches_online_updates_for_identical_fixed_data(tmp_path):
    import torch
    corpus = load(tmp_path / "frozen")
    online = make_torch_backend()
    offline = make_torch_backend(disallow_generation=True)
    online_result = run_torch_training(online, corpus, tmp_path / "online", replay=False)
    offline_result = run_torch_training(offline, corpus, tmp_path / "offline")
    assert online_result["counts"] == offline_result["counts"]
    assert online_result["routing_counts"] == offline_result["routing_counts"]
    assert offline_result["counts"] == dict(attempted=8, updated=4, skipped=4, optimizer_steps=4)
    assert torch.equal(online.model.weight, offline.model.weight)
    assert not offline.generations
    rows = [json.loads(line) for line in (tmp_path / "offline" / "steps.jsonl").read_text().splitlines()]
    assert [row["record_id"] for row in rows[:4]] != [row["record_id"] for row in rows[4:]]
    assert {row["reason"] for row in rows if row["skipped"]} == {"unverified_rejected_claims", "feedback_failed"}
    for row in rows:
        if not row["skipped"]:
            assert row["update_branch"] == ("retention" if row["record_id"] == "0" else "correction")


def test_torch_resume_rejects_resealed_changed_corpus(tmp_path):
    corpus = load(tmp_path / "frozen")
    run_torch_training(make_torch_backend(disallow_generation=True), corpus, tmp_path / "train")
    # Valid new feedback and corresponding masks/hash are a new experimental
    # dataset, not a compatible checkpoint recovery.
    def relabel(rows):
        rows[1]["feedback"]["claims"][1]["label"] = "+"
        rows[1]["token_alignment"] = compute_token_alignment(CharacterTokenizer(), rows[1]["feedback"])
    rewrite_rows(corpus.directory, relabel)
    changed = FrozenCorpus(corpus.directory, corpus.input_path, expected_images=4)
    changed.validate_alignments(CharacterTokenizer())
    with pytest.raises(ValueError, match="unchanged protocol"):
        run_torch_training(make_torch_backend(disallow_generation=True), changed, tmp_path / "train", resume="auto")


def test_torch_checkpoint_resume_keeps_identical_frozen_training(tmp_path):
    import torch
    corpus = load(tmp_path / "frozen")
    uninterrupted = make_torch_backend(disallow_generation=True)
    result = run_torch_training(uninterrupted, corpus, tmp_path / "train")
    # Resume explicitly from the sealed first-epoch checkpoint. This exercises
    # cached replay, optimizer/RNG restoration and a fresh second-epoch shuffle.
    checkpoints = list((tmp_path / "train").glob("checkpoint-*/online_state.json"))
    first = next(path.parent for path in checkpoints if json.loads(path.read_text())["counts"]["attempted"] == 4)
    resumed = make_torch_backend(disallow_generation=True)
    recovered = run_torch_training(resumed, corpus, tmp_path / "train", resume=str(first))
    assert recovered["counts"] == result["counts"]
    assert torch.equal(resumed.model.weight, uninterrupted.model.weight)
    assert not resumed.generations
