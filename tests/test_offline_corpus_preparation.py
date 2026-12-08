import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from run.prepare_faithscore_offline import prepare_corpus


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(value) for value in ids)


class FrozenBackend:
    def __init__(self, fail_on_call=None):
        self.model = torch.nn.Linear(1, 1).requires_grad_(False)
        self.tokenizer = Tokenizer()
        self.calls = []
        self.fail_on_call = fail_on_call

    def generate_batch(self, sources, **kwargs):
        self.calls.append([row["id"] for row in sources])
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("generation interrupted")
        result = []
        for source in sources:
            response = "A dog " + str(torch.randint(0, 999999, ()).item())
            result.append(dict(source, response=response, response_ids=[ord(c) for c in response],
                               claims=[], generation=kwargs))
        return result


class Feedback:
    protocol = {"name": "toy_frozen_feedback_v1"}

    def __init__(self, fail_on_call=None, none_ids=()):
        self.calls = []
        self.fail_on_call = fail_on_call
        self.none_ids = set(none_ids)

    def feedback_batch(self, generated):
        self.calls.append([row["id"] for row in generated])
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("feedback interrupted")
        # The collector must restore generation RNG even if feedback consumes it.
        torch.rand(7)
        result = []
        for row in generated:
            if row["id"] in self.none_ids:
                result.append(None)
                continue
            feedback = copy.deepcopy(row)
            feedback["claims"] = [{"id": "dog", "text": "A dog is present.",
                "kind": "existence", "label": "-" if row["id"] == "0" else "+",
                "weight": .75, "source_spans": [[2, 5]]}]
            result.append(feedback)
        return result


def options(tmp_path, *, name="corpus", count=8):
    input_path = tmp_path / "input.jsonl"
    if not input_path.exists():
        input_path.write_text("".join(json.dumps({"id": str(i), "image": f"image-{i}.jpg",
            "question": "Describe the image."}) + "\n" for i in range(count)), encoding="utf-8")
    return SimpleNamespace(input=str(input_path), output_dir=str(tmp_path / name),
        expected_images=count, rollout_batch_size=4, max_new_tokens=256,
        temperature=.7, top_p=.9, seed=42, model_name="frozen-base",
        verifier_model="verifier-13b", precision="bf16", image_root=".",
        decomposition_batch_size=1, verifier_batch_size=4, positive_weight=1.,
        negative_weight=1., api_max_retries=3, api_timeout=120.,
        decomposition_max_tokens=4096, canonicalize_uncertainty=True,
        verifier_max_new_tokens=64, resume=None)


def rows(args):
    return [json.loads(line) for line in (Path(args.output_dir) / "records.jsonl").read_text(
        encoding="utf-8").splitlines()]


def test_freezes_exact_ids_units_and_failed_feedback(tmp_path):
    args = options(tmp_path)
    backend, feedback = FrozenBackend(), Feedback(none_ids={"3"})
    manifest = prepare_corpus(backend, feedback, args)
    result = rows(args)
    assert manifest["status"] == "completed"
    assert manifest["image_count"] == manifest["generated_count"] == 8
    assert manifest["verified_count"] == 7 and manifest["feedback_failed_count"] == 1
    assert [r["source_index"] for r in result] == list(range(8))
    assert result[3]["feedback"] is result[3]["token_alignment"] is None
    record = result[0]
    assert record["generated"]["response_ids"] == record["token_alignment"]["ids"]
    assert record["feedback"]["response"] == record["generated"]["response"]
    assert record["token_alignment"]["units"] == [
        {"claim_id": "dog", "label": "-", "weight": .75, "token_indices": [2, 3, 4]}]
    assert record["token_alignment"]["error"] is None
    assert not backend.model.training and not any(p.requires_grad for p in backend.model.parameters())
    # The separate training-side cache must accept exactly the produced contract.
    from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus
    corpus = FrozenCorpus(args.output_dir, args.input, expected_images=8)
    audit = corpus.validate_alignments(backend.tokenizer)
    assert audit["cache_masks_verified"] and audit["feedback_failed"] == 1
    assert audit["aligned_units"] == 7


def test_resume_reuses_generated_batch_and_rng_without_relabeling_frozen_batch(tmp_path):
    expected_args = options(tmp_path, name="expected", count=12)
    prepare_corpus(FrozenBackend(), Feedback(), expected_args)
    args = options(tmp_path, count=12)
    interrupted_backend, interrupted_feedback = FrozenBackend(), Feedback(fail_on_call=2)
    with pytest.raises(RuntimeError, match="feedback interrupted"):
        prepare_corpus(interrupted_backend, interrupted_feedback, args)
    root = Path(args.output_dir)
    assert (root / "batches/batch-000001/generated/seal.json").is_file()
    assert not (root / "batches/batch-000001/feedback").exists()
    assert not (root / "records.jsonl").exists()
    args.resume = "auto"
    recovered_backend, recovered_feedback = FrozenBackend(), Feedback()
    prepare_corpus(recovered_backend, recovered_feedback, args)
    assert len(recovered_backend.calls) == 1  # only third batch is generated
    assert len(recovered_feedback.calls) == 2  # frozen first batch is not relabeled
    assert recovered_feedback.calls[0] == interrupted_feedback.calls[1]
    assert rows(args) == rows(expected_args)


def test_completed_resume_has_no_generation_or_feedback_calls(tmp_path):
    args = options(tmp_path)
    first = prepare_corpus(FrozenBackend(), Feedback(), args)
    args.resume = "auto"
    backend, feedback = FrozenBackend(), Feedback()
    second = prepare_corpus(backend, feedback, args)
    assert second == first
    assert backend.calls == feedback.calls == []


def test_rejects_changed_input_or_preparation_source(tmp_path):
    args = options(tmp_path)
    source = tmp_path / "source.py"
    source.write_text("version = 1\n", encoding="utf-8")
    prepare_corpus(FrozenBackend(), Feedback(), args, source_files=[source])
    args.resume = "auto"
    source.write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="input, source files, models or settings changed"):
        prepare_corpus(FrozenBackend(), Feedback(), args, source_files=[source])
    source.write_text("version = 1\n", encoding="utf-8")
    path = Path(args.input)
    path.write_text(path.read_text(encoding="utf-8").replace("Describe", "Explain"), encoding="utf-8")
    with pytest.raises(ValueError, match="input, source files, models or settings changed"):
        prepare_corpus(FrozenBackend(), Feedback(), args, source_files=[source])


def test_incomplete_temporary_stage_is_not_read(tmp_path):
    args = options(tmp_path)
    with pytest.raises(RuntimeError, match="feedback interrupted"):
        prepare_corpus(FrozenBackend(), Feedback(fail_on_call=1), args)
    pending = Path(args.output_dir) / "batches/batch-000000/.feedback.pending-interrupted"
    pending.mkdir()
    (pending / "records.json").write_text("not complete JSON", encoding="utf-8")
    args.resume = "auto"
    prepare_corpus(FrozenBackend(), Feedback(), args)
    assert pending.exists()
    assert len(rows(args)) == 8


def test_feedback_may_not_rewrite_ids_or_response(tmp_path):
    class BadFeedback(Feedback):
        def feedback_batch(self, generated):
            result = super().feedback_batch(generated)
            result[0]["response"] += "."
            return result
    args = options(tmp_path)
    with pytest.raises(ValueError, match="Feedback changed"):
        prepare_corpus(FrozenBackend(), BadFeedback(), args)
    assert not (Path(args.output_dir) / "records.jsonl").exists()


def test_unalignable_response_is_preserved_as_explicit_error(tmp_path):
    class RewritingTokenizer(Tokenizer):
        def decode(self, ids, **kwargs):
            text = super().decode(ids, **kwargs)
            return "unexpected" if len(ids) == 1 else text
    backend = FrozenBackend()
    backend.tokenizer = RewritingTokenizer()
    args = options(tmp_path)
    prepare_corpus(backend, Feedback(), args)
    alignment = rows(args)[0]["token_alignment"]
    assert alignment["ids"] is alignment["units"] is alignment["alignment"] is None
    assert "rewrites decoded prefixes" in alignment["error"]


def test_rejects_trainable_generator(tmp_path):
    backend = FrozenBackend()
    backend.model.requires_grad_(True)
    with pytest.raises(ValueError, match="fully frozen original model"):
        prepare_corpus(backend, Feedback(), options(tmp_path))


def test_resume_rejects_corrupted_sealed_generation(tmp_path):
    args = options(tmp_path)
    with pytest.raises(RuntimeError, match="feedback interrupted"):
        prepare_corpus(FrozenBackend(), Feedback(fail_on_call=1), args)
    frozen = Path(args.output_dir) / "batches/batch-000000/generated/records.json"
    frozen.write_text(frozen.read_text(encoding="utf-8") + " ", encoding="utf-8")
    args.resume = "auto"
    backend, feedback = FrozenBackend(), Feedback()
    with pytest.raises(ValueError, match="stage file changed"):
        prepare_corpus(backend, feedback, args)
    assert backend.calls == feedback.calls == []
