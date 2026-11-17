"""Replay a sealed frozen-model corpus through the unchanged routed trainer.

Only generation and feedback are substituted. Losses, samplewise modulation,
reference KL, skipped records, optimizer state and checkpoint recovery remain
the responsibility of ``train_online``. This module has no torch dependency.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .backends import response_tokens
from .data import align_claims, read_jsonl, validate_record


CORPUS_SCHEMA = "mvpg_frozen_faithscore_corpus_v1"
SPAN_CORPUS_SCHEMA = "mvpg_frozen_spancalib_corpus_v1"
IDENTITY_FIELDS = ("id", "image", "question")
GENERATED_FIELDS = (*IDENTITY_FIELDS, "response", "response_ids")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value):
    """Compare offsets/tuples in their on-disk JSON representation."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def validate_span_protocol(protocol, model_root):
    """Require the same frozen detector and abstention contract as online training."""
    from .spancalib_verifier import PROTOCOL
    expected = dict(detector=PROTOCOL, input="image_question_original_response",
        negative_scope="fused_exact_source_spans", retention="both_detectors_unflagged",
        unresolved="tagger_only_or_ambiguous_quote_or_invalid_output",
        precision="bf16", max_new_tokens=512,
        batch_execution="sequential_whole_answers_preserving_rollout_order")
    if not isinstance(protocol, dict) or any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError("Frozen SpanCalib protocol differs from the online dual-branch contract")
    if not isinstance(protocol.get("model_root"), str) or Path(protocol["model_root"]).resolve() != Path(model_root).resolve():
        raise ValueError("Frozen SpanCalib model root differs")
    if not isinstance(protocol.get("worker_python"), str) or not protocol["worker_python"]:
        raise ValueError("Frozen SpanCalib worker provenance is missing")


def source_records(input_path, *, expected_images):
    """Build exactly the blank image/prompt input used by the online control."""
    raw = list(read_jsonl(input_path, validate=False))
    records = [validate_record({"id": str(row["id"]), "image": row["image"],
        "question": row["question"], "response": "", "claims": [],
        "metadata": row.get("metadata", {})}) for row in raw]
    if (len(records) != expected_images or not records
            or len({row["id"] for row in records}) != len(records)
            or len({row["image"] for row in records}) != len(records)):
        raise ValueError("Expected the configured number of unique source IDs and images")
    return records


def compute_token_alignment(tokenizer, feedback):
    """Freeze precisely the units used by the trainer, including failed alignment."""
    if feedback is None:
        return None
    # Never fall back to re-encoding cached text: the sampled token IDs matter.
    if "response_ids" not in feedback:
        raise ValueError("Frozen feedback must preserve generated response_ids")
    try:
        ids, offsets = response_tokens(tokenizer, feedback)
    except ValueError as exc:
        return {"ids": None, "units": None, "alignment": None, "error": str(exc)}
    # Match the trainer: only tokenizer recovery errors are committed skips;
    # malformed alignment data is fatal rather than silently converted to one.
    units, alignment = align_claims(feedback, offsets, allow_whole_claim_negative=True)
    return _json_value({"ids": ids, "units": units, "alignment": alignment, "error": None})


class FrozenCorpus:
    """Validated, private cache; every record leaving this object is a deep copy."""

    def __init__(self, directory, input_path, *, expected_images):
        self.directory = Path(directory).resolve()
        self.input_path = Path(input_path).resolve()
        self.manifest_path = self.directory / "manifest.json"
        self.manifest_sha256 = file_sha256(self.manifest_path)
        self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest = self._manifest
        if manifest.get("schema") not in {CORPUS_SCHEMA, SPAN_CORPUS_SCHEMA} or manifest.get("status") != "completed":
            raise ValueError("Offline training requires a completed frozen feedback corpus")
        if type(manifest.get("image_count")) is not int or manifest["image_count"] != expected_images:
            raise ValueError("Corpus image_count differs from expected_images")
        if Path(manifest.get("input", "")).resolve() != self.input_path:
            raise ValueError("Corpus input path differs from the original source manifest")
        self.input_sha256 = file_sha256(self.input_path)
        if manifest.get("input_sha256") != self.input_sha256:
            raise ValueError("Source input_sha256 mismatch")
        if not isinstance(manifest.get("feedback_protocol"), dict) or not manifest["feedback_protocol"]:
            raise ValueError("Corpus is missing its original feedback_protocol")
        if not isinstance(manifest.get("generation"), dict):
            raise ValueError("Corpus is missing its frozen generation configuration")
        family = manifest.get("student_family", "llava15")
        if family not in {"llava15", "qwen25_vl"}:
            raise ValueError("Corpus contains an unsupported student family")
        if family == "qwen25_vl":
            processor = manifest.get("qwen_processor")
            if (not isinstance(processor, dict)
                    or not {"min_pixels", "max_pixels", "chat_template_sha256", "attn_implementation"} <= processor.keys()
                    or not isinstance(manifest.get("student_runtime"), dict)
                    or not manifest["student_runtime"]):
                raise ValueError("Frozen Qwen corpus is missing native processor/runtime provenance")
            if manifest.get("qwen_sampling_overrides") != {"repetition_penalty": 1.0, "top_k": 50}:
                raise ValueError("Frozen Qwen corpus must preserve the online rollout sampling policy")
        identity_keys = ("model_name", "precision", "spancalib_model_root" if manifest["schema"] == SPAN_CORPUS_SCHEMA else "verifier_model")
        for key in identity_keys:
            if not isinstance(manifest.get(key), str) or not manifest[key]:
                raise ValueError(f"Corpus is missing {key}")
        if manifest["schema"] == SPAN_CORPUS_SCHEMA:
            if manifest.get("feedback_backend") != "spancalib_dual" or "verifier_model" in manifest:
                raise ValueError("Frozen SpanCalib corpus has contradictory verifier identity")
            validate_span_protocol(manifest["feedback_protocol"], manifest["spancalib_model_root"])
        if not isinstance(manifest.get("source_sha256"), dict) or not manifest["source_sha256"]:
            raise ValueError("Corpus is missing preparation source_sha256")
        relative = manifest.get("records_file")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError("records_file must be a relative file inside the corpus")
        self.records_path = (self.directory / relative).resolve()
        if not self.records_path.is_relative_to(self.directory):
            raise ValueError("records_file escapes the corpus directory")
        self.records_sha256 = file_sha256(self.records_path)
        if manifest.get("records_sha256") != self.records_sha256:
            raise ValueError("Corpus records_sha256 mismatch")
        self._sources = source_records(self.input_path, expected_images=expected_images)
        self._source_by_id = {row["id"]: row for row in self._sources}
        rows = list(read_jsonl(self.records_path, validate=False))
        if len(rows) != expected_images:
            raise ValueError("Frozen corpus record count differs from image_count")
        self._rows = {}
        for index, (row, source) in enumerate(zip(rows, self._sources)):
            if type(row.get("source_index")) is not int or row["source_index"] != index:
                raise ValueError("Frozen records must follow consecutive original source_index order")
            if row.get("id") != source["id"] or row["id"] in self._rows:
                raise ValueError("Frozen record ID differs from its source or is duplicated")
            generated = validate_record(row["generated"])
            self._assert_fields(generated, source, IDENTITY_FIELDS, "Frozen generated source identity")
            if "response_ids" not in generated or generated["claims"]:
                raise ValueError("Frozen generated records need original response_ids and no feedback claims")
            feedback = row.get("feedback")
            if "feedback" not in row or "token_alignment" not in row:
                raise ValueError("Frozen record must explicitly preserve feedback and token_alignment")
            if feedback is not None:
                feedback = validate_record(feedback)
                self._assert_fields(feedback, generated, GENERATED_FIELDS, "Frozen feedback generation")
            cached = row["token_alignment"]
            if feedback is None:
                if cached is not None:
                    raise ValueError("Failed feedback must have null token_alignment")
            elif not isinstance(cached, dict) or not {"ids", "units", "alignment", "error"} <= cached.keys():
                raise ValueError("Frozen feedback is missing token alignment fields")
            self._rows[row["id"]] = {"generated": generated, "feedback": feedback,
                                      "token_alignment": copy.deepcopy(cached)}
        self.alignment_validated = False

    @staticmethod
    def _assert_fields(actual, expected, fields, context):
        if any(key not in actual or actual[key] != expected.get(key) for key in fields):
            raise ValueError(f"{context} changed")

    @property
    def records(self):
        return copy.deepcopy(self._sources)

    @property
    def manifest(self):
        return copy.deepcopy(self._manifest)

    @property
    def provenance(self):
        return {"schema": self._manifest["schema"], "data_source": "offline_frozen_base",
            "counter_unit": "fixed_example_presentations", "fresh_rollouts": len(self._sources),
            "fresh_rollouts_during_student_training": 0,
            "corpus": str(self.directory), "manifest_sha256": self.manifest_sha256,
            "records_sha256": self.records_sha256, "input": str(self.input_path),
            "input_sha256": self.input_sha256,
            "feedback_recomputed_during_student_training": False}

    def assert_integrity(self):
        for path, expected in ((self.manifest_path, self.manifest_sha256),
                               (self.records_path, self.records_sha256),
                               (self.input_path, self.input_sha256)):
            if file_sha256(path) != expected:
                raise ValueError(f"Sealed offline input changed: {path.name}")

    def validate_alignments(self, tokenizer):
        """CPU preflight binds stored token masks to the student's tokenizer."""
        errors = failed_feedback = units = 0
        for source in self._sources:
            row = self._rows[source["id"]]
            actual = compute_token_alignment(tokenizer, row["feedback"])
            cached = row["token_alignment"]
            if actual is None:
                failed_feedback += 1
            else:
                if any(_json_value(cached[key]) != value for key, value in actual.items()):
                    raise ValueError(f"Frozen token alignment changed for record {source['id']}")
                if actual["error"] is not None:
                    errors += 1
                    if cached.get("offsets") is not None:
                        raise ValueError("Failed alignment must not contain cached offsets")
                else:
                    units += len(actual["units"])
                    if "offsets" in cached:
                        _, offsets = response_tokens(tokenizer, row["feedback"])
                        if cached["offsets"] != _json_value(offsets):
                            raise ValueError(f"Frozen token offsets changed for record {source['id']}")
        self.assert_integrity()
        self.alignment_validated = True
        return {"image_count": len(self._sources), "feedback_failed": failed_feedback,
                "alignment_failed": errors, "aligned_units": units, "cache_masks_verified": True}

    def generated(self, source):
        expected = self._source_by_id.get(str(source.get("id")))
        if expected is None or validate_record(source) != expected:
            raise ValueError("Replay source differs from sealed source image/prompt record")
        return copy.deepcopy(self._rows[expected["id"]]["generated"])

    def feedback(self, generated):
        row = self._rows.get(str(generated.get("id")))
        if row is None or validate_record(generated) != row["generated"]:
            raise ValueError("Replay generated record differs from the frozen response")
        return copy.deepcopy(row["feedback"])


class ReplayBackend:
    """Delegate learning to the student, but never delegate text generation."""

    def __init__(self, backend, corpus):
        if not corpus.alignment_validated:
            raise ValueError("Validate frozen token alignments before constructing ReplayBackend")
        self._backend = backend
        self._corpus = corpus

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def generate(self, record, **kwargs):
        return self._corpus.generated(record)

    def generate_batch(self, records, **kwargs):
        return [self._corpus.generated(record) for record in records]


class FrozenFeedback:
    def __init__(self, corpus):
        self._corpus = corpus

    @property
    def protocol(self):
        kind = ("frozen_spancalib_replay_v1" if self._corpus.manifest["schema"] == SPAN_CORPUS_SCHEMA
                else "frozen_faithscore_replay_v1")
        return {"kind": kind, "offline": self._corpus.provenance,
                "original_feedback_protocol": self._corpus.manifest["feedback_protocol"]}

    def __call__(self, generated):
        return self._corpus.feedback(generated)

    def feedback_batch(self, generated):
        return [self(row) for row in generated]
