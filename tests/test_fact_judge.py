"""Full-fact scope, compact transport, exact IDs and retry accounting."""
import copy
import json
from urllib import error

import pytest

from mvpg_run.claim_feedback import fact_judge as f


def claims(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    source = "Two red cars stand beside a tree."
    return [
        {"claim_id": "long-canonical-1", "claim_text": "There are two cars.",
         "image": str(image), "type": "count", "context": source},
        {"claim_id": "long-canonical-2", "claim_text": "The two cars are red.",
         "image": str(image), "type": "attribute", "context": source},
        {"claim_id": "long-canonical-3", "claim_text": "The cars are beside a tree.",
         "image": str(image), "type": "relation"},
    ]


class Response:
    def __init__(self, body):
        self.body = body
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def read(self):
        return self.body.encode("utf-8")


def response(ids, *, finish="stop", content=None, request_id="request-1"):
    return Response(json.dumps({
        "id": request_id, "model": "actual-model", "usage": {"total_tokens": 70},
        "choices": [{"finish_reason": finish, "message": {
            "content": content or json.dumps({"results": [
                [cid, "U", "Cars are partly occluded."] for cid in ids]})}}],
    }))


def test_compact_payload_preserves_full_facts_and_deduplicates_context(tmp_path):
    rows = claims(tmp_path)
    for row in rows:
        row.update(scores={"dino_max": -99}, judge_label="unsupported",
                   response="DO NOT SEND THIS COMPLETE GENERATED ANSWER",
                   source_provenance={"old_rule": "negative"})
    encoded, mapping = f.encode_request_claims(rows)
    payload = f.judge_payload(encoded, model="vision", thinking="disabled")
    text_block, image_block = payload["messages"][1]["content"]
    visible = json.loads(text_block["text"])
    assert len(visible["context"]) == 1
    assert visible["claims"] == [
        ["c0001", "There are two cars.", "s1"],
        ["c0002", "The two cars are red.", "s1"],
        ["c0003", "The cars are beside a tree."],
    ]
    assert image_block["image_url"]["url"].startswith("data:image/png;base64,")
    assert image_block["image_url"]["detail"] == "original"
    assert payload["thinking"] == {"type": "disabled"}
    assert mapping == {f"c{i:04d}": row["claim_id"] for i, row in enumerate(rows, 1)}
    for forbidden in ["dino_max", "unsupported", "GENERATED ANSWER", "old_rule"]:
        assert forbidden not in text_block["text"]
    assert rows[0]["claim_id"] == "long-canonical-1"  # no caller mutation
    assert "attributes, counts and relations" in f.FACT_PROMPT
    assert "not F" in f.FACT_PROMPT
    assert len(f.FACT_PROMPT.split()) < 100


def test_payload_rejects_mixed_actual_images_and_empty_claims(tmp_path):
    rows = claims(tmp_path)
    rows[1]["image"] = str(tmp_path / "other.png")
    with pytest.raises(ValueError, match="one actual image"):
        f.judge_payload(rows, model="vision")
    for value in [[], [dict(rows[0], claim_text=" ")],
                  [dict(rows[0], context={"source": "text"})]]:
        with pytest.raises(ValueError):
            f.judge_payload(value, model="vision")
    with pytest.raises(ValueError, match="unique"):
        f.encode_request_claims([rows[0], rows[0]])


def test_strict_parser_reorders_without_rewriting_facts_or_labels():
    raw = {"results": [["c2", "F", "Only one car is visible."],
                       ["c1", "S", "The car is red."],
                       ["c3", "U", "Small occluded object cannot be identified."]]}
    rows = f.parse_judgments(json.dumps(raw), ["c1", "c2", "c3"])
    assert [row["claim_id"] for row in rows] == ["c1", "c2", "c3"]
    assert [row["label"] for row in rows] == ["supported", "unsupported", "uncertain"]


@pytest.mark.parametrize("value", [
    {"results": []},
    {"results": [["a", "S", "Visible."], ["a", "F", "Absent."]]},
    {"results": [["a", "S", "Visible."], ["c", "F", "Absent."]]},
    {"results": [["a", "supported", "Visible."], ["b", "F", "Absent."]]},
    {"results": [["a", "S", ""], ["b", "F", "Absent."]]},
    {"results": [["a", "S", "one two three four five six seven eight nine ten eleven"],
                 ["b", "F", "Absent."]]},
    {"results": [["a", "S", "Visible.", "extra"], ["b", "F", "Absent."]]},
    {"results": [["a", "S", "Visible."], ["b", "F", "Absent."]], "other": []},
    {"results": [{"id": "a", "label": "S", "evidence": "Visible."},
                 ["b", "F", "Absent."]]},
])
def test_bad_ids_labels_evidence_or_structure_never_become_labels(value):
    with pytest.raises(ValueError):
        f.parse_judgments(json.dumps(value), ["a", "b"])


def test_judge_image_restores_canonical_ids_and_keeps_raw_aliases(tmp_path):
    rows = claims(tmp_path)
    seen = []
    def opener(req, **kwargs):
        seen.append(json.loads(req.data))
        return response(["c0003", "c0002", "c0001"])
    result = f.judge_image(rows, model="vision", endpoint="https://judge.test/v1/chat/completions",
                           api_key="secret-not-in-artifacts", opener=opener)
    assert [row["claim_id"] for row in result["judgments"]] == [row["claim_id"] for row in rows]
    assert [row["judge_request_claim_id"] for row in result["judgments"]] == ["c0001", "c0002", "c0003"]
    assert json.loads(result["judge_raw_text"])["results"][0][0] == "c0003"
    assert result["judge_usage"] == {"total_tokens": 70}
    assert result["judge_protocol"] == f.PROTOCOL
    assert len(result["judge_prompt_sha256"]) == 64
    assert result["judge_error"] is None
    assert "secret-not-in-artifacts" not in json.dumps(result)
    assert len(seen) == 1


def test_malformed_response_usage_is_retained_when_retry_succeeds():
    attempts = []
    def opener(req, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            return response(["a"], content='{"results":[]}', request_id="malformed")
        return response(["a"], request_id="success")
    result = f.ask_image({}, "https://judge.test", "key", ["a"], max_retries=1,
                         opener=opener, sleep=lambda _: None)
    assert result["judgments"][0]["label"] == "uncertain"
    assert result["judge_request_attempts"] == 2
    assert [entry["judge_request_id"] for entry in result["judge_attempt_log"]] == ["malformed", "success"]
    assert sum(entry["judge_usage"]["total_tokens"] for entry in result["judge_attempt_log"]) == 140
    assert result["judge_attempt_log"][0]["judge_error"] == "ValueError"


def test_transport_retries_429_and_permanent_client_failure_stops():
    attempts = []
    def busy(req, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise error.HTTPError(req.full_url, 429, "busy", {}, None)
        return response(["a"])
    result = f.ask_image({}, "https://judge.test", "key", ["a"], opener=busy,
                         max_retries=1, sleep=lambda _: None)
    assert result["judge_error"] is None and result["judge_request_attempts"] == 2
    assert result["judge_attempt_log"][0]["judge_error"] == "HTTP 429"
    def denied(*args, **kwargs):
        raise error.HTTPError("https://judge.test", 401, "private-error-body", {}, None)
    result = f.ask_image({}, "https://judge.test", "key", ["a"], opener=denied,
                         max_retries=3, sleep=lambda _: pytest.fail("must stop"))
    assert result["judgments"] is None and result["judge_fatal_error"]
    assert result["judge_request_attempts"] == 1
    assert "private-error-body" not in json.dumps(result)


def test_truncation_is_not_an_uncertain_or_negative_label():
    result = f.ask_image({}, "https://judge.test", "key", ["a"], max_retries=0,
                         opener=lambda *args, **kwargs: response(["a"], finish="length"))
    assert result["judgments"] is None and result["judge_error"] == "ValueError"
    assert result["judge_attempt_log"][0]["judge_usage"] == {"total_tokens": 70}
