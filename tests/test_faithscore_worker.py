import io
import json
import sys

import pytest

from mvpg_run.claim_feedback.faithscore_worker import FaithScoreVerifierProcess, serve


def test_worker_forwards_original_verifier_inputs_and_predictions_unchanged():
    captured = []
    prediction = {"label": "supported", "raw_answer": "Yes.", "response_ids": [1, 2],
                  "paper_legacy_label": "supported", "protocol": "original-protocol"}

    class Verifier:
        def __init__(self, model_name, **kwargs):
            self.model_name, self.max_new_tokens = model_name, kwargs["max_new_tokens"]
            captured.append((model_name, kwargs))

        def verify_batch(self, items, *, batch_size):
            captured.append((items, batch_size))
            return [prediction for _ in items]

    items = [["/images/one.jpg", "question ignored by original verifier", "Two red signs."]]
    stream = io.StringIO(json.dumps(dict(op="verify_batch", request_id=7, items=items, batch_size=4)) + "\n")
    output = io.StringIO()
    config = dict(model_name="13b", device="cuda", precision="bf16", max_new_tokens=64)
    serve(config, stream, output, verifier_factory=Verifier)
    messages = [json.loads(line) for line in output.getvalue().splitlines()]
    assert messages == [dict(type="ready", model_name="13b", max_new_tokens=64),
                        dict(type="predictions", request_id=7, predictions=[prediction])]
    assert captured == [("13b", dict(device="cuda", precision="bf16", max_new_tokens=64)), (items, 4)]


FAKE_WORKER = '''
import argparse,json,sys,time
p=argparse.ArgumentParser()
p.add_argument('--model-name');p.add_argument('--device');p.add_argument('--precision');p.add_argument('--max-new-tokens',type=int)
a=p.parse_args()
print('loading-model diagnostic',file=sys.stderr,flush=True)
if a.model_name=='badstartup':
 print('unexpected stdout log',flush=True)
 sys.exit(0)
print(json.dumps(dict(type='ready',model_name=a.model_name,max_new_tokens=a.max_new_tokens)),flush=True)
for line in sys.stdin:
 x=json.loads(line)
 if a.model_name=='timeout': time.sleep(60)
 if a.model_name=='failure':
  print(json.dumps(dict(type='error',error='RuntimeError: synthetic model failure')),flush=True)
  sys.exit(1)
 rid=x['request_id']+(1 if a.model_name=='wrongid' else 0)
 print(json.dumps(dict(type='predictions',request_id=rid,predictions=[dict(raw_answer=i[2],label='supported') for i in x['items']])),flush=True)
'''


def proxy(tmp_path, model="ok", **kwargs):
    script = tmp_path / "worker.py"
    script.write_text(FAKE_WORKER)
    return FaithScoreVerifierProcess(model, python_executable=sys.executable,
        worker_script=script, log_path=tmp_path / "worker.log", **kwargs)


def test_persistent_proxy_preserves_order_batch_and_shuts_down(tmp_path):
    verifier = proxy(tmp_path)
    process = verifier._process
    try:
        assert verifier.verify_batch([], batch_size=4) == []
        items = [(tmp_path / "image.jpg", "question", claim) for claim in ["First claim.", "第二条声明。"]]
        predictions = verifier.verify_batch(items, batch_size=4)
        assert [item["raw_answer"] for item in predictions] == [x[2] for x in items]
        assert verifier("image", "question", "Third.")["raw_answer"] == "Third."
        assert verifier._process.pid == verifier.worker_pid == process.pid
    finally:
        verifier.close()
    verifier.close()
    assert process.poll() is not None
    assert "loading-model diagnostic" in (tmp_path / "worker.log").read_text()
    with pytest.raises(RuntimeError, match="closed"):
        verifier("image", "question", "Fourth.")


@pytest.mark.parametrize("model,match", [("failure", "synthetic model failure"), ("wrongid", "mismatched prediction")])
def test_worker_failure_and_wrong_identity_close_process(tmp_path, model, match):
    verifier = proxy(tmp_path, model)
    with pytest.raises(RuntimeError, match=match):
        verifier("image", "question", "Fact.")
    assert verifier._process.poll() is not None


def test_worker_timeout_is_bounded_and_kills_busy_process(tmp_path):
    verifier = proxy(tmp_path, "timeout", request_timeout=.05)
    with pytest.raises(TimeoutError, match="bounded response timeout"):
        verifier("image", "question", "Fact.")
    assert verifier._process.poll() is not None


def test_worker_protocol_noise_is_not_silently_accepted(tmp_path):
    with pytest.raises(RuntimeError, match="Malformed FaithScore"):
        proxy(tmp_path, "badstartup")
