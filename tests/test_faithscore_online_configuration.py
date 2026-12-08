from types import SimpleNamespace

import pytest

from run.train_faithscore_online import _validate_shared_verifier_args, build_parser


def test_shared_verifier_is_explicit_and_requires_identical_base_and_device(tmp_path):
    required = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
    assert not build_parser().parse_args(required).share_verifier_backbone
    assert build_parser().parse_args(required + ["--share-verifier-backbone"]).share_verifier_backbone
    base = dict(share_verifier_backbone=True, model_name=str(tmp_path / "base"),
                verifier_model=str(tmp_path / "judge"), device="cpu", verifier_device="cpu")
    with pytest.raises(ValueError, match="identical student base"):
        _validate_shared_verifier_args(SimpleNamespace(**base))
    base["verifier_model"] = str(tmp_path / "base" / ".." / "base")
    _validate_shared_verifier_args(SimpleNamespace(**base))
    base["verifier_device"] = "cuda:0"
    with pytest.raises(ValueError, match="same student and verifier device"):
        _validate_shared_verifier_args(SimpleNamespace(**base))
    base["share_verifier_backbone"] = False
    _validate_shared_verifier_args(SimpleNamespace(**base))


@pytest.mark.parametrize("phase", ["pilot", "train"])
def test_worker_startup_log_does_not_pollute_fresh_training_directory(tmp_path, monkeypatch, phase):
    import json
    import sys
    from pathlib import Path
    from run import train_faithscore_online as entry
    from mvpg_run.claim_feedback import faithscore_runtime, faithscore_worker, online_training, training

    source = tmp_path / "images.jsonl"
    source.write_text(json.dumps(dict(id="one", image="one.jpg", question="Describe.")) + "\n")
    output = tmp_path / phase
    observed = {}

    class RecordingWorker:
        def __init__(self, model_name, **kwargs):
            # Match the real subprocess proxy's eager log-directory creation,
            # which previously made the sealed trainer reject its fresh run.
            log = Path(kwargs["log_path"])
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("Worker started\n")
            observed["log"] = log

        def close(self):
            observed["closed"] = True

    def start_training(backend, records, feedback, output_dir, **kwargs):
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        assert list(directory.iterdir()) == [], "Worker polluted the new run before plan sealing"
        assert observed["log"].is_file()
        assert observed["log"] == directory.parent / (directory.name + ".verifier_worker.log")
        return {"status": "test_completed"}

    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None))
    monkeypatch.setattr(training, "seed_everything", lambda seed: None)
    monkeypatch.setattr(faithscore_worker, "FaithScoreVerifierProcess", RecordingWorker)
    monkeypatch.setattr(faithscore_runtime, "make_feedback", lambda args, verifier=None: verifier)
    monkeypatch.setattr(entry, "make_backend", lambda args: object())
    monkeypatch.setattr(online_training, "train_online", start_training)
    assert entry.main(["--input", str(source), "--output-dir", str(output),
                       "--model-name", "base", "--verifier-model", "judge",
                       "--verifier-python", sys.executable, "--expected-images", "1"]) == 0
    assert observed["closed"]
