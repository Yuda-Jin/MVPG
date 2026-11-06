"""Serial release evaluation must fail closed without using a GPU or network."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from run import supervise_released_baselines as supervisor


@pytest.fixture
def job(tmp_path, monkeypatch):
    args = SimpleNamespace(job_dir=tmp_path / "job", methods=["OPA-DPO", "HALVA"],
        model_base=tmp_path / "base", clip_dir=tmp_path / "clip", data_root=tmp_path / "data",
        env_file=tmp_path / ".env", batch_size=16)
    args.job_dir.mkdir()
    supervisor.dump(args.job_dir / "download_processes.json", [
        {"method": method, "pid": 100 + index} for index, method in enumerate(args.methods)])
    monkeypatch.setattr(supervisor, "source_identity", lambda: {"code": "sealed"})
    monkeypatch.setattr(supervisor, "process_alive", lambda pid: False)
    monkeypatch.setattr(supervisor, "gpu_available", lambda: True)
    monkeypatch.setattr(supervisor, "judge_configuration", lambda path: {
        "model": "diagnostic-judge", "endpoint": "https://example.test", "thinking": None})
    monkeypatch.setattr(supervisor.time, "sleep", lambda duration: None)
    return args


def ready(args, method):
    path = args.job_dir / "downloads" / method / "release_manifest.json"
    supervisor.dump(path, {"method": method, "revision": "a" * 40})
    return path


def completed_output(output, manifest, method, *, missing_stage=None):
    output = Path(output)
    release = {"method": method, "repository": "author/model", "revision": "a" * 40}
    judge = {"model": "diagnostic-judge", "endpoint": "https://example.test"}
    protocol = {"schema": supervisor.SCHEMA, "evaluation_mode": supervisor.MODE,
        "release": release, "judge": judge, "release_manifest_sha256": supervisor.file_hash(manifest)}
    supervisor.dump(output / "details/protocol.json", protocol)
    stages = {}
    for name in supervisor.REQUIRED_STAGES:
        if name == missing_stage:
            continue
        artifact = output / "details" / f"{name}.json"
        supervisor.dump(artifact, {"stage": name})
        stages["000000/" + name] = {"status": "completed",
            "outputs_sha256": {str(artifact): supervisor.file_hash(artifact)}}
    supervisor.dump(output / "details/status.json", {"status": "completed", "stages": stages})
    supervisor.dump(output / "results.json", {"schema": supervisor.SCHEMA,
        "evaluation_mode": supervisor.MODE, "status": "completed", "steps": None,
        "release": release, "judge": judge, "metrics": {key: .5 for key in supervisor.PAPER_METRICS}})


def fake_evaluators(monkeypatch, *, modes=None):
    modes = modes or {}
    calls = []
    active = []

    class Child:
        def __init__(self, command, **kwargs):
            assert not active, "Two GPU evaluator processes were started concurrently"
            self.method = Path(command[command.index("--release-manifest") + 1]).parent.name
            self.manifest = Path(command[command.index("--release-manifest") + 1])
            self.output = Path(command[command.index("--output-dir") + 1])
            self.pid = 500 + len(calls)
            calls.append(self.method)
            active.append(self.pid)

        def wait(self):
            mode = modes.get(self.method, "complete")
            completed_output(self.output, self.manifest, self.method,
                             missing_stage="object_score_gpt" if mode == "partial" else None)
            if mode == "malformed":
                (self.output / "results.json").write_text("{unfinished")
            active.remove(self.pid)
            return 9 if mode == "nonzero" else 0

    monkeypatch.setattr(supervisor.subprocess, "Popen", Child)
    return calls


@pytest.mark.parametrize("diagnostic", [None, {"error": "connection failed"}, "invalid-json"])
def test_failed_download_is_terminal_for_that_method_and_other_method_runs(job, monkeypatch, diagnostic):
    ready(job, "HALVA")
    if diagnostic is not None:
        path = job.job_dir / "downloads/OPA-DPO/download_error.json"
        if diagnostic == "invalid-json":
            path.parent.mkdir(parents=True)
            path.write_text("{broken")
        else:
            supervisor.dump(path, diagnostic)
    calls = fake_evaluators(monkeypatch)
    assert supervisor.supervise(job) == 1
    state = json.loads((job.job_dir / "job_status.json").read_text())
    assert state["status"] == "incomplete"
    assert state["methods"]["OPA-DPO"]["status"] == "download_failed"
    assert state["methods"]["HALVA"]["status"] == "completed"
    assert calls == ["HALVA"]


def test_gpu_busy_waits_before_launch_and_methods_run_serially(job, monkeypatch):
    for method in job.methods:
        ready(job, method)
    availability = iter([False, True, True])
    monkeypatch.setattr(supervisor, "gpu_available", lambda: next(availability))
    calls = fake_evaluators(monkeypatch)
    snapshots = []
    def waiting(duration):
        snapshots.append(json.loads((job.job_dir / "job_status.json").read_text())["status"])
        assert calls == []
    monkeypatch.setattr(supervisor.time, "sleep", waiting)
    assert supervisor.supervise(job) == 0
    assert snapshots == ["waiting_for_free_gpu"]
    assert calls == job.methods


def test_restarted_supervisor_waits_for_existing_child_even_before_gpu_allocation(job, monkeypatch):
    ready(job, "OPA-DPO")
    ready(job, "HALVA")
    supervisor.dump(job.job_dir / "job_status.json", {"schema": "mvpg_released_baselines_job_v1",
        "methods": {method: {"status": "evaluating" if index == 0 else "waiting_download"}
                    for index, method in enumerate(job.methods)}, "child_pid": 777})
    existing = iter([True, False])
    monkeypatch.setattr(supervisor, "process_alive", lambda pid: next(existing) if pid == 777 else False)
    calls = fake_evaluators(monkeypatch)
    waits = []
    def waiting(duration):
        waits.append(json.loads((job.job_dir / "job_status.json").read_text())["status"])
        assert calls == []
    monkeypatch.setattr(supervisor.time, "sleep", waiting)
    assert supervisor.supervise(job) == 0
    assert waits == ["waiting_for_existing_evaluator"]
    assert calls == job.methods


@pytest.mark.parametrize("mode", ["partial", "nonzero", "malformed"])
def test_runner_failure_or_incomplete_twelve_stage_result_is_never_completed(job, monkeypatch, mode):
    for method in job.methods:
        ready(job, method)
    calls = fake_evaluators(monkeypatch, modes={"OPA-DPO": mode})
    assert supervisor.supervise(job) == 1
    state = json.loads((job.job_dir / "job_status.json").read_text())
    assert state["methods"]["OPA-DPO"]["status"] == "evaluation_failed"
    assert state["methods"]["HALVA"]["status"] == "completed"
    assert calls == job.methods


@pytest.mark.parametrize("damage", ["artifact", "identity", "manifest", "steps", "judge", "metrics"])
def test_completion_requires_sealed_identity_artifacts_and_metrics(job, damage):
    manifest = ready(job, "OPA-DPO")
    output = job.job_dir / "evaluation/OPA-DPO"
    completed_output(output, manifest, "OPA-DPO")
    assert supervisor.evaluation_complete(output, manifest, "OPA-DPO")
    if damage == "artifact":
        (output / "details/qa_generate.json").write_text("edited")
    elif damage == "manifest":
        manifest.write_text("edited")
    else:
        path = output / "results.json"
        value = json.loads(path.read_text())
        if damage == "identity":
            value["release"]["method"] = "different"
        elif damage == "steps":
            del value["steps"]
        elif damage == "judge":
            value["judge"]["model"] = "different"
        else:
            value["metrics"].pop(supervisor.PAPER_METRICS[0])
        supervisor.dump(path, value)
    assert not supervisor.evaluation_complete(output, manifest, "OPA-DPO")


def arguments(args):
    return ["--job-dir", str(args.job_dir), "--model-base", str(args.model_base),
            "--clip-dir", str(args.clip_dir), "--data-root", str(args.data_root)]


def test_duplicate_job_is_locked_before_any_child_launch(job, monkeypatch):
    monkeypatch.setattr(supervisor, "supervise", lambda args: pytest.fail("Duplicate job entered supervision"))
    with supervisor.run_lock(job.job_dir):
        with pytest.raises(ValueError, match="Another evaluation"):
            supervisor.main(arguments(job))


@pytest.mark.parametrize("name", ["../escape", "..", ".", "x/y", "x\\y", "/absolute", "C:drive", "-x", "a b"])
def test_unsafe_method_names_are_rejected_before_job_writes(job, name):
    with pytest.raises(ValueError):
        supervisor.validate_methods([name])


def test_symlinked_job_artifact_cannot_escape_job_root(tmp_path):
    root, outside = tmp_path / "job", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "evaluation").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable on this host")
    with pytest.raises(ValueError, match="escapes"):
        supervisor.job_path(root.resolve(), "evaluation", "OPA-DPO")


@pytest.mark.parametrize("failure", [OSError("not installed"), supervisor.subprocess.TimeoutExpired("nvidia-smi", 15)])
def test_unavailable_gpu_probe_never_means_gpu_is_free(monkeypatch, failure):
    def broken(*args, **kwargs):
        raise failure
    monkeypatch.setattr(supervisor.subprocess, "run", broken)
    assert supervisor.gpu_available() is False


def test_completed_job_resumes_without_launching_again(job, monkeypatch):
    for method in job.methods:
        ready(job, method)
    calls = fake_evaluators(monkeypatch)
    assert supervisor.supervise(job) == 0
    assert supervisor.supervise(job) == 0
    assert calls == job.methods


def test_judge_drift_stops_before_evaluating_next_model(job, monkeypatch):
    for method in job.methods:
        ready(job, method)
    original = {"model": "judge-a", "endpoint": "https://example.test", "thinking": None}
    changed = dict(original, model="judge-b")
    configurations = iter([original, original, changed])
    monkeypatch.setattr(supervisor, "judge_configuration", lambda path: next(configurations))
    calls = fake_evaluators(monkeypatch)
    assert supervisor.supervise(job) == 2
    state = json.loads((job.job_dir / "job_status.json").read_text())
    assert state["status"] == "failed" and state["judge"] == original
    assert calls == ["OPA-DPO"]


def test_judge_metadata_contains_only_nonsecret_settings(monkeypatch, tmp_path):
    settings = {"GPT_MODEL": "judge-a", "OPENAI_ENDPOINT": "https://example.test/v1",
                "JUDGE_THINKING": "disabled", "key_present": True}
    monkeypatch.setattr(supervisor, "env_settings", lambda path: settings)
    assert supervisor.judge_configuration(tmp_path / ".env") == {
        "model": "judge-a", "endpoint": "https://example.test/v1", "thinking": "disabled"}
    settings["OPENAI_ENDPOINT"] = "https://user:private@example.test"
    with pytest.raises(ValueError, match="credentials"):
        supervisor.judge_configuration(tmp_path / ".env")
