import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from run import evaluate_released_baseline as released


def test_missing_judge_fails_before_loading_or_hashing_models():
    with pytest.raises(ValueError, match="benchmark judge"):
        released.make_protocol(SimpleNamespace(), {})


@pytest.fixture
def manifest(tmp_path):
    root = tmp_path / "official"
    root.mkdir()
    files = {}
    for name, content in {"config.json": "{}", "adapter_config.json": "{}", "adapter_model.bin": "weights"}.items():
        path = root / name
        path.write_text(content)
        files[name] = {"sha256": released.file_hash(path), "size": path.stat().st_size}
    value = {"schema": "mvpg_official_release_v1", "method": "HALVA", "model_family": "LLaVA-v1.5-7B",
        "format": "lora", "repository": "author/model", "revision": "a" * 40, "local_dir": str(root), "files": files}
    path = tmp_path / "release.json"
    released.retained.dump(path, value)
    return path, value


def test_release_seals_hashes_and_rejects_unmanifested_weights(manifest):
    path, value = manifest
    assert released.verify_release(path)["revision"] == "a" * 40
    extra = Path(value["local_dir"]) / "adapter_model.safetensors"
    extra.write_text("alternative")
    with pytest.raises(ValueError, match="Unsealed"):
        released.verify_release(path)
    extra.unlink()
    (Path(value["local_dir"]) / "adapter_model.bin").write_text("changed")
    with pytest.raises(ValueError, match="hash differs"):
        released.verify_release(path)


def test_official_lora_without_model_config_is_valid(manifest):
    path, value = manifest
    (Path(value["local_dir"]) / "config.json").unlink()
    del value["files"]["config.json"]
    released.retained.dump(path, value)
    assert released.verify_release(path)["format"] == "lora"


@pytest.mark.parametrize("damage", ["revision", "traversal", "lfs", "missing_adapter"])
def test_release_rejects_unverifiable_identity(manifest, damage):
    path, value = manifest
    if damage == "revision":
        value["revision"] = "main"
    elif damage == "traversal":
        value["files"]["../outside"] = {"sha256": "0" * 64, "size": 1}
    elif damage == "lfs":
        value["files"]["adapter_model.bin"]["published_lfs_sha256"] = "0" * 64
    else:
        del value["files"]["adapter_config.json"]
    released.retained.dump(path, value)
    with pytest.raises(ValueError):
        released.verify_release(path)


def test_full_release_requires_indexed_shards(manifest):
    path, value = manifest
    value["format"] = "full"
    root = Path(value["local_dir"])
    for name, text in {"model-00001-of-00002.safetensors": "weights", "tokenizer.model": "tokenizer",
                       "model.safetensors.index.json": json.dumps({"weight_map": {"a": "missing.safetensors"}})}.items():
        item = root / name
        item.write_text(text)
        value["files"][name] = {"sha256": released.file_hash(item), "size": item.stat().st_size}
    released.retained.dump(path, value)
    with pytest.raises(ValueError, match="omits indexed"):
        released.verify_release(path)


def test_base_and_vision_identity_require_weights_and_all_indexed_shards(tmp_path):
    model = tmp_path / "base"
    model.mkdir()
    (model / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="weights are missing"):
        released.model_files_identity(model)
    weight = model / "pytorch_model-00001-of-00002.bin"
    weight.write_text("one")
    index = model / "pytorch_model.bin.index.json"
    index.write_text(json.dumps({"weight_map": {"a": weight.name, "b": "missing.bin"}}))
    with pytest.raises(ValueError, match="Missing indexed"):
        released.model_files_identity(model)
    (model / "missing.bin").write_text("two")
    result = released.model_files_identity(model)
    assert str(index.resolve()) in result and str(weight.resolve()) in result
    digest = result[str(weight.resolve())]["sha256"]
    weight.write_text("edited")
    assert released.model_files_identity(model)[str(weight.resolve())]["sha256"] != digest


def protocol(value, tmp_path):
    return {"schema": released.SCHEMA, "evaluation_mode": released.MODE, "steps": None, "release": value,
        "judge": {"model": "test-judge", "endpoint": None, "thinking": None}, "model_base": "/base",
        "data_root": str(tmp_path / "data"), "batch_size": 16, "generation": {}, "sources_sha256": {},
        "scope": {"qa": 90, "mmhal": 96, "pope_adversarial": 3000, "amber_generative": 1004, "object": 300}}


def test_commands_use_release_loader_without_faking_a_checkpoint(manifest, tmp_path):
    _, value = manifest
    config = protocol(value, tmp_path)
    for bench in released.retained.BENCHMARKS:
        command = released.generation_command(bench, config, tmp_path / "answer", tmp_path / "source")
        assert command[command.index("--released-format") + 1] == "lora"
        assert command[command.index("--model-path") + 1] == "/base"
        assert command[command.index("--qlora-path") + 1] == value["local_dir"]
        assert command[command.index("--temperature") + 1] == "0.0"
    config["release"]["format"] = "full"
    command = released.generation_command("mmhal", config, tmp_path / "answer", tmp_path / "source")
    assert command[command.index("--released-format") + 1] == "full"
    assert command[command.index("--model-path") + 1] == value["local_dir"]
    assert "--qlora-path" not in command and "--use-qlora" not in command


@pytest.fixture
def evaluation(manifest, tmp_path):
    path, value = manifest
    args = SimpleNamespace(output_dir=tmp_path / "evaluation", data_root=tmp_path / "data",
                           batch_size=16, release_manifest=path)
    run = released.ReleasedEvaluation(args, protocol(value, tmp_path), {})
    run.details.mkdir(parents=True)
    released.retained.dump(run.details / "protocol.json", run.protocol)
    return run


def fake_measurements(run):
    metrics = {key: 0.5 for key in released.PAPER_METRICS}
    lengths = {bench: {"count": run.protocol["scope"][{"pope": "pope_adversarial", "amber": "amber_generative"}.get(bench, bench)],
        "mean_words": 10., "mean_characters": 50., "empty_answers": 0} for bench in released.retained.BENCHMARKS}
    return metrics, {}, lengths


def test_report_and_registry_keep_unknown_steps(evaluation, monkeypatch):
    monkeypatch.setattr(evaluation, "measurements", lambda: fake_measurements(evaluation))
    evaluation.state["status"] = "completed"
    evaluation.state["stages"] = {"000000/" + name: {"status": "completed", "outputs_sha256": {"file": "hash"}}
                                  for name in released.REQUIRED_STAGES}
    evaluation.publish()
    report = released.read(evaluation.root / "results.json")
    assert report["steps"] is None and "checkpoints" not in report
    assert report["evaluation_mode"] == released.MODE
    assert "Step 0" not in (evaluation.root / "results.md").read_text()
    monkeypatch.setattr(evaluation, "complete", lambda: True)
    calls = []
    monkeypatch.setattr(released, "update_registry", lambda path, row: calls.append(copy.deepcopy(row)))
    row = evaluation.register()
    assert calls[0]["steps"] is None and row["method"] == "official-release:HALVA"
    assert row["source_type"] == "local_run" and len(row["metrics"]) == 10
    assert "training_counts" not in row["protocol"]
    assert row["protocol"]["checkpoint_step_unit"] == "not_applicable_official_release"


def test_registration_refuses_partial_stages_or_edited_report(evaluation, monkeypatch):
    monkeypatch.setattr(evaluation, "measurements", lambda: fake_measurements(evaluation))
    evaluation.publish()
    monkeypatch.setattr(released, "update_registry", lambda *args: pytest.fail("partial report registered"))
    with pytest.raises(ValueError, match="twelve"):
        evaluation.register()
    evaluation.state["status"] = "completed"
    evaluation.publish()
    monkeypatch.setattr(evaluation, "complete", lambda: True)
    report = released.read(evaluation.root / "results.json")
    report["metrics"]["amber_cover"] = 99
    released.retained.dump(evaluation.root / "results.json", report)
    with pytest.raises(ValueError, match="measurements differ"):
        evaluation.register()


def test_completion_checks_exact_twelve_stages_and_artifact_hashes(evaluation, monkeypatch):
    monkeypatch.setattr(evaluation, "measurements", lambda: fake_measurements(evaluation))
    monkeypatch.setattr(released.retained, "validate_answers", lambda *args: True)
    artifact = evaluation.details / "sealed.txt"
    artifact.write_text("original")
    record = {"status": "completed", "outputs_sha256": {str(artifact): released.file_hash(artifact)}}
    evaluation.state["stages"] = {"000000/" + name: copy.deepcopy(record) for name in released.REQUIRED_STAGES}
    assert evaluation.complete()
    evaluation.state["stages"].pop("000000/qa_score")
    assert not evaluation.complete()
    evaluation.state["stages"]["000000/qa_score"] = copy.deepcopy(record)
    artifact.write_text("edited")
    assert not evaluation.complete()


def test_resume_rejects_judge_release_or_data_protocol_changes(tmp_path):
    sealed = {"judge": "judge-a", "release": "commit-a", "data": "hash-a"}
    released.seal_protocol(tmp_path, sealed)
    released.seal_protocol(tmp_path, copy.deepcopy(sealed))
    for key in sealed:
        changed = dict(sealed, **{key: "changed"})
        with pytest.raises(ValueError, match="new output directory"):
            released.seal_protocol(tmp_path, changed)
