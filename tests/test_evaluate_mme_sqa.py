import base64
import csv
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from run import evaluate_mme_sqa as runner


def test_cloud_prompts_and_prediction_rules():
    row = dict(hint="Hint", question="Which?", A="left", B="right")
    assert runner.prompt("MME", row) == "Which?"
    assert runner.prompt("ScienceQA_TEST", row) == (
        "Hint\nWhich?\nA. left\nB. right\nAnswer with the option's letter from the given choices directly.")
    assert runner.prediction("MME", "Yes, it is.") == "YES"
    assert runner.prediction("MME", "I think yes") == ""
    assert runner.prediction("ScienceQA_TEST", "The correct answer is (b).") == "B"
    assert runner.prediction("ScienceQA_TEST", "Maybe A") == ""


@pytest.mark.parametrize("backend,batch", [("llava15", 16), ("qwen25vl", 4)])
def test_cloud_counts_paired_scoring_and_resume(tmp_path, monkeypatch, backend, batch):
    from mvpg_run import released_generation as generation

    assert runner.TASKS == {"MME": 2374, "ScienceQA_TEST": 2017}
    pixel = io.BytesIO()
    Image.new("RGB", (1, 1)).save(pixel, format="PNG")
    encoded = base64.b64encode(pixel.getvalue()).decode("ascii")
    for task, count in runner.TASKS.items():
        with (tmp_path / (task + ".tsv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["index", "image", "image_path", "question", "answer", "category", "A", "B", "hint"])
            for i in range(count):
                group = i // 2
                category = "code_reasoning" if group == 13 else f"cat{group % 13}"
                writer.writerow([i, "0" if i else encoded, group, "Q" * (i % 4 + 1),
                                 "Yes" if task == "MME" else "A", category, "x", "y", ""])

    calls = []

    def fake_generate(bundle, benchmark, rows, data_root, batch_size, *, batch_audit):
        assert benchmark == "pope" and batch_size == batch
        calls.append(len(rows))
        if rows:
            assert generation.open_rgb("1").mode == "RGB"
            assert generation.image_key(benchmark, rows[0], 0, None) == rows[0]["index"]
        for row in rows:
            assert generation.prompt_text(benchmark, row) == row["prompt"]
            if row["answer"] == "Yes":
                text = "No" if row["index"] == "26" else "YES"
            else:
                text = "ambiguous" if row["index"] == "0" else "(A)"
            yield {"row": row}, text

    old_prompt = generation.prompt_text
    monkeypatch.setattr(generation, "llava_results" if backend == "llava15" else "qwen_results", fake_generate)
    output = tmp_path / "MME.jsonl"
    output.write_bytes(b'{"unfinished":')
    for _ in range(2):
        runner.evaluate(generation, SimpleNamespace(backend=backend), tmp_path, tmp_path)
        assert generation.prompt_text is old_prompt
        scores = json.loads((tmp_path / "score.json").read_text())
        assert scores == dict(MME_invalid=0, Perception=2600, Cognition=50, MME=2650,
                              ScienceQA_TEST_invalid=1, ScienceQA_IMG=100 * 2016 / 2017)
    assert calls == [2374, 2017, 0, 0]
    assert len(output.read_text().splitlines()) == 2374


def test_single_job_from_different_directory(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"LRM": ["base.json", "ckpt"]}))
    (tmp_path / "base.json").write_text('{"id":"base"}')
    called = []
    monkeypatch.setattr(runner, "worker", lambda *args: called.append(args))
    monkeypatch.delenv("S", raising=False)
    assert runner.source_root("LRM") == Path(runner.__file__).resolve().parents[1]
    assert runner.main(["LRM", "--jobs", str(jobs)]) == 0
    assert called == [("LRM", {"id": "base"}, tmp_path / "ckpt", tmp_path, tmp_path / "LRM")]


def test_queue_uses_legacy_sources_and_selects_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("S", str(tmp_path))
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2))
    (tmp_path / "jobs.json").write_text(json.dumps({"hwllava": ["l.json", None], "LRM_qwen": ["q.json", None]}))
    for name, repo in (("l", "LLaVA"), ("q", "Qwen")):
        (tmp_path / f"{name}.json").write_text(json.dumps({"base_model": {"repo_id": repo}}))
    calls = []

    def fake_run(cmd, *, env, **kwargs):
        calls.append((cmd[0], cmd[3], Path(env["PYTHONPATH"]).name))
        (tmp_path / cmd[3] / "score.json").write_text('{"MME": 0}')

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    assert runner.main(["--qwen-python", "qpython"]) == 0
    assert calls == [("qpython", "LRM_qwen", "source"), (sys.executable, "hwllava", "source_hwllava")]
    assert json.loads((tmp_path / "status.json").read_text())["failed"] == []
