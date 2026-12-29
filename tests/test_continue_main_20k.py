import csv
import json
from pathlib import Path
import sys

import pytest

from run import continue_main_20k as entry


def write(target, **data):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data))


def parent(previous):
    previous.mkdir()
    (previous / "launch.py").write_text(
        "from pathlib import Path\n"
        "ROOT = Path(__file__).parent\n"
        "SOURCE = ROOT / 'source'\n"
        "ENV = {'PYTHONPATH': str(SOURCE)}\n"
        "DATA, ENVIRONMENT_FILE = ROOT / 'images', ROOT / '.env'\n"
        "COMMAND = ['python', 'train.py', '--resume', 'auto']\n"
        "OLD_PYTHON = 'legacy-python'\n"
    )
    images = previous / "images"
    images.write_text("fixture")
    write(previous / "experiment_protocol.json", input_sha256=entry.sha(images),
          command=["python", "train.py", "--resume", "auto"])
    ckpt = previous / "train/checkpoint-009043-attempt-00010000"
    write(ckpt / "online_state.json", counts={"attempted": 10000})
    write(previous / "train/latest_checkpoint.json", path=ckpt.name,
          state_sha256=entry.sha(ckpt / "online_state.json"))
    return ckpt


@pytest.mark.parametrize("model", entry.PARENTS)
def test_continuation_and_single_checkpoint_eval(tmp_path, monkeypatch, model):
    previous = tmp_path / entry.PARENTS[model]
    base = parent(previous)
    train = tmp_path / "train"
    calls = []

    def execute(root, stage, cmd, source, env):
        calls.append(stage)
        assert env["PYTHONPATH"] == str(source)
        if stage == "train":
            assert cmd[-6:] == ["--output-dir", str(train), "--max-attempts", "20000", "--continue-from", str(base)]
            assert source == previous / "source"
            write(train / "manifest.json", status="completed", counts={"attempted": 20000},
                  continuation={"parent_checkpoint": str(base)})
            for n in (15000, 20000):
                ckpt = train / f"checkpoint-{n-50:06d}-attempt-{n:08d}"
                ckpt.mkdir()
                adapter = ckpt / "adapter_model.bin"
                adapter.write_bytes(b"test")
                write(ckpt / "online_state.json", counts={"attempted": n},
                      files={adapter.name: entry.sha(adapter)})
        else:
            assert cmd[0] == ("legacy-python" if model == "llava7b" else sys.executable)
            assert ("--scorer-python" in cmd) == (model == "qwen25vl7b")
            assert source == previous / ("evaluation_recovery_20261112/source" if model == "qwen25vl7b" else "source")
            assert cmd[cmd.index("--object-mode") + 1] == "local"
            assert cmd[cmd.index("--batch-size") + 1] == "4"
            assert "--no-register" in cmd and "--single-checkpoint" in cmd
            checkpoint = cmd[cmd.index("--checkpoint") + 1]
            dest = Path(cmd[cmd.index("--output-dir") + 1])
            write(dest / "results.json", status="completed", judge={"model": "deepseek-flash"},
                  object_mode="local", checkpoints=[dict(checkpoint=checkpoint, step=int(stage[5:])-50,
                                                        metrics={str(i): i for i in range(11)})])
        return 0

    monkeypatch.setattr(entry, "execute", execute)
    entry.continue_run(model, "all", previous, tmp_path)
    assert calls == ["train", "eval_15000", "eval_20000"]
    with (tmp_path / "summary.csv").open() as file:
        assert [(r["epoch"], r["attempts"]) for r in csv.DictReader(file)] == [("3", "15000"), ("4", "20000")]
    calls.clear()
    next(train.glob("*-attempt-00015000/adapter_model.bin")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        entry.continue_run(model, "eval", previous, tmp_path)
    assert not calls


def test_reject_changed_input_or_unfinished_eval(tmp_path, monkeypatch):
    previous = tmp_path / "previous"
    parent(previous)
    monkeypatch.setattr(entry, "execute", lambda *_: pytest.fail("Unexpected child process"))
    with pytest.raises(ValueError, match="Finish training"):
        entry.continue_run("llava7b", "eval", previous, tmp_path)
    (previous / "images").write_text("changed")
    with pytest.raises(ValueError, match="Training input changed"):
        entry.continue_run("llava7b", "all", previous, tmp_path)
