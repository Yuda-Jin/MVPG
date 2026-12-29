import hashlib
import json
from pathlib import Path

import pytest

from run.evaluate_llava_sweep import checkpoints, verified_result


def test_match_archived_sweep_nodes(tmp_path):
    for size in ("7b", "13b"):
        root = tmp_path / f"per_sample_purekl_coco{size}_2epoch_test"
        for n in range(2000, 10001, 2000):
            directory = root / "train" / f"checkpoint-000123-attempt-{n:08d}"
            directory.mkdir(parents=True)
            digests = {}
            for name in ("adapter_model.bin", "adapter_config.json"):
                data = f"{n}:{size}:{name}".encode()
                (directory / name).write_bytes(data)
                digests[name] = hashlib.sha256(data).hexdigest()
            (directory / "online_state.json").write_text(json.dumps({
                "counts": {"attempted": n}, "files": digests}))
        (root / "epoch_evaluation/epoch_02").mkdir(parents=True)
    nodes = list(checkpoints(tmp_path, tmp_path / "sweep"))
    assert len(nodes) == 10
    assert nodes[0][3] == tmp_path / "sweep/7b_2000"
    assert nodes[4][3].name == nodes[9][3].name == "epoch_02"
    (nodes[0][2] / "adapter_model.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Hash mismatch"):
        list(checkpoints(tmp_path, tmp_path / "sweep"))


def test_cannot_reuse_results_of_another_checkpoint(tmp_path):
    path = tmp_path / "results.json"
    ckpt = tmp_path / "checkpoint"
    row = {"step": 431, "attempted": 2000, "checkpoint": str(ckpt),
           "metrics": {f"x{i}": i for i in range(11)}}
    path.write_text(json.dumps({"judge": {"model": "deepseek-flash"}, "object_mode": "local",
                                "status": "completed", "checkpoints": [row]}))
    assert verified_result(path, ckpt, "7b", 2000)["updates"] == 431
    with pytest.raises(ValueError, match="mismatch"):
        verified_result(path, Path("other"), "7b", 2000)
