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
