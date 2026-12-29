"""CPU coverage of the supplemental releases, without model or dataset downloads."""
import json
import sys
from types import SimpleNamespace

import pytest

from mvpg_run import released_models as loader
from run.evaluate_released_model import model_identity


def artifact(path, fmt="full"):
    return {"repo_id": "test/" + path.parent.name, "revision": "a" * 40,
            "format": fmt, "local_path": str(path.parent),
            "files": [{"path": path.name, "size": path.stat().st_size, "sha256": loader.sha256(path)}]}


def llava_model():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    model = nn.Module()
    model.model = nn.Module()
    model.model.mm_projector = nn.Sequential(nn.Linear(2, 2), nn.GELU(), nn.Linear(2, 2))
    model.vision_tower = nn.Linear(2, 2)
    model.model.layers = nn.ModuleList(nn.Module() for _ in range(32))
    for layer in model.model.layers:
        layer.self_attn = nn.Module()
        layer.self_attn.rotary_emb = nn.Module()
        layer.self_attn.rotary_emb.register_buffer("inv_freq", torch.ones(64), persistent=False)
    model.get_vision_tower = lambda: SimpleNamespace(is_loaded=True)
    return model


@pytest.mark.parametrize("filename", ["projector.bin", "llava-efuf-7b.pth"])
def test_projector_identity_and_loading(tmp_path, monkeypatch, filename):
    torch = pytest.importorskip("torch")
    from mvpg_run import llava_inference

    model = llava_model()
    original_vision = model.vision_tower.weight.clone()
    monkeypatch.setattr(llava_inference, "load_model_and_tokenizer",
                        lambda *a: (model, None, None, torch.bfloat16))
    weights = {k: torch.zeros_like(v) for k, v in model.state_dict().items() if "mm_projector" in k}
    weights.update(model.named_buffers())
    src = tmp_path / "efuf" / filename
    src.parent.mkdir()
    torch.save(weights, src)
    base = tmp_path / "base" / "pytorch_model.bin"
    base.parent.mkdir()
    base.write_bytes(b"base")
    spec = dict(id="efuf", backend="llava15", base_model=artifact(base), vision_model=artifact(base),
                release=artifact(src, "projector"))
    assert model_identity(spec)["release"]["files_sha256"] == {filename: loader.sha256(src)}
    result = loader.load_released_model(spec, device="cpu")
    assert len(result.audit["efuf_changed_elements"]) == 4
    assert all(not v.count_nonzero() for v in model.model.mm_projector.parameters())
    assert torch.equal(original_vision, model.vision_tower.weight)
    with pytest.raises(ValueError, match="did not change"):
        loader.load_released_model(spec, device="cpu")
    with pytest.raises(ValueError, match="only for LLaVA"):
        model_identity(dict(spec, backend="qwen25vl"))
    with pytest.raises(ValueError, match="only for LLaVA"):
        model_identity(dict(spec, id="other"))
    weights["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.ones(64) * 1.1
    torch.save(weights, src)
    with pytest.raises(ValueError, match="Invalid EFUF rotary"):
        loader.load_released_model(dict(spec, release=artifact(src, "projector")), device="cpu")
    weights["unpublished"] = torch.ones(1)
    torch.save(weights, src)
    with pytest.raises(ValueError, match="coverage"):
        loader.load_released_model(dict(spec, release=artifact(src, "projector")), device="cpu")


def test_da_requires_published_non_lora_file():
    spec = dict(id="da", backend="llava15", release={"format": "lora", "files": []},
                load_options=dict(language_only=True, require_non_lora=True, merge_final=True))
    with pytest.raises(ValueError, match="non_lora"):
        loader.validate_spec(spec)
    spec["release"]["files"].append({"path": "non_lora_trainables.bin"})
    loader.validate_spec(spec)
    assert loader.language_only_release(spec)


def test_halluvl_rotary_tolerance_is_not_used_for_sft_or_other_models(tmp_path):
    torch = pytest.importorskip("torch")
    model = llava_model()
    state = dict(model.state_dict(), **dict(model.named_buffers()))
    key = "model.layers.0.self_attn.rotary_emb.inv_freq"
    state[key] = torch.ones(64) * 1.005
    path = tmp_path / "pytorch_model.bin"
    torch.save(state, path)
    args = (model, tmp_path, {"files": {path.name: {}}})
    with pytest.raises(ValueError, match="Legacy rotary"):
        loader.apply_full_checkpoint(*args, allow_legacy_rotary=True)
    with pytest.raises(ValueError, match="key mismatch"):
        loader.apply_full_checkpoint(*args)
    audit = loader.apply_full_checkpoint(*args, restore_halluvl=True)
    assert len(audit["restored_rotary_buffers"]) == 32
    assert torch.equal(model.get_buffer(key), state[key])
    state[key] *= 1.02
    torch.save(state, path)
    with pytest.raises(ValueError, match="Legacy rotary"):
        loader.apply_full_checkpoint(*args, restore_halluvl=True)
    del state[key]
    torch.save(state, path)
    with pytest.raises(ValueError, match="incomplete rotary"):
        loader.apply_full_checkpoint(*args, restore_halluvl=True)


@pytest.mark.parametrize("ident", ["afs", "finer", "hwqwen"])
def test_qwen_full_uses_release_weights_and_base_processor(tmp_path, monkeypatch, ident):
    torch = pytest.importorskip("torch")
    base = tmp_path / "base"
    release = tmp_path / "release"
    release.mkdir()
    config = release / "config.json"
    text = {"hidden_size": 4, "model_type": "qwen2_5_vl_text", "layer_types": ["full_attention"]}
    cfg = dict(hidden_size=4, use_sliding_window=False, text_config=text)
    config.write_text(json.dumps(cfg))
    files = {"config.json": {}, "model.safetensors": {}}
    monkeypatch.setattr(loader, "verify_artifact", lambda obj, role: (obj["path"], {"files": files}))
    processor = SimpleNamespace(tokenizer=SimpleNamespace())
    info = {"missing_keys": []}

    def from_pretrained(path, **kwargs):
        assert path == str(release) and kwargs["local_files_only"] and kwargs["output_loading_info"]
        if ident == "afs":
            assert "config" not in kwargs
        else:
            assert kwargs["config"] == {"hidden_size": 4, "use_sliding_window": False}
        return torch.nn.Linear(2, 2), info

    def load_processor(path, **kwargs):
        assert path == str(base) and kwargs["local_files_only"]
        return processor

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen2_5_VLForConditionalGeneration=SimpleNamespace(from_pretrained=from_pretrained),
        Qwen2_5_VLConfig=SimpleNamespace(from_dict=dict),
        AutoProcessor=SimpleNamespace(from_pretrained=load_processor)))
    spec = dict(id=ident, backend="qwen25vl", base_model={"path": base},
                release={"path": release, "format": "full"})
    result = loader.load_released_model(spec, device="cpu")
    assert result.tokenizer.padding_side == "left"
    assert result.audit["loading_info"] == info
    assert json.loads(config.read_text()) == cfg
    info["missing_keys"].append("lm_head")
    with pytest.raises(ValueError, match="loading checks"):
        loader.load_released_model(spec, device="cpu")
    if ident != "afs":
        text["hidden_size"] = 99
        config.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="Conflicting"):
            loader.load_released_model(spec, device="cpu")
        text["layer_types"] = ["sliding_attention"]
        config.write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match="full-attention"):
            loader.load_released_model(spec, device="cpu")
