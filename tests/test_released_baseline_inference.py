"""Published adapters must not lose vision LoRA or non-LoRA projector weights."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch

import mvpg_run.released_baseline_inference as released


def _adapter(tmp_path, state, non_lora=None):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    torch.save(state, tmp_path / "adapter_model.bin")
    if non_lora is not None:
        torch.save(non_lora, tmp_path / "non_lora_trainables.bin")
    return tmp_path


def _full(tmp_path, state):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    torch.save(state, tmp_path / "pytorch_model.bin")
    return tmp_path


@pytest.fixture
def base(monkeypatch):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.mm_projector = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model.model.vision_tower = torch.nn.Module()
    model.model.vision_tower.vision_tower = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    tokenizer, processor = object(), object()
    calls = []
    def load(*args):
        calls.append(args)
        return model, tokenizer, processor, torch.bfloat16
    monkeypatch.setattr(released, "load_model_and_tokenizer", load)
    return model, tokenizer, processor, calls


def _peft(monkeypatch, stored, on_attach=None):
    def attach(model, path, is_trainable):
        assert is_trainable is False
        if on_attach is not None:
            on_attach(model)
        return model
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=attach),
        get_peft_model_state_dict=lambda model: stored))


def test_full_baseline_uses_shared_precision_and_freezes_model(base, tmp_path):
    model, tokenizer, processor, calls = base
    path = _full(tmp_path, model.state_dict())
    loaded, tok, proc, dtype = released.load_released_baseline(str(path), "full", device="cpu")
    assert (loaded, tok, proc, dtype) == (model, tokenizer, processor, torch.bfloat16)
    assert calls == [(str(path), 16, False, True, "cpu")]
    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_full_baseline_restores_finetuned_vision_after_pristine_clip_load(base, tmp_path):
    model = base[0]
    key = "model.vision_tower.vision_tower.weight"
    original_clip = model.state_dict()[key].clone()
    trained_vision = original_clip + 2
    path = _full(tmp_path, {key: trained_vision})
    released.load_released_baseline(str(path), "full", device="cpu")
    assert not torch.equal(original_clip, trained_vision)
    assert torch.equal(model.state_dict()[key], trained_vision)


@pytest.mark.parametrize("state,match", [
    ({"unknown.trained_vision.weight": torch.ones(2, 2)}, "Unknown released"),
    ({"model.vision_tower.vision_tower.weight": torch.ones(3, 2)}, "shape mismatch"),
])
def test_full_baseline_rejects_unknown_or_incompatible_published_tensors(base, tmp_path, state, match):
    path = _full(tmp_path, state)
    with pytest.raises(ValueError, match=match):
        released.load_released_baseline(str(path), "full", device="cpu")


def test_full_safetensors_uses_index_and_streams_published_vision(base, tmp_path, monkeypatch):
    safetensors = pytest.importorskip("safetensors.torch")
    model = base[0]
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    state = {key: torch.full_like(value, 0.75) for key, value in model.state_dict().items()}
    weight_map = {}
    for index, (key, value) in enumerate(state.items()):
        shard = f"model-{index+1:05d}-of-{len(state):05d}.safetensors"
        safetensors.save_file({key: value}, str(tmp_path / shard))
        weight_map[key] = shard
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    def forbid_bulk_load(*args):
        pytest.fail("Full safetensors must be read with safe_open per tensor")
    monkeypatch.setattr(released, "_read_tensor_state", forbid_bulk_load)
    released.load_released_baseline(str(tmp_path), "full", device="cpu")
    for key, value in state.items():
        assert torch.equal(model.state_dict()[key], value)


def test_full_index_rejects_missing_shard_before_model_loading(base, tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.mm_projector.weight": "model-00001-of-00002.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="shard"):
        released.load_released_baseline(str(tmp_path), "full", device="cpu")
    assert not base[-1]


def test_full_index_rejects_unindexed_tensor_in_shard(base, tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    key = "model.mm_projector.weight"
    torch.save({key: torch.ones(2, 2), "extra.weight": torch.ones(1)}, tmp_path / "pytorch_model.bin")
    (tmp_path / "pytorch_model.bin.index.json").write_text(json.dumps({
        "weight_map": {key: "pytorch_model.bin"}}))
    with pytest.raises(ValueError, match="shard/index keys"):
        released.load_released_baseline(str(tmp_path), "full", device="cpu")


def test_lora_preserves_vision_and_projector_tensors_with_dtype_conversion(base, tmp_path, monkeypatch):
    state = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(2, 2),
        "base_model.model.model.vision_tower.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.lora_A.weight": torch.full((2, 2), 0.123456),
        "base_model.model.model.mm_projector.0.lora_A.weight": torch.full((2, 2), 0.654321),
    }
    adapter = _adapter(tmp_path, state)
    _peft(monkeypatch, {k: v.to(torch.bfloat16) for k, v in state.items()})
    released.load_released_baseline("base", "lora", adapter, device="cpu")


def test_non_lora_weights_are_normalized_and_applied_before_adapter(base, tmp_path, monkeypatch):
    state = {"base_model.model.q_proj.lora_A.weight": torch.ones(2, 2)}
    non_lora = {"base_model.model.model.mm_projector.weight": torch.full((2, 2), 0.25)}
    adapter = _adapter(tmp_path, state, non_lora)
    def assert_non_lora_loaded(model):
        assert torch.equal(model.model.mm_projector.weight, torch.full((2, 2), 0.25, dtype=torch.bfloat16))
    _peft(monkeypatch, state, assert_non_lora_loaded)
    released.load_released_baseline("base", "lora", adapter, device="cpu")


@pytest.mark.parametrize("bad_state,match", [
    ({"base_model.model.unknown.weight": torch.ones(2, 2)}, "keys do not match"),
    ({"base_model.model.model.mm_projector.weight": torch.ones(3, 2)}, "shape mismatch"),
])
def test_non_lora_cannot_be_silently_ignored(base, tmp_path, monkeypatch, bad_state, match):
    state = {"base_model.model.q_proj.lora_A.weight": torch.ones(2, 2)}
    adapter = _adapter(tmp_path, state, bad_state)
    _peft(monkeypatch, state)
    with pytest.raises(ValueError, match=match):
        released.load_released_baseline("base", "lora", adapter, device="cpu")


@pytest.mark.parametrize("failure", ["dropped_vision", "extra", "wrong_value", "wrong_shape"])
def test_adapter_verification_rejects_partial_or_wrong_loads(base, tmp_path, monkeypatch, failure):
    key = "base_model.model.vision_tower.q_proj.lora_A.weight"
    state = {key: torch.ones(2, 2)}
    adapter = _adapter(tmp_path, state)
    loaded = dict(state)
    if failure == "dropped_vision":
        loaded = {}
    elif failure == "extra":
        loaded["unpublished.weight"] = torch.ones(1)
    elif failure == "wrong_value":
        loaded[key] = torch.zeros(2, 2)
    else:
        loaded[key] = torch.ones(1, 2)
    _peft(monkeypatch, loaded)
    with pytest.raises(ValueError, match="keys do not match|not loaded faithfully|shape mismatch"):
        released.load_released_baseline("base", "lora", adapter, device="cpu")


def test_nested_checkpoint_is_rejected_before_loading_a_model(base, tmp_path):
    adapter = _adapter(tmp_path, {"state_dict": {"weight": torch.ones(1)}})
    with pytest.raises(ValueError, match="flat tensor"):
        released.load_released_baseline("base", "lora", adapter, device="cpu")
    assert not base[-1]


def test_missing_adapter_and_ambiguous_full_config_fail_before_model_load(base, tmp_path):
    with pytest.raises(FileNotFoundError, match="config"):
        released.load_released_baseline("base", "lora", tmp_path, device="cpu")
    with pytest.raises(ValueError, match="must not receive"):
        released.load_released_baseline("base", "full", tmp_path, device="cpu")
    assert not base[-1]
