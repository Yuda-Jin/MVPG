"""Load released LLaVA baselines without dropping published checkpoint tensors.

This path is explicit and separate from the existing student-checkpoint loader.
It supports official PEFT adapters, optional non-LoRA trainables, and full models.
Framework imports stay lazy so checkpoint preparation needs no GPU environment.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

from mvpg_run.llava_inference import load_model_and_tokenizer


def _read_tensor_state(path):
    import torch

    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in state.items()):
        raise ValueError(f"Expected a nonempty flat tensor state dict: {path}")
    return dict(state)


def _normalize_non_lora_state(state):
    """Use the prefix normalization in the official LLaVA model builder."""
    def rename(source, transform):
        result = {}
        for key, value in source.items():
            name = transform(key)
            if name in result:
                raise ValueError(f"Colliding non-LoRA checkpoint key: {name}")
            result[name] = value
        return result

    state = rename(state, lambda key: key[11:] if key.startswith("base_model.") else key)
    if any(key.startswith("model.model.") for key in state):
        state = rename(state, lambda key: key[6:] if key.startswith("model.") else key)
    return state


def _check_state(expected, actual, *, label, exact_keys, check_values):
    """Require every published tensor to be present, with only dtype conversion."""
    import torch

    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected)) if exact_keys else []
    if missing or unexpected:
        raise ValueError(f"{label} keys do not match: missing={missing[:8]}, "
                         f"unexpected={unexpected[:8]}")
    for key, source in expected.items():
        target = actual[key]
        if tuple(source.shape) != tuple(target.shape):
            raise ValueError(f"{label} shape mismatch for {key}: "
                             f"checkpoint={tuple(source.shape)}, model={tuple(target.shape)}")
        if check_values and not torch.equal(
                target.detach().cpu(), source.detach().to(device="cpu", dtype=target.dtype)):
            raise ValueError(f"{label} tensor was not loaded faithfully: {key}")


def _full_checkpoint_layout(model_path):
    """Resolve pinned local full weights, including the index's exact key map."""
    root = Path(model_path).expanduser().resolve()
    if not (root / "config.json").is_file():
        raise FileNotFoundError(f"Missing released full model config: {root}")
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = root / name
        if not index_path.is_file():
            continue
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise ValueError(f"Missing full checkpoint weight_map: {index_path}")
        shards = {}
        for key, filename in weight_map.items():
            if (not isinstance(key, str) or not isinstance(filename, str)
                    or "/" in filename or "\\" in filename
                    or not filename.endswith((".safetensors", ".bin"))):
                raise ValueError(f"Invalid full checkpoint index entry: {key!r}: {filename!r}")
            shard = root / filename
            if not shard.is_file():
                raise FileNotFoundError(f"Missing released full checkpoint shard: {shard}")
            shards.setdefault(shard, set()).add(key)
        return shards
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = root / name
        if path.is_file():
            return {path: None}
    raise FileNotFoundError(f"Missing full checkpoint weights or shard index: {root}")


def _full_checkpoint_tensors(layout):
    """Read safetensors one tensor at a time, or one PyTorch shard at a time."""
    for path, indexed_keys in layout.items():
        if path.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                keys = set(shard.keys())
                if not keys or (indexed_keys is not None and keys != indexed_keys):
                    raise ValueError(f"Full checkpoint shard/index keys do not match: {path}")
                for key in sorted(keys):
                    yield key, shard.get_tensor(key)
        else:
            state = _read_tensor_state(path)
            if indexed_keys is not None and set(state) != indexed_keys:
                raise ValueError(f"Full checkpoint shard/index keys do not match: {path}")
            yield from state.items()
            del state


def _restore_and_verify_full_checkpoint(model, layout):
    """Restore published vision tensors after delayed CLIP initialization.

    The shared loader can instantiate CLIP after Transformers has processed the
    full checkpoint. Reapply every released tensor and then verify the final
    state in a second streaming pass, also detecting incompatible tied weights.
    """
    import torch

    target_state = model.state_dict()
    restored = set()
    with torch.no_grad():
        for key, source in _full_checkpoint_tensors(layout):
            if key in restored:
                raise ValueError(f"Duplicate released full checkpoint key: {key}")
            if key not in target_state:
                raise ValueError(f"Unknown released full checkpoint key: {key}")
            target = target_state[key]
            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(f"Released full checkpoint shape mismatch for {key}: "
                                 f"checkpoint={tuple(source.shape)}, model={tuple(target.shape)}")
            if target.device.type == "meta":
                raise ValueError(f"Cannot restore a full checkpoint tensor on meta device: {key}")
            target.copy_(source.to(device=target.device, dtype=target.dtype))
            restored.add(key)
    verified = set()
    for key, source in _full_checkpoint_tensors(layout):
        target = target_state[key]
        if not torch.equal(target, source.to(device=target.device, dtype=target.dtype)):
            raise ValueError(f"Released full checkpoint tensor was not loaded faithfully: {key}")
        verified.add(key)
    if verified != restored:
        raise ValueError("Released full checkpoint changed during verification")
    vision_count = sum("vision_tower." in key for key in verified)
    print(f"Verified released full baseline: {len(verified)} checkpoint tensors, "
          f"including {vision_count} published vision tensors; all checkpoint values retained.")


def load_released_baseline(model_path, released_format, adapter_path=None, *, device="cuda"):
    """Return ``(model, tokenizer, image_processor, dtype)`` at shared bf16 precision.

    For ``lora``, model_path is the original base and adapter_path is the official
    adapter directory. For ``full``, model_path is the released complete model.
    Loading the vision tower before PEFT is essential for OPA-DPO's vision LoRA.
    """
    if released_format not in ("lora", "full"):
        raise ValueError("released_format must be lora or full")
    adapter = None
    adapter_state = None
    full_layout = None
    if released_format == "lora":
        if not adapter_path:
            raise ValueError("A released LoRA baseline requires adapter_path")
        adapter = Path(adapter_path).expanduser().resolve()
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing released adapter config: {adapter}")
        weights = next((adapter / name for name in (
            "adapter_model.safetensors", "adapter_model.bin") if (adapter / name).is_file()), None)
        if weights is None:
            raise FileNotFoundError(f"Missing released adapter weights: {adapter}")
        adapter_state = _read_tensor_state(weights)
    elif adapter_path:
        raise ValueError("A full released model must not receive an adapter_path")
    else:
        full_layout = _full_checkpoint_layout(model_path)

    model, tokenizer, image_processor, dtype = load_model_and_tokenizer(
        model_path, 16, False, True, device)
    if adapter is not None:
        non_lora_path = adapter / "non_lora_trainables.bin"
        non_lora_count = 0
        if non_lora_path.is_file():
            state = _normalize_non_lora_state(_read_tensor_state(non_lora_path))
            _check_state(state, model.state_dict(), label="Non-LoRA", exact_keys=False,
                         check_values=False)
            incompatible = model.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise ValueError(f"Unexpected non-LoRA keys: {incompatible.unexpected_keys}")
            _check_state(state, model.state_dict(), label="Non-LoRA", exact_keys=False,
                         check_values=True)
            non_lora_count = len(state)
            del state

        from peft import PeftModel, get_peft_model_state_dict
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        actual = get_peft_model_state_dict(model)
        _check_state(adapter_state, actual, label="Released LoRA", exact_keys=True,
                     check_values=True)
        print(f"Verified released baseline: {len(adapter_state)} adapter tensors, "
              f"{non_lora_count} non-LoRA tensors; all checkpoint values retained.")
    else:
        _restore_and_verify_full_checkpoint(model, full_layout)
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer, image_processor, dtype
