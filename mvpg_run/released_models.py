"""Strict local loading of audited public model releases for reevaluation.

This module never downloads weights or substitutes a base model for an adapter.
Published LoRA, non-LoRA and full-checkpoint tensors are checked against the
constructed model. In particular, CLIP must exist before OPA-DPO LoRA is attached
and complete RLAIF-V shards are reapplied after delayed vision initialization.
Framework imports are lazy, so manifest/path checks work without a GPU stack.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any, Mapping


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contained_file(root, name):
    if (not isinstance(name, str) or not name or "\\" in name
            or PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive
            or ".." in PurePosixPath(name).parts):
        raise ValueError("Unsafe artifact-relative filename")
    candidate = root / name
    if not candidate.is_file():
        raise FileNotFoundError(f"Missing artifact file: {name}")
    # Hugging Face snapshots may use symlinks to their blob store. The lexical
    # path is contained above; target bytes are separately checked by size/SHA.
    return candidate


def verify_artifact(artifact, *, role):
    """Require a pinned, already-downloaded artifact and verify declared files."""
    if not isinstance(artifact, Mapping):
        raise ValueError(f"{role} must be an artifact object")
    if not isinstance(artifact.get("repo_id"), str) or not artifact["repo_id"]:
        raise ValueError(f"{role} lacks repo_id")
    if not re.fullmatch(r"[0-9a-f]{40}", artifact.get("revision", "")):
        raise ValueError(f"{role} needs a pinned 40-character revision")
    if not artifact.get("local_path"):
        raise ValueError(f"{role} has no resolved local_path; download explicitly first")
    root = Path(artifact["local_path"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing {role} snapshot directory: {root}")
    files, verified = artifact.get("files"), {}
    if not isinstance(files, list) or not files:
        raise ValueError(f"{role} has no audited file manifest")
    for record in files:
        name = record.get("path")
        if name in verified:
            raise ValueError(f"Duplicate file in {role} manifest: {name}")
        item = contained_file(root, name)
        size = record.get("size", record.get("bytes"))
        expected = record.get("sha256")
        if (type(size) is not int or size < 1
                or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError(f"{role} file lacks size or SHA256: {name}")
        if item.stat().st_size != size or sha256(item) != expected:
            raise ValueError(f"{role} file size/SHA256 mismatch: {name}")
        verified[name] = {"size": size, "sha256": expected}
    return root, {"repo_id": artifact["repo_id"], "revision": artifact["revision"],
                  "local_path": str(root), "files": verified}


def requires_non_lora(spec):
    release = spec.get("release") or {}
    repo = release.get("repo_id", "").lower()
    return bool((spec.get("load_options") or {}).get("require_non_lora")
                or repo.startswith("pritamqu/halva")
                or repo.startswith("psp-dada/llava-v1.5-"))


EFUF_FILENAMES = {"projector.bin", "llava-efuf-7b.pth"}


def validate_spec(spec):
    if not isinstance(spec, Mapping) or not isinstance(spec.get("id"), str) or not spec["id"]:
        raise ValueError("Model spec needs a stable id")
    if spec.get("backend") not in {"llava15", "qwen25vl"}:
        raise ValueError("Unknown model backend")
    if spec.get("dtype", "bfloat16") != "bfloat16":
        raise ValueError("Released comparison protocol is fixed to bfloat16")
    options = spec.get("load_options") or {}
    for name in ("language_only", "merge_final", "allow_empty_non_lora"):
        if name in options and type(options[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if spec.get("release") is not None:
        release = spec["release"]
        if not isinstance(release, Mapping) or release.get("format") not in {"lora", "full", "projector"}:
            raise ValueError("Release format must be lora, full or projector")
        if release["format"] == "projector":
            if spec["backend"] != "llava15" or spec["id"] != "efuf":
                raise ValueError("Projector releases are supported only for LLaVA EFUF")
            paths = [item.get("path") for item in release.get("files", [])]
            if len(paths) != 1 or paths[0] not in EFUF_FILENAMES:
                raise ValueError("EFUF requires one audited projector weight file")
        if requires_non_lora(spec):
            declared = {r.get("path") for r in spec["release"].get("files", [])}
            if "non_lora_trainables.bin" not in declared:
                raise ValueError("This public adapter requires non_lora_trainables.bin in its manifest")
    for role, artifact_format in (("pre_adapter", "lora"), ("sft_model", "full")):
        artifact = spec.get(role)
        if artifact is None:
            continue
        if (spec["backend"] != "llava15" or (spec.get("release") or {}).get("format") != "lora"
                or artifact.get("format") != artifact_format):
            raise ValueError(f"{role} requires a verified {artifact_format} artifact and a LLaVA LoRA release")


def normalize_non_lora_keys(state, expected_keys):
    """Resolve official PEFT wrappers only; never silently drop a tensor."""
    expected = set(expected_keys)
    result = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError("Checkpoint tensor names must be strings")
        candidates = {key}
        if key.startswith("base_model."):
            candidates.add(key[len("base_model."):])
        for candidate in tuple(candidates):
            if candidate.startswith("model.model."):
                candidates.add(candidate[len("model."):])
        matches = candidates & expected
        if len(matches) != 1:
            raise ValueError(f"Unmatched or ambiguous non-LoRA tensor: {key}")
        name = matches.pop()
        if name in result:
            raise ValueError(f"Duplicate normalized checkpoint tensor: {name}")
        result[name] = value
    return result


def validate_tensor_state(state, expected, *, exact, label):
    import torch
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Empty or invalid {label} tensor dictionary")
    unexpected = set(state) - set(expected)
    missing = set(expected) - set(state) if exact else set()
    if unexpected or missing:
        raise ValueError(f"{label} tensor key mismatch: unexpected={sorted(unexpected)[:8]}, missing={sorted(missing)[:8]}")
    for key, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[key].shape
                or not value.is_floating_point() or not torch.isfinite(value).all().item()):
            raise ValueError(f"Invalid {label} tensor shape/type/value: {key}")


def load_tensor_file(path, *, allow_empty=False):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        import torch
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "model" in state and isinstance(state["model"], Mapping):
        state = state["model"]
    if not isinstance(state, Mapping) or (not state and not allow_empty):
        raise ValueError(f"No tensor dictionary in {path.name}")
    return state


def apply_non_lora(model, path, *, allow_empty=False):
    state = load_tensor_file(path, allow_empty=allow_empty)
    if not state:
        return {"tensor_count": 0, "tensor_names": []}
    expected = model.state_dict()
    state = normalize_non_lora_keys(state, expected)
    validate_tensor_state(state, expected, exact=False, label="non-LoRA")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError("Non-LoRA tensors were ignored by the model")
    return {"tensor_count": len(state), "tensor_names": sorted(state)}


def compatible_lora_attributes(attributes, supported_fields):
    """Translate only explicitly disabled newer PEFT options for old PEFT.

    Keep the downloaded config intact and fail on an unsupported active feature.
    These defaults do not alter the LoRA forward pass or its tensor mapping.
    """
    disabled_defaults = {
        "auto_mapping": None, "layer_replication": None, "loftq_config": {}, "megatron_config": None,
        "megatron_core": "megatron.core", "use_dora": False, "use_rslora": False,
    }
    compatible, translated = {}, {}
    for name, value in attributes.items():
        if name in supported_fields:
            compatible[name] = value
        elif name in disabled_defaults and value == disabled_defaults[name]:
            translated[name] = value
        else:
            raise ValueError(f"Unsupported public LoRA configuration feature: {name}")
    return compatible, translated


def load_lora_config(root):
    from peft import LoraConfig
    attributes = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if attributes.get("peft_type") != "LORA":
        raise ValueError("Only audited LoRA release parameters are supported")
    compatible, translated = compatible_lora_attributes(attributes, {f.name for f in fields(LoraConfig)})
    return LoraConfig(**compatible), translated


def language_lora_targets(module_names, target_modules):
    """Mirror LLaVA's language-only linear-module selection after CLIP exists."""
    if isinstance(target_modules, str):
        matches = lambda name: re.fullmatch(target_modules, name) is not None
    else:
        matches = lambda name: any(name == key or name.endswith('.' + key) for key in target_modules)
    selected = {name for name in module_names if matches(name) and not any(
        keyword in name for keyword in ('vision_tower', 'vision_resampler', 'mm_projector'))}
    if not selected:
        raise ValueError('Published language-only LoRA targets matched no language modules')
    return selected


def language_only_release(spec):
    repo = (spec.get('release') or {}).get('repo_id', '').lower()
    return spec['backend'] == 'llava15' and (
        (spec.get('load_options') or {}).get('language_only', False)
        or repo.startswith('pritamqu/halva') or repo.startswith('psp-dada/llava-v1.5-'))


def attach_adapter(model, root, *, language_only=False):
    """Attach through PEFT with exact public-vs-constructed adapter coverage."""
    from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    config_file = root / "adapter_config.json"
    if not config_file.is_file():
        raise FileNotFoundError("Public LoRA release lacks adapter_config.json")
    files = [root / n for n in ("adapter_model.safetensors", "adapter_model.bin") if (root / n).is_file()]
    if len(files) != 1:
        raise ValueError("Public release must have exactly one supported adapter weight file")
    config, translated = load_lora_config(root)
    if str(config.peft_type).split(".")[-1] != "LORA":
        raise ValueError("Only audited LoRA release parameters are supported")
    original_targets = sorted(config.target_modules) if not isinstance(config.target_modules, str) else config.target_modules
    if language_only:
        config.target_modules = language_lora_targets(
            (name for name, _ in model.named_modules()), config.target_modules)
    config.inference_mode = True
    model = get_peft_model(model, config)
    state = load_tensor_file(files[0])
    expected = get_peft_model_state_dict(model, adapter_name="default")
    validate_tensor_state(state, expected, exact=True, label="LoRA")
    result = set_peft_model_state_dict(model, state, adapter_name="default")
    if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
        raise ValueError("PEFT did not consume every published LoRA tensor")
    return model, {"file": files[0].name, "tensor_count": len(state),
                   "rank": config.r, "target_modules": sorted(config.target_modules),
                   "published_target_modules": original_targets,
                   "target_scope": "language_only" if language_only else "published_config",
                   "disabled_config_compatibility": translated}


def load_audited_llava_adapter(model, root, manifest, *, language_only, require_non_lora=False,
                               allow_empty_non_lora=False, merge=False):
    files = manifest["files"]
    adapters = [name for name in ("adapter_model.safetensors", "adapter_model.bin")
                if (root / name).is_file()]
    if len(adapters) != 1 or adapters[0] not in files or "adapter_config.json" not in files:
        raise ValueError("LoRA parameters and configuration must be in the verified manifest")
    audit = {}
    non_lora = root / "non_lora_trainables.bin"
    if require_non_lora and not non_lora.is_file():
        raise FileNotFoundError("Required non_lora_trainables.bin is absent")
    if non_lora.is_file():
        if non_lora.name not in files:
            raise ValueError("Non-LoRA file exists but is not in the verified manifest")
        audit["non_lora_load"] = apply_non_lora(model, non_lora, allow_empty=allow_empty_non_lora)
    model, audit["adapter_load"] = attach_adapter(model, root, language_only=language_only)
    if merge:
        model = model.merge_and_unload()
        audit["adapter_load"]["merged"] = True
    return model, audit


def apply_efuf_projector(model, root, manifest):
    """EFUF publishes four projector tensors and 32 redundant RoPE buffers."""
    import torch
    filename, = manifest["files"]
    state = load_tensor_file(contained_file(root, filename))
    expected = model.state_dict()
    keys = {k for k in expected if k.startswith("model.mm_projector.")}
    buffers = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(32)}
    if len(keys) != 4 or set(state) != keys | buffers:
        raise ValueError("EFUF projector or rotary buffer coverage differs from the release")
    for name in buffers:
        value, generated = state[name], model.get_buffer(name).detach().cpu()
        if (not isinstance(value, torch.Tensor) or value.shape != generated.shape
                or not value.is_floating_point() or not torch.isfinite(value).all().item()
                or not torch.allclose(value.float(), generated.float(), rtol=.01, atol=1e-7)):
            raise ValueError(f"Invalid EFUF rotary buffer: {name}")
    params = {k: state[k] for k in keys}
    validate_tensor_state(params, expected, exact=False, label="EFUF")
    before = {k: expected[k].clone() for k in keys}
    result = model.load_state_dict(params, strict=False)
    if result.unexpected_keys or keys.intersection(result.missing_keys):
        raise ValueError("Model did not consume all EFUF projector tensors")
    changes = {k: int((before[k] != expected[k]).sum()) for k in sorted(keys)}
    if not any(changes.values()):
        raise ValueError("EFUF did not change the base projector")
    return changes


def consume_legacy_rotary_buffers(state, expected, rotary_buffers, *, restore_halluvl=False):
    """Check old LLaVA-RLHF's persisted buffers against their regenerated values.

    Transformers 4.34.1 registers inv_freq as nonpersistent. The older SFT
    shard indices serialize it, but no parameter may be skipped as a buffer.
    """
    import torch

    consumed = set(state) & rotary_buffers.keys() - expected.keys()
    for name in consumed:
        value, generated = state[name], rotary_buffers[name].detach().cpu()
        if (not isinstance(value, torch.Tensor) or value.shape != generated.shape
                or not value.is_floating_point() or not torch.isfinite(value).all().item()):
            raise ValueError(f"Legacy rotary buffer differs from the model configuration: {name}")
        # Older releases serialize this deterministic buffer in the saved
        # model dtype. Compare exactly after rounding to the coarser dtype.
        dtype = max((value.dtype, generated.dtype), key=lambda d: torch.finfo(d).eps)
        if not torch.equal(value.to(dtype), generated.to(dtype)):
            # Only the 7B HalluVL-DPO release serialized slightly different frequencies.
            if (restore_halluvl and len(rotary_buffers) == 32 and value.shape == (64,)
                    and torch.allclose(value.float(), generated.float(), rtol=.006, atol=0)):
                rotary_buffers[name].copy_(value)
                if torch.equal(rotary_buffers[name].cpu(), value.to(generated.dtype)):
                    continue
            raise ValueError(f"Legacy rotary buffer differs from the model configuration: {name}")
    return consumed


def apply_full_checkpoint(model, root, manifest, *, allow_legacy_rotary=False, restore_halluvl=False):
    """Reload all tensors after CLIP exists, including published vision weights."""
    names = [name for name in manifest["files"]
             if name.endswith((".safetensors", ".bin"))
             and not name.startswith(("adapter_", "non_lora", "training_args", "optimizer"))]
    if not names:
        raise ValueError("Full release manifest has no model parameter files")
    expected = model.state_dict()
    seen = set()
    legacy = set()
    rotary_buffers = ({name: value for name, value in model.named_buffers()
                       if re.fullmatch(r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq", name)}
                      if allow_legacy_rotary or restore_halluvl else {})
    if restore_halluvl and (len(rotary_buffers) != 32 or any(v.shape != (64,) for v in rotary_buffers.values())):
        raise ValueError("HalluVL-DPO requires 32 LLaVA-7B rotary buffers")
    vision = 0
    for name in sorted(names):
        state = load_tensor_file(contained_file(root, name))
        if (seen | legacy).intersection(state):
            raise ValueError("Duplicated full-checkpoint tensors across shards")
        if rotary_buffers:
            consumed = consume_legacy_rotary_buffers(state, expected, rotary_buffers,
                                                     restore_halluvl=restore_halluvl)
            legacy.update(consumed)
            if consumed:
                state = {key: value for key, value in state.items() if key not in consumed}
        validate_tensor_state(state, expected, exact=False, label="full checkpoint")
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError("Full-checkpoint tensors were ignored")
        seen.update(state)
        vision += sum("vision_tower" in key for key in state)
        del state
    missing = set(expected) - seen
    if missing:
        raise ValueError(f"Incomplete full release; missing constructed-model tensors: {sorted(missing)[:8]}")
    if not vision:
        raise ValueError("Audited full release must include its vision tensors")
    audit = {"tensor_count": len(seen), "vision_tensor_count": vision,
             "reapplied_after_vision_initialization": True}
    if restore_halluvl:
        if legacy != set(rotary_buffers):
            raise ValueError("HalluVL-DPO full release has incomplete rotary buffers")
        audit["restored_rotary_buffers"] = sorted(legacy)
    elif allow_legacy_rotary:
        audit["validated_legacy_rotary_buffers"] = sorted(legacy)
    return audit


def qwen_compat_config(root):
    """Flatten only redundant full-attention text settings for FINER and HalluVL."""
    from transformers import Qwen2_5_VLConfig
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    text = cfg.pop("text_config", None)
    if (not isinstance(text, dict) or cfg.get("use_sliding_window") is not False
            or set(text.get("layer_types") or []) != {"full_attention"}):
        raise ValueError("Expected redundant full-attention Qwen text_config")
    for key, value in text.items():
        if key not in {"layer_types", "model_type"} and value is not None and cfg.get(key) != value:
            raise ValueError(f"Conflicting Qwen text_config setting: {key}")
    return Qwen2_5_VLConfig.from_dict(cfg)


@contextmanager
def local_clip(path):
    prior = os.environ.get("LLAVA_CLIP_DIR")
    os.environ["LLAVA_CLIP_DIR"] = str(path)
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop("LLAVA_CLIP_DIR", None)
        else:
            os.environ["LLAVA_CLIP_DIR"] = prior


@dataclass
class ReleasedModel:
    model: Any
    tokenizer: Any
    image_processor: Any
    dtype: Any
    backend: str
    device: str
    audit: dict


def load_released_model(spec, *, device="cuda"):
    validate_spec(spec)
    base, base_audit = verify_artifact(spec["base_model"], role="base model")
    release, release_audit = None, None
    if spec.get("release") is not None:
        release, release_audit = verify_artifact(spec["release"], role="release")
    options = spec.get("load_options") or {}
    import torch
    dtype = torch.bfloat16
    audit = {"base_model": base_audit, "release": release_audit, "backend": spec["backend"]}
    if spec["backend"] == "llava15":
        from mvpg_run.llava_inference import load_model_and_tokenizer
        vision, vision_audit = verify_artifact(spec.get("vision_model"), role="vision model")
        audit["vision_model"] = vision_audit
        sft = None
        load_path = release if release is not None and spec["release"]["format"] == "full" else base
        if spec.get("sft_model") is not None:
            sft, audit["sft_model"] = verify_artifact(spec["sft_model"], role="SFT model")
            load_path = sft
        pre_adapter = None
        if spec.get("pre_adapter") is not None:
            pre_adapter, audit["pre_adapter"] = verify_artifact(spec["pre_adapter"], role="pre-adapter")
        with local_clip(vision):
            model, tokenizer, processor, dtype = load_model_and_tokenizer(str(load_path), 16, False, True, device)
        tower = model.get_vision_tower()
        if not tower.is_loaded:
            raise ValueError("Vision tower must be loaded before public adapter attachment")
        if sft is not None:
            audit["sft_load"] = apply_full_checkpoint(model, sft, audit["sft_model"], allow_legacy_rotary=True)
        allow_empty = options.get("allow_empty_non_lora", False)
        if pre_adapter is not None:
            model, audit["pre_adapter_load"] = load_audited_llava_adapter(
                model, pre_adapter, audit["pre_adapter"], language_only=language_only_release(spec),
                allow_empty_non_lora=allow_empty, merge=True)
        if release is not None:
            if spec["release"]["format"] == "projector":
                audit["efuf_changed_elements"] = apply_efuf_projector(model, release, release_audit)
            elif spec["release"]["format"] == "full":
                audit["full_load"] = apply_full_checkpoint(
                    model, release, release_audit, restore_halluvl=spec["id"] == "hwllava")
            else:
                model, adapter_audit = load_audited_llava_adapter(
                    model, release, release_audit, language_only=language_only_release(spec),
                    require_non_lora=requires_non_lora(spec), allow_empty_non_lora=allow_empty,
                    merge=options.get("merge_final", False))
                audit.update(adapter_audit)
    else:
        full = release is not None and spec["release"]["format"] == "full"
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Qwen2.5-VL requires a separate Transformers environment exposing Qwen2_5_VLForConditionalGeneration") from exc
        attention = options.get("attn_implementation", "eager")
        if attention not in {"eager", "sdpa"}:
            raise ValueError("Unsupported Qwen attention implementation")
        compat = {}
        if full:
            files = release_audit["files"]
            if "config.json" not in files or not any(
                    k.endswith((".bin", ".safetensors")) and not k.startswith(("adapter_", "non_lora"))
                    for k in files):
                raise ValueError("Qwen full release needs audited configuration and weights")
            compat["output_loading_info"] = True
            if spec["id"] in ("finer", "hwqwen"):
                compat["config"] = qwen_compat_config(release)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(release if full else base), torch_dtype=dtype, device_map={"": device},
            attn_implementation=attention, local_files_only=True, **compat)
        if full:
            model, info = model
            if any(info.values()):
                raise ValueError(f"Qwen full checkpoint failed loading checks: {str(info)[:1500]}")
            audit["loading_info"] = info
        processor_options = {key: options[key] for key in ("min_pixels", "max_pixels") if key in options}
        processor = AutoProcessor.from_pretrained(str(base), local_files_only=True, **processor_options)
        processor.tokenizer.padding_side = "left"
        tokenizer = processor.tokenizer
        audit["native_processor"] = processor_options
        audit["attn_implementation"] = attention
        if release is not None and not full:
            model, audit["adapter_load"] = attach_adapter(model, release)
    model.requires_grad_(False)
    model.eval()
    return ReleasedModel(model, tokenizer, processor, dtype, spec["backend"], device, audit)
