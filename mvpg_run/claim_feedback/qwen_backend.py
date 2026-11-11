"""Native Qwen2.5-VL backend for image-local NLL and frozen-base KL updates.

The response-only head path follows Transformers 4.51's Qwen2.5-VL forward:
frozen visual embeddings, native 3-D RoPE, decoder, then the language head.
Selecting response positions before the head avoids allocating full-vocabulary
logits for hundreds of image tokens. No LLaVA prompt or image preprocessing is
applied. Unsupported model layouts fail explicitly.
"""
from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path

from .backends import LlavaBackend, decode_exact, full_vocab_reference_kl


def language_lora_targets(model):
    import torch
    targets = sorted(name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.startswith("model.layers.")
        and name.rsplit(".", 1)[-1] in ("q_proj", "v_proj"))
    if not targets:
        raise ValueError("Qwen language decoder q_proj/v_proj modules were not found")
    return targets


def completion_ids(torch, input_ids, outputs, *, eos_token_ids, pad_token_id):
    """Keep sampled tokens through the first native EOS, ignoring batch padding."""
    if (outputs.ndim != 2 or outputs.shape[0] != input_ids.shape[0]
            or outputs.shape[1] < input_ids.shape[1]
            or not torch.equal(outputs[:, :input_ids.shape[1]], input_ids)):
        raise ValueError("Qwen generation changed or omitted its prompt prefix")
    stops = {eos_token_ids} if isinstance(eos_token_ids, int) else set(eos_token_ids or [])
    result = []
    for row in outputs[:, input_ids.shape[1]:].cpu().tolist():
        stop = next((i for i, token in enumerate(row) if token in stops), None)
        if stop is not None:
            if any(token != pad_token_id for token in row[stop + 1:]):
                raise ValueError("Qwen returned non-padding tokens after EOS")
            row = row[:stop + 1]
        result.append(row)
    return result


class Qwen25VLBackend:
    def __init__(self, model_name, *, device="cuda", precision="bf16", train=False,
                 adapter_path=None, lora_rank=16, lora_alpha=32, min_pixels=None,
                 max_pixels=None, attn_implementation="sdpa"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        if precision not in ("bf16", "fp16", "fp32"):
            raise ValueError("Unsupported Qwen precision")
        if attn_implementation not in ("eager", "sdpa"):
            raise ValueError("Qwen attention implementation must be eager or sdpa")
        bounds = {key: value for key, value in (("min_pixels", min_pixels), ("max_pixels", max_pixels))
                  if value is not None}
        if any(type(value) is not int or value <= 0 for value in bounds.values()):
            raise ValueError("Qwen pixel bounds must be positive integers")
        if min_pixels is not None and max_pixels is not None and min_pixels > max_pixels:
            raise ValueError("Qwen minimum pixels exceeds maximum pixels")
        self.torch, self.device, self.model_name = torch, device, str(model_name)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        self.processor = AutoProcessor.from_pretrained(model_name, **bounds)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.image_processor = self.processor.image_processor
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name,
            torch_dtype=self.dtype, attn_implementation=attn_implementation,
            low_cpu_mem_usage=True).to(device)
        if not all(hasattr(model, key) for key in ("visual", "model", "lm_head", "get_rope_index")):
            raise ValueError("Unsupported Qwen layout; this backend requires the Transformers 4.51 interface")
        model.requires_grad_(False)
        self.lora_targets, self.adapter_config = [], {}
        if train or adapter_path:
            from peft import LoraConfig, PeftModel, get_peft_model
            if adapter_path:
                model = PeftModel.from_pretrained(model, adapter_path, is_trainable=train)
                self.lora_targets = sorted({target for cfg in model.peft_config.values()
                    for target in cfg.target_modules})
            else:
                self.lora_targets = language_lora_targets(model)
                model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=lora_alpha,
                    target_modules=self.lora_targets, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
            self.adapter_config = {name: {"r": cfg.r, "lora_alpha": cfg.lora_alpha,
                "target_modules": sorted(cfg.target_modules), "lora_dropout": cfg.lora_dropout,
                "bias": cfg.bias} for name, cfg in model.peft_config.items()}
        self.model = model
        self.base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if train:
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    if "lora_" not in name or ".model.layers." not in name or ".visual." in name:
                        raise ValueError(f"Unexpected trainable Qwen parameter: {name}")
                    parameter.data = parameter.data.float()
            if not any(p.requires_grad for p in model.parameters()):
                raise ValueError("No trainable Qwen language adapters")
            if float(getattr(self.base.config, "attention_dropout", 0.0)) != 0.0:
                raise ValueError("Online objective audits require deterministic Qwen decoder dropout")
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.requires_grad_(False)
        self.trainable = train
        model.eval()
        model.config.use_cache = not train
        template = self.processor.chat_template or self.tokenizer.chat_template
        if not isinstance(template, str):
            raise ValueError("Expected one explicit Qwen native chat template")
        self.processor_config = {
            "min_pixels": self.image_processor.min_pixels,
            "max_pixels": self.image_processor.max_pixels,
            "padding_side": "left", "attn_implementation": attn_implementation,
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "training_sampling_defaults": {"repetition_penalty": 1.0, "top_k": 50},
            "training_logits": "native_frozen_vision_mrope_decoder_response_only_head_v1"}
        self.processor_settings = self.processor_config
        self.runtime_versions = {name: version(name) for name in ("torch", "transformers", "peft")}

    def _inputs(self, records, image_root=None):
        from PIL import Image
        images, texts = [], []
        for record in records:
            path = Path(record["image"])
            path = path if path.is_absolute() else Path(image_root or ".") / path
            with Image.open(path) as image:
                image = image.convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": record["question"]}]}]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            images.append(image)
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)

    def generate(self, record, **kwargs):
        return self.generate_batch([record], **kwargs)[0]

    def generate_batch(self, records, *, image_root=None, max_new_tokens=256,
                       temperature=0.7, top_p=0.9):
        records = list(records)
        if not records:
            return []
        inputs = self._inputs(records, image_root)
        self.model.eval()
        self.base.rope_deltas = None
        self.model.config.use_cache = True
        options = dict(do_sample=temperature > 0, num_beams=1,
                       max_new_tokens=max_new_tokens, use_cache=True)
        # Preserve the previous LLaVA rollout policy rather than inheriting
        # Qwen's native repetition_penalty=1.05. Do not mutate generation_config:
        # released-model evaluation continues to use Qwen's native settings.
        if self.trainable:
            options["repetition_penalty"] = 1.0
        if temperature > 0:
            options.update(temperature=temperature)
            if self.trainable:
                options["top_k"] = 50
            if top_p is not None:
                options["top_p"] = top_p
        try:
            with self.torch.no_grad():
                outputs = self.model.generate(**inputs, **options)
        finally:
            self.model.config.use_cache = not self.trainable
        eos = self.model.generation_config.eos_token_id
        pad = self.model.generation_config.pad_token_id
        if pad is None:
            pad = self.tokenizer.pad_token_id
        ids = completion_ids(self.torch, inputs["input_ids"], outputs,
                             eos_token_ids=eos, pad_token_id=pad)
        return [dict(record, response=decode_exact(self.tokenizer, tokens), response_ids=tokens,
                     claims=[], generation={"max_new_tokens": max_new_tokens,
                         "temperature": temperature, "top_p": top_p,
                         **({"repetition_penalty": 1.0, "top_k": 50 if temperature > 0 else None}
                            if self.trainable else {})})
                for record, tokens in zip(records, ids)]

    def _response_training_inputs(self, record, ids, *, image_root=None):
        torch = self.torch
        if not ids:
            raise ValueError("Empty Qwen response")
        if decode_exact(self.tokenizer, ids) != record["response"]:
            raise ValueError("Qwen training response differs from its sampled token IDs")
        inputs = self._inputs([record], image_root)
        query = inputs["input_ids"]
        if not inputs["attention_mask"].all().item():
            raise ValueError("Single-response Qwen training unexpectedly contains padding")
        response = torch.tensor([ids], dtype=torch.long, device=self.device)
        full = torch.cat((query, response), dim=1)
        attention = torch.ones_like(full)
        context = self.base.config.max_position_embeddings
        if full.shape[1] > context:
            raise ValueError("Qwen multimodal sequence exceeds its context window")
        # Image tokens are expanded by the native processor, before this point.
        # Frozen visual features can be reused by reference and student forwards.
        with torch.no_grad():
            embeds = self.base.get_input_embeddings()(full)
            visual = self.base.visual(inputs["pixel_values"].to(self.base.visual.dtype),
                                      grid_thw=inputs["image_grid_thw"])
            mask = full == self.base.config.image_token_id
            if int(mask.sum()) != visual.shape[0]:
                raise ValueError("Qwen image token and visual feature counts differ")
            embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds),
                                          visual.to(embeds.device, embeds.dtype))
            positions, _ = self.base.get_rope_index(full,
                image_grid_thw=inputs["image_grid_thw"], attention_mask=attention)
        response_positions = torch.arange(query.shape[1], full.shape[1], device=full.device)
        if response_positions[0] < 1 or not torch.equal(full[0, response_positions], response[0]):
            raise ValueError("Qwen sampled response is not the unchanged causal tail")
        return embeds, attention, positions, response_positions, response[0]

    def _response_training_logits(self, embeds, attention, positions, response_positions):
        # Keep the visual tower in eval mode; only the decoder needs training
        # mode to activate gradient checkpointing (all configured dropout is zero).
        if self.torch.is_grad_enabled():
            self.base.model.train(self.trainable)
            if self.trainable and not embeds.requires_grad:
                embeds = embeds.detach().requires_grad_(True)
        self.base.visual.eval()
        outputs = self.base.model(inputs_embeds=embeds, attention_mask=attention,
            position_ids=positions, use_cache=False, return_dict=True)
        hidden = outputs[0][0, response_positions - 1].to(self.base.lm_head.weight.dtype)
        return self.base.lm_head(hidden).float()

    def token_nll(self, record, ids, *, image_root=None):
        import torch.nn.functional as F
        embeds, attention, positions, tail, response = self._response_training_inputs(record, ids, image_root=image_root)
        logits = self._response_training_logits(embeds, attention, positions, tail)
        return F.cross_entropy(logits, response, reduction="none")

    def token_nll_and_reference_kl(self, record, ids, *, image_root=None):
        import torch.nn.functional as F
        disable = getattr(self.model, "disable_adapter", None)
        if not callable(disable) or any(p.requires_grad and "lora_" not in n for n, p in self.model.named_parameters()):
            raise ValueError("Qwen reference KL requires an adapter-only student and a frozen base")
        if any(getattr(m, "disable_adapters", False) is True for m in self.model.modules()):
            raise ValueError("Qwen student adapters are already disabled")
        modes = [(m, m.training) for m in self.model.modules()]
        trainability = [(p, p.requires_grad) for p in self.model.parameters()]
        try:
            self.model.eval()
            with disable(), self.torch.no_grad():
                embeds, attention, positions, tail, response = self._response_training_inputs(record, ids, image_root=image_root)
                reference = self._response_training_logits(embeds, attention, positions, tail)
        finally:
            for module, mode in modes:
                module.training = mode
            for parameter, trainable in trainability:
                parameter.requires_grad_(trainable)
        student = self._response_training_logits(embeds, attention, positions, tail)
        return F.cross_entropy(student, response, reduction="none"), full_vocab_reference_kl(student, reference)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(str(path), safe_serialization=False)
        self.processor.save_pretrained(str(path))

    load_checkpoint = LlavaBackend.load_checkpoint
