"""FaithScore's released LLaVA-1.5 fact-verification prompt, frozen baseline.

Reference: https://github.com/bcdnlp/FAITHSCORE (MIT), framework.py stage3
and llava15.py. This adaptation uses greedy generation with a 32-token budget
instead of the release's sampling=.2/max1024, and records malformed outputs as
abstentions. The original contains-yes rule is retained separately for audit.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
import re
import threading

from .backends import generated_response_ids
from mvpg_run.eval_batch import BoundedImageCache, ordered_batch_map


STATEMENT_TEMPLATE = "Statement: {claim} Is this statement is right according to the image? Please answer yes or no."
PROTOCOL = {
    "name": "faithscore_llava15_verification_greedy_strict_v1",
    "source": "https://github.com/bcdnlp/FAITHSCORE",
    "stage": "fact verification only; no decomposition or caption generation",
    "statement_template": STATEMENT_TEMPLATE,
    "conversation": "llava_v1",
    "image_preprocessing": "original RGB image passed directly to CLIP processor; no square canvas padding",
    "decoding": "greedy, num_beams=1, max_new_tokens=32 default; frozen model without adapters",
    "strict_parse": "first answer yes/no; directly combined yes-and-no alternatives and truncation abstain",
    "paper_legacy_parse": "supported if 'yes' occurs anywhere in decoded output, unsupported otherwise",
}


def parse_answer(raw, *, truncated=False):
    if not isinstance(raw, str):
        raise ValueError("Verifier response must be text")
    legacy = "supported" if "yes" in raw.lower() else "unsupported"
    text = raw.strip()
    match = re.match(r"^(yes|no)(?=$|[\s,.!?:;/])", text, flags=re.IGNORECASE)
    ambiguous = bool(re.match(r"^(?:yes\s*(?:and|or|/)\s*no|no\s*(?:and|or|/)\s*yes)\b", text, flags=re.IGNORECASE))
    if truncated or match is None or ambiguous:
        return {"label": None, "label_code": "invalid", "paper_legacy_label": legacy,
                "error": "truncated" if truncated else "ambiguous" if ambiguous else "invalid_answer"}
    code = match.group(1).lower()
    return {"label": "supported" if code == "yes" else "unsupported", "label_code": code,
            "paper_legacy_label": legacy, "error": None}


class FaithScoreVerifier:
    def __init__(self, model_name, *, device="cuda", precision="bf16", max_new_tokens=32):
        import torch
        from mvpg_run.llava_inference import load_model_and_tokenizer
        if precision not in ("bf16", "fp16", "fp32") or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Invalid precision/token budget")
        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        self.model_name = str(model_name)
        self.model, self.tokenizer, self.image_processor, self.dtype = load_model_and_tokenizer(
            model_name, bits=16, fp16=precision == "fp16", bf16=precision == "bf16", device=device)
        self.model.eval().requires_grad_(False)
        self._shared_model = False
        self._inference_lock = threading.Lock()

    @classmethod
    def from_backend(cls, backend, *, model_name=None, max_new_tokens=32):
        """Reuse a student's frozen base, with its LoRA disabled for verification.

        This is for a serial rollout/feedback/update loop, with no outstanding
        student backward pass. It does not permit concurrent student training.
        No model weights are copied or reloaded, and student trainability is not
        changed at construction. The caller verifies that the requested verifier
        checkpoint and precision match this backend's original frozen base.
        """
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Invalid verifier token budget")
        model = backend.model
        if not callable(getattr(model, "disable_adapter", None)):
            raise ValueError("Shared verification requires a disable_adapter context")
        if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
            raise ValueError("Shared verification requires all non-LoRA parameters frozen")
        if any(getattr(module, "disable_adapters", False) is True for module in model.modules()):
            raise ValueError("Student adapters must be enabled before shared verification")
        name = model_name if model_name is not None else getattr(backend, "model_name", None)
        if not name:
            raise ValueError("Shared verification requires the original base model name")
        verifier = cls.__new__(cls)
        verifier.torch, verifier.device, verifier.dtype = backend.torch, backend.device, backend.dtype
        verifier.model, verifier.tokenizer = model, backend.tokenizer
        verifier.image_processor = backend.image_processor
        verifier.model_name, verifier.max_new_tokens = str(name), max_new_tokens
        verifier._shared_model = True
        # Multiple verifier facades for one student must not overlap their
        # temporary adapter/config changes. Training itself remains serial.
        lock = getattr(model, "_faithscore_verification_lock", None)
        if lock is None:
            lock = threading.Lock()
            model._faithscore_verification_lock = lock
        verifier._inference_lock = lock
        return verifier

    @contextmanager
    def _frozen_inference(self):
        """Temporarily use the frozen model and restore state even on failure."""
        lock = getattr(self, "_inference_lock", None)
        if lock is None:
            lock = self._inference_lock = threading.Lock()
        if not lock.acquire(blocking=False):
            raise RuntimeError("FaithScore verification cannot overlap on a shared model")
        missing = object()
        modes, trainability, config_states, generation_states = [], [], [], []
        try:
            modules = list(self.model.modules()) if callable(getattr(self.model, "modules", None)) else [self.model]
            modes = [(module, module.training) for module in modules if hasattr(module, "training")]
            parameters = self.model.parameters() if callable(getattr(self.model, "parameters", None)) else []
            trainability = [(parameter, parameter.requires_grad) for parameter in parameters]
            shared = getattr(self, "_shared_model", False)
            if shared:
                if any(p.requires_grad and "lora_" not in n for n, p in self.model.named_parameters()):
                    raise ValueError("Shared verification requires all non-LoRA parameters frozen")
                if any(getattr(module, "disable_adapters", False) is True for module in modules):
                    raise RuntimeError("Student adapters were already disabled before verification")
            configs = {id(config): config for module in modules
                       if (config := getattr(module, "config", None)) is not None}
            config_states = [(config, name, getattr(config, name, missing))
                             for config in configs.values() for name in ("use_cache", "cache_shape")]
            # HF/PEFT may mutate or replace generation_config during generate.
            # Give generation disposable config objects, retaining the original
            # references and attribute presence for every owner in the model.
            generation_states = [(module, vars(module).get("generation_config", missing)) for module in modules]
            copies = {}
            for module, value in generation_states:
                if value is not missing:
                    if id(value) not in copies:
                        copies[id(value)] = copy.deepcopy(value)
                    module.generation_config = copies[id(value)]
            if callable(getattr(self.model, "eval", None)):
                self.model.eval()
            self.model.config.use_cache = True
            self.model.config.cache_shape = (2048,)
            context = self.model.disable_adapter() if shared else nullcontext()
            with context, self.torch.inference_mode():
                yield
        finally:
            for module, value in generation_states:
                if value is missing:
                    if "generation_config" in vars(module):
                        delattr(module, "generation_config")
                else:
                    module.generation_config = value
            for config, name, value in config_states:
                if value is missing:
                    if hasattr(config, name):
                        delattr(config, name)
                else:
                    setattr(config, name, value)
            # Older PEFT versions re-enable adapter gradients on context exit.
            for parameter, requires_grad in trainability:
                parameter.requires_grad_(requires_grad)
            for module, training in modes:
                module.training = training
            lock.release()

    def query_ids(self, statement):
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token
        from utils.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        image_token = DEFAULT_IMAGE_TOKEN
        if self.model.config.mm_use_im_start_end:
            image_token = DEFAULT_IM_START_TOKEN + image_token + DEFAULT_IM_END_TOKEN
        conversation = conv_templates["llava_v1"].copy()
        conversation.append_message(conversation.roles[0], image_token + "\n" + statement)
        conversation.append_message(conversation.roles[1], None)
        return tokenizer_image_token(conversation.get_prompt(), self.tokenizer, return_tensors="pt")

    def __call__(self, path, question, response):
        return self.verify_batch([(path, question, response)], batch_size=1)[0]

    def _preprocess(self, path):
        from PIL import Image
        with Image.open(path) as original:
            image = original.convert("RGB")
        return self.image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]

    def verify_batch(self, items, *, batch_size):
        """Verify (path, question, claim) rows in equal-length batches."""
        images = BoundedImageCache(self._preprocess, max_size=4)

        def prepared():
            for path, _, response in items:
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("Fact must be nonempty text")
                statement = STATEMENT_TEMPLATE.format(claim=response)
                yield str(path), self.query_ids(statement)

        def predict(batch):
            paths, queries = zip(*batch)
            ids = self.torch.stack(queries).to(self.device)
            pixels = self.torch.stack([images.get(path) for path in paths]).to(
                device=self.device, dtype=self.dtype)
            return self._predict_batch(ids, pixels)

        return [prediction for _, prediction in ordered_batch_map(
            prepared(), predict, batch_size=batch_size, batch_key=lambda item: item[1].numel())]

    def _predict_batch(self, ids, pixels):
        with self._frozen_inference():
            outputs = self.model.generate(input_ids=ids, images=pixels,
                attention_mask=self.torch.ones_like(ids), do_sample=False, num_beams=1,
                max_new_tokens=self.max_new_tokens, use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
        responses = generated_response_ids(self.torch, self.tokenizer, ids, outputs, source="Verifier")
        return [self._prediction(suffix, ids.shape[1]) for suffix in responses]

    def _prediction(self, suffix, input_tokens):
        eos = self.tokenizer.eos_token_id
        truncated = eos is None or eos not in suffix
        raw = self.tokenizer.decode(suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return {"protocol": PROTOCOL["name"], "model_name": self.model_name,
                "raw_answer": raw, "response_ids": suffix, "generated_tokens": len(suffix),
                "input_tokens": input_tokens, "truncated": truncated,
                **parse_answer(raw, truncated=truncated)}
