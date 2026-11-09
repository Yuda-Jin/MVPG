"""FaithScore's released LLaVA-1.5 fact-verification prompt, frozen baseline.

Reference: https://github.com/bcdnlp/FAITHSCORE (MIT), framework.py stage3
and llava15.py. This adaptation uses greedy generation with a 32-token budget
instead of the release's sampling=.2/max1024, and records malformed outputs as
abstentions. The original contains-yes rule is retained separately for audit.
"""
from __future__ import annotations

import re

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
        self.model.config.use_cache = True
        self.model.config.cache_shape = (2048,)
        with self.torch.inference_mode():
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
