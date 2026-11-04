"""Frozen adapters for the released SpanCalib-VLM models.

The network layout and inference conventions follow the author's MIT-labelled
Hugging Face release, amanuelbyte/SpanCalib-VLM-Multimodal, revision
2b88199488f77227c92b4cdaf6ed8217feb94b19, and the corresponding project:
https://github.com/Aman-byte1/Hallucination-Detection-in-LVLMs .

This adapter deliberately exposes the released-code fusion separately from the
paper's weighted-fusion equation. It uses deterministic generation, strict JSON
and source-quote validation, and fails on missing images/weights/truncation.
No reference labels, detector scores, or gold spans enter either model.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re


LABELS = frozenset({"invention", "mischaracterization", "OCR", "miscounting"})
CATEGORY_NAMES = {0: "none", 1: "invention", 2: "mischaracterization", 3: "OCR", 4: "miscounting"}
GENERATIVE_SYSTEM_PROMPT = '''You are a hallucination detector. Check if text responses about images contain factual errors.

RULES:
- Output ONLY a JSON array: [{"text": "<wrong>", "label": "<type>", "prob": 0.9}] or []
- Quote 1-3 words MAXIMUM - the specific wrong part
- Correct labels: invention, mischaracterization, OCR, miscounting
- Be AGGRESSIVE - flag anything that seems wrong
- If the text says something exists and it doesn't, that's invention
- If the text says something is X color/shape/size but it's different, that's mischaracterization
- If the text says wrong number, that's miscounting
- If the text misquotes text from image, that's OCR
- Do NOT flag opinions ("beautiful", "nice") or hedging ("appears", "seems")

EXAMPLES (image → text → output):
- Image has red car, text says "blue car" → [{"text": "blue", "label": "mischaracterization", "prob": 0.9}]
- Image has 3 dogs, text says "five dogs" → [{"text": "five", "label": "miscounting", "prob": 0.9}]
- Image has no cat, text says "the cat sits" → [{"text": "cat", "label": "invention", "prob": 0.9}]
- Image has cat with white fur, text says "black fur" → [{"text": "black", "label": "mischaracterization", "prob": 0.9}]
- Image shows sign "STOP", text says "sign says GO" → [{"text": "GO", "label": "OCR", "prob": 0.9}]
- Image has 2 birds, text says "birds" (no count) → []
- Image has mushroom with cap, text says "has a cap" → []

Output:'''
PROTOCOL = {
    "name": "released_spancalib_union_calibrated_strict_v1",
    "tagger_repo": "amanuelbyte/SpanCalib-VLM-Multimodal",
    "tagger_revision": "2b88199488f77227c92b4cdaf6ed8217feb94b19",
    "generator_repo": "amanuelbyte/Qwen3.5-4B-SHROOM-SFT",
    "generator_revision": "7afed4f121b78bec92ff762010c4259e1b802194",
    "tagger_input": "Question: {question}\\nResponse: {response}",
    "tagger_probability": "head.prob_calibrator; not sigmoid(span_logits)",
    "tagger_threshold": 0.5,
    "tagger_to_chars": "threshold tokens; contiguous spans; span mean rounded to 4 decimals; expand spans to character probabilities",
    "fusion": "where(generative_char_probability > 0, maximum(tagger_char_probability, .45), tagger_char_probability * .35)",
    "final_threshold": 0.4,
    "paper_difference": "Published paper equation 3 uses .55*tagger+.45*generative binary mask; this adapter reproduces released union_calibrated code instead.",
    "binary_decision_note": "At threshold .4, released union fusion selects exactly positive-probability generative span characters; tagger changes confidence, not these binary locations.",
    "generation_adaptation": "greedy, enable_thinking=False, max_new_tokens=512; invalid/truncated JSON abstains",
    "quote_policy": "exact case-sensitive quote, all exact occurrences (including overlapping); no fuzzy repair",
    "safety_adaptations": "strict full state loading; no white-image fallback; reject text truncation; response start is known prefix length rather than str.find",
}


def _prob(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Probability must be finite and in [0,1]")
    return float(value)


def build_user_prompt(question, response):
    if not isinstance(question, str) or not isinstance(response, str) or not response.strip():
        raise ValueError("Question must be text and response nonempty text")
    return (f"IMAGE QUESTION: {question}\n\nRESPONSE TO CHECK: {response}\n\n"
            "Find factual errors. Flag anything that seems wrong.\n"
            "Quote 1-3 wrong words only. Output JSON array or [].")


def parse_generative_output(raw_text, response, *, truncated=False):
    """Return exact source spans; malformed output is never an empty clean list.

    Only complete leading think blocks and a whole-output Markdown fence may be
    removed. Repeated/overlapping source quotes and duplicate predictions remain
    explicit, with occurrence and prediction indices for later auditing.
    """
    if truncated:
        raise ValueError("Truncated generative output")
    if not isinstance(raw_text, str) or not isinstance(response, str):
        raise ValueError("Raw output and response must be text")
    text = raw_text.strip()
    if text.startswith("<think>"):
        match = re.match(r"\A<think>.*?</think>\s*", text, flags=re.DOTALL)
        if match is None:
            raise ValueError("Unclosed thinking wrapper")
        text = text[match.end():]
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL | re.IGNORECASE)
        if match is None:
            raise ValueError("Incomplete or trailing Markdown wrapper")
        text = match.group(1).strip()
    value = json.loads(text)
    if not isinstance(value, list):
        raise ValueError("Detector output must be one JSON array")
    result = []
    for index, row in enumerate(value):
        if not isinstance(row, dict) or set(row) != {"text", "label", "prob"}:
            raise ValueError("Span requires exactly text, label and prob")
        quote, label = row["text"], row["label"]
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("Span quote must be nonempty text")
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError("Unknown hallucination label")
        probability = _prob(row["prob"])
        matches = [m.start() for m in re.finditer(r"(?=" + re.escape(quote) + r")", response)]
        if not matches:
            raise ValueError("Quoted span is absent from the original response")
        for occurrence, start in enumerate(matches):
            result.append({"start": start, "end": start + len(quote), "text": quote,
                "label": label, "prob": probability, "prediction_index": index,
                "occurrence_index": occurrence, "occurrences": len(matches),
                "quote_words": len(quote.split())})
    return result


def spans_to_char_probabilities(spans, response_length):
    if type(response_length) is not int or response_length < 0:
        raise ValueError("Invalid response length")
    probabilities = [0.0] * response_length
    for span in spans:
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= response_length:
            raise ValueError("Span lies outside the original response")
        probability = _prob(span.get("prob"))
        for index in range(start, end):
            probabilities[index] = max(probabilities[index], probability)
    return probabilities


def reconstruct_tagger_spans(token_probs, token_categories, offsets, response, *, threshold=0.5):
    """Match the released evaluate.py float32 character projection/rounding."""
    import numpy as np
    threshold = _prob(threshold)
    if len(token_probs) != len(token_categories) or len(offsets) != len(token_probs):
        raise ValueError("Tagger output lengths differ")
    probabilities = np.zeros(len(response), dtype=np.float32)
    categories = np.zeros(len(response), dtype=np.int64)
    for probability, category, offset in zip(token_probs, token_categories, offsets):
        probability = _prob(probability)
        if type(category) is not int or category not in CATEGORY_NAMES:
            raise ValueError("Invalid tagger category")
        if not isinstance(offset, (list, tuple)) or len(offset) != 2:
            raise ValueError("Invalid tagger offset")
        start, end = offset
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(response):
            raise ValueError("Tagger offset lies outside response")
        if start < end and probability >= threshold:
            probabilities[start:end] = np.maximum(probabilities[start:end], probability)
            categories[start:end] = category
    spans, start = [], None
    for index in range(len(response) + 1):
        active = index < len(response) and probabilities[index] >= threshold
        if active and start is None:
            start = index
        elif not active and start is not None:
            category = int(np.bincount(categories[start:index]).argmax())
            spans.append({"start": start, "end": index, "label": CATEGORY_NAMES[category],
                          "prob": round(float(np.mean(probabilities[start:index])), 4)})
            start = None
    return spans


def fuse_char_probabilities(tagger_probabilities, generated_spans, response_length):
    if len(tagger_probabilities) != response_length:
        raise ValueError("Tagger character probability length differs")
    tagger = [_prob(value) for value in tagger_probabilities]
    generated = spans_to_char_probabilities(generated_spans, response_length)
    return [max(t, .45) if g > 0 else t * .35 for t, g in zip(tagger, generated)]


def contiguous_spans(probabilities, *, threshold=0.4):
    threshold = _prob(threshold)
    values = [_prob(value) for value in probabilities]
    result, start = [], None
    for index in range(len(values) + 1):
        active = index < len(values) and values[index] >= threshold
        if active and start is None:
            start = index
        elif not active and start is not None:
            result.append({"start": start, "end": index, "label": "invention",
                           "prob": round(sum(values[start:index]) / (index - start), 4)})
            start = None
    return result


def _image(path):
    from PIL import Image
    with Image.open(path) as source:
        return source.convert("RGB")


def _network(text_root, vision_root):
    """Build exactly the released parameter layout without fetching base weights."""
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel, SiglipVisionConfig, SiglipVisionModel

    class Head(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            def branch(size, sigmoid=False):
                layers = [nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(.1), nn.Linear(hidden // 2, size)]
                return nn.Sequential(*(layers + [nn.Sigmoid()] if sigmoid else layers))
            self.span_classifier = branch(1)
            self.prob_calibrator = branch(1, True)
            self.category_classifier = branch(5)

        def forward(self, states):
            return self.span_classifier(states).squeeze(-1), self.prob_calibrator(states).squeeze(-1), self.category_classifier(states)

    class Fusion(nn.Module):
        def __init__(self, hidden, vision_hidden):
            super().__init__()
            self.proj_v = nn.Linear(vision_hidden, hidden) if hidden != vision_hidden else nn.Identity()
            self.cross_attn = nn.MultiheadAttention(hidden, 8, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
            self.dropout = nn.Dropout(.1)

        def forward(self, text, vision):
            projected = self.proj_v(vision)
            attention, _ = self.cross_attn(query=text, key=projected, value=projected)
            return self.norm(text + self.dropout(attention))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = AutoConfig.from_pretrained(text_root, local_files_only=True, trust_remote_code=False)
            self.backbone = AutoModel.from_config(self.config, trust_remote_code=False)
            vision_config = json.loads((Path(vision_root) / "config.json").read_text(encoding="utf-8"))
            vision_config = SiglipVisionConfig.from_dict(vision_config.get("vision_config", vision_config))
            self.vision_encoder = SiglipVisionModel(vision_config)
            hidden = self.config.hidden_size
            self.vision_fusion = Fusion(hidden, vision_config.hidden_size)
            self.head = Head(hidden)

        def forward(self, input_ids, attention_mask, pixel_values):
            text = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            vision = self.vision_encoder(pixel_values=pixel_values).last_hidden_state
            span, probability, category = self.head(self.vision_fusion(text, vision))
            return {"span_logits": span, "pred_probs": probability, "cat_logits": category}
    return Network()


class SpanCalibTagger:
    def __init__(self, checkpoint, text_root, vision_root, *, device="cuda"):
        import torch
        from transformers import AutoTokenizer, SiglipImageProcessor
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(text_root, use_fast=True, local_files_only=True, trust_remote_code=False)
        if not self.tokenizer.is_fast:
            raise ValueError("Exact tagger character offsets require a fast tokenizer")
        self.processor = SiglipImageProcessor.from_pretrained(vision_root, local_files_only=True)
        model = _network(text_root, vision_root)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict) or not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError("Tagger checkpoint must be the released tensor state_dict")
        model.load_state_dict(state, strict=True, assign=True)
        self.model = model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    def __call__(self, path, question, response):
        prefix = f"Question: {question}\nResponse: "
        encoded = self.tokenizer(prefix + response, truncation=False, return_offsets_mapping=True, return_tensors="pt")
        if encoded["input_ids"].shape[1] > 512:
            raise ValueError("Tagger input exceeds the released 512-token limit; refusing silent truncation")
        offsets = encoded.pop("offset_mapping")[0].tolist()
        adjusted = [[s - len(prefix), e - len(prefix)] if s >= len(prefix) and e > len(prefix) else [0, 0]
                    for s, e in offsets]
        pixels = self.processor(images=_image(path), return_tensors="pt")["pixel_values"].to(self.device)
        with self.torch.inference_mode():
            result = self.model(input_ids=encoded["input_ids"].to(self.device),
                attention_mask=encoded["attention_mask"].to(self.device), pixel_values=pixels)
        probabilities = result["pred_probs"][0].float().cpu().tolist()
        categories = result["cat_logits"][0].argmax(-1).cpu().tolist()
        spans = reconstruct_tagger_spans(probabilities, categories, adjusted, response)
        return {"token_probabilities": probabilities, "token_categories": categories,
                "response_offsets": adjusted, "spans": spans,
                "char_probabilities": spans_to_char_probabilities(spans, len(response)),
                "input_tokens": int(encoded["input_ids"].shape[1])}


class SpanCalibGenerator:
    def __init__(self, root, *, device="cuda", precision="bf16", max_new_tokens=512):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        if precision not in ("bf16", "fp16", "fp32") or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Invalid generation precision/token budget")
        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(root, torch_dtype=dtype,
            local_files_only=True, trust_remote_code=False).to(device).eval().requires_grad_(False)

    def __call__(self, path, question, response):
        messages = [{"role": "system", "content": GENERATIVE_SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image", "image": _image(path)},
             {"type": "text", "text": build_user_prompt(question, response)}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor(text=[text], images=[messages[1]["content"][0]["image"]],
                                padding=True, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        ids = inputs["input_ids"]
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens, use_cache=True)
        if outputs.ndim != 2 or outputs.shape[0] != 1 or not self.torch.equal(outputs[:, :ids.shape[1]], ids):
            raise ValueError("Generator omitted or changed input prefix")
        suffix = outputs[0, ids.shape[1]:].cpu().tolist()
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        token_eos = self.processor.tokenizer.eos_token_id
        if token_eos is not None:
            eos.add(token_eos)
        stopped = any(token in eos for token in suffix)
        raw = self.processor.tokenizer.decode(suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return {"raw_answer": raw, "response_ids": suffix, "input_tokens": int(ids.shape[1]),
                "generated_tokens": len(suffix), "truncated": not stopped,
                "finish_reason": "eos" if stopped else "token_limit"}


class SpanCalibVerifier:
    """Image + question + full claim/answer, with no reference-label argument."""
    def __init__(self, generative_root=None, tagger_checkpoint=None, text_root=None, vision_root=None,
                 *, device="cuda", precision="bf16", max_new_tokens=512, generator=None, tagger=None):
        self.generator = generator or SpanCalibGenerator(generative_root, device=device,
            precision=precision, max_new_tokens=max_new_tokens)
        self.tagger = tagger or SpanCalibTagger(tagger_checkpoint, text_root, vision_root, device=device)

    def generate_only(self, path, question, response):
        generated = self.generator(path, question, response)
        try:
            spans = parse_generative_output(generated["raw_answer"], response, truncated=generated.get("truncated", False))
        except ValueError as exc:
            return dict(generated, label=None, error=str(exc), spans=None)
        positive = any(span["prob"] > 0 for span in spans)
        return dict(generated, label="unsupported" if positive else "supported", spans=spans, error=None,
                    repeated_quote_predictions=len({s["prediction_index"] for s in spans if s["occurrences"] > 1}))

    def tagger_prediction(self, path, question, response):
        return self.tagger(path, question, response)

    def __call__(self, path, question, response):
        tagger = self.tagger_prediction(path, question, response)
        generated = self.generate_only(path, question, response)
        result = {"protocol": PROTOCOL["name"], "raw_answer": generated["raw_answer"],
                  "generator": generated, "tagger": tagger, "error": generated["error"]}
        if generated["error"] is not None:
            return dict(result, label=None, fused_char_probabilities=None, fused_spans=None)
        fused = fuse_char_probabilities(tagger["char_probabilities"], generated["spans"], len(response))
        spans = contiguous_spans(fused)
        return dict(result, label="unsupported" if spans else "supported",
                    fused_char_probabilities=fused, fused_spans=spans)
