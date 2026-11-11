from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from mvpg_run.claim_feedback.qwen_backend import Qwen25VLBackend, completion_ids, language_lora_targets


def test_qwen_completion_keeps_native_eos_and_rejects_changed_prefix_or_trailing_text():
    prompts = torch.tensor([[0, 1, 2], [3, 4, 5]])
    output = torch.tensor([[0, 1, 2, 6, 8, 9], [3, 4, 5, 7, 9, 9]])
    assert completion_ids(torch, prompts, output, eos_token_ids=[8, 9], pad_token_id=9) == [[6, 8], [7, 9]]
    output[0, -1] = 2
    with pytest.raises(ValueError, match="after EOS"):
        completion_ids(torch, prompts, output, eos_token_ids=[8, 9], pad_token_id=9)
    with pytest.raises(ValueError, match="prompt prefix"):
        completion_ids(torch, prompts, output[:, 1:], eos_token_ids=[8, 9], pad_token_id=9)


def test_qwen_targets_exclude_vision_and_head():
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.ModuleDict({
        "q_proj": torch.nn.Linear(2, 2), "v_proj": torch.nn.Linear(2, 2), "k_proj": torch.nn.Linear(2, 2)})])
    model.visual = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(2, 2)})
    model.lm_head = torch.nn.Linear(2, 2)
    assert language_lora_targets(model) == ["model.layers.0.q_proj", "model.layers.0.v_proj"]


class ToyTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(65 + token) for token in ids)


class ToyVisual(torch.nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, pixels, grid_thw):
        self.calls += 1
        assert grid_thw.tolist() == [[1, 1, 2]]
        return pixels


class ToyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_weight = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3, 0.4]))
        self.disable_adapters = False

    def forward(self, *, inputs_embeds, attention_mask, position_ids, use_cache, return_dict):
        self.last_positions = position_ids.clone()
        assert not use_cache
        hidden = inputs_embeds.cumsum(dim=1) + position_ids[0].unsqueeze(-1) / 10
        if not self.disable_adapters:
            hidden = hidden + self.lora_weight
        return (hidden,)


class ToyBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(9)
        self.embed = torch.nn.Embedding(20, 4)
        self.visual = ToyVisual()
        self.model = ToyDecoder()
        self.lm_head = torch.nn.Linear(4, 20, bias=False)
        self.config = SimpleNamespace(image_token_id=19, max_position_embeddings=128)
        self.embed.requires_grad_(False)
        self.lm_head.requires_grad_(False)

    def get_input_embeddings(self):
        return self.embed

    def get_rope_index(self, ids, **kwargs):
        length = ids.shape[1]
        return torch.stack([torch.arange(length)[None] + i for i in range(3)]), torch.zeros(1)

    @contextmanager
    def disable_adapter(self):
        self.model.disable_adapters = True
        try:
            yield
        finally:
            self.model.disable_adapters = False


def toy_backend():
    b = Qwen25VLBackend.__new__(Qwen25VLBackend)
    b.torch, b.device, b.dtype = torch, "cpu", torch.float32
    b.model = b.base = ToyBase()
    b.trainable = True
    b.tokenizer = ToyTokenizer()
    b._inputs = lambda records, image_root: {
        "input_ids": torch.tensor([[1, 19, 19, 3]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "pixel_values": torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1]]),
        "image_grid_thw": torch.tensor([[1, 1, 2]])}
    return b


def test_qwen_native_causal_positions_and_visual_expansion_match_full_head():
    b = toy_backend()
    record = {"response": "FG"}
    embeds, attention, positions, tail, response = b._response_training_inputs(record, [5, 6])
    assert tail.tolist() == [4, 5]
    assert torch.equal(embeds[0, 1:3], b._inputs(None, None)["pixel_values"])
    logits = b._response_training_logits(embeds, attention, positions, tail)
    hidden = b.base.model(inputs_embeds=embeds, attention_mask=attention,
                          position_ids=positions, use_cache=False, return_dict=True)[0]
    native_full = b.base.lm_head(hidden)
    torch.testing.assert_close(logits, native_full[0, 3:5], rtol=1e-6, atol=1e-6)
    assert torch.equal(b.base.model.last_positions, positions)
    expected = torch.nn.functional.cross_entropy(native_full[0, 3:5], response, reduction="none")
    torch.testing.assert_close(b.token_nll(record, [5, 6]), expected, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="sampled token"):
        b._response_training_inputs({"response": "altered"}, [5, 6])


def test_qwen_reference_uses_frozen_base_then_differentiable_student_with_shared_image_features():
    b = toy_backend()
    flags = [(p, p.requires_grad) for p in b.model.parameters()]
    nll, kl = b.token_nll_and_reference_kl({"response": "FG"}, [5, 6])
    assert kl.shape == nll.shape == (2,)
    assert torch.all(kl > 0)
    assert b.base.visual.calls == 1
    assert not b.base.model.disable_adapters
    assert all(p.requires_grad == old for p, old in flags)
    gradient, = torch.autograd.grad(kl.mean(), [b.base.model.lora_weight])
    assert gradient.norm() > 0
    assert not any(p.requires_grad for p in b.base.embed.parameters())
    assert not any(p.requires_grad for p in b.base.lm_head.parameters())


def test_qwen_identical_reference_has_exact_zero_loss_and_gradient():
    b = toy_backend()
    with torch.no_grad():
        b.base.model.lora_weight.zero_()
    _, kl = b.token_nll_and_reference_kl({"response": "FG"}, [5, 6])
    assert torch.equal(kl, torch.zeros_like(kl))
    gradient, = torch.autograd.grad(kl.mean(), [b.base.model.lora_weight])
    assert torch.equal(gradient, torch.zeros_like(gradient))


def test_qwen_rollout_pins_sampling_policy_without_changing_native_evaluation_defaults():
    b = toy_backend()
    b.model.generation_config = SimpleNamespace(
        eos_token_id=[8, 9], pad_token_id=9, repetition_penalty=1.05, top_k=77)
    seen = []

    def generate(**kwargs):
        seen.append(kwargs)
        return torch.cat((kwargs["input_ids"], torch.tensor([[5, 8]])), dim=1)

    b.model.generate = generate
    records = [{"id": "sample", "response": ""}]
    row, = b.generate_batch(records, temperature=.7, top_p=.9)
    assert seen[-1]["repetition_penalty"] == 1.0
    assert seen[-1]["top_k"] == 50
    assert seen[-1]["temperature"] == .7 and seen[-1]["top_p"] == .9
    assert row["generation"]["repetition_penalty"] == 1.0
    assert row["generation"]["top_k"] == 50
    assert b.model.generation_config.repetition_penalty == 1.05
    assert b.model.generation_config.top_k == 77
    b.generate_batch(records, temperature=0, top_p=None)
    assert seen[-1]["repetition_penalty"] == 1.0 and "top_k" not in seen[-1]
    b.trainable = False
    b.generate_batch(records, temperature=0, top_p=None)
    assert not any(key in seen[-1] for key in ("repetition_penalty", "top_k", "top_p", "temperature"))
    assert b.model.generation_config.repetition_penalty == 1.05


def test_qwen_legacy_cli_defaults_and_worker_share_exclusion():
    from run.train_faithscore_online import build_parser, _validate_shared_verifier_args
    required = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
    args = build_parser().parse_args(required)
    assert args.student_family == "llava15" and args.verifier_python is None
    args = build_parser().parse_args(required + ["--student-family", "qwen25_vl", "--verifier-python", "python"])
    assert args.qwen_min_pixels is args.qwen_max_pixels is None
    assert args.qwen_attention_implementation == "sdpa"
    args.share_verifier_backbone = True
    with pytest.raises(ValueError, match="LLaVA student"):
        _validate_shared_verifier_args(args)
