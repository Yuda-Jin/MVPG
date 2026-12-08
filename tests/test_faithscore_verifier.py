"""FaithScore baseline invalid output handling and original image processing."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mvpg_run.claim_feedback.faithscore_verifier import FaithScoreVerifier, STATEMENT_TEMPLATE, parse_answer


@pytest.mark.parametrize("raw,label", [("Yes", "supported"), (" yes. ", "supported"),
    ("No, the object is absent.", "unsupported"), ("NO", "unsupported")])
def test_explicit_first_yes_no_answer(raw, label):
    assert parse_answer(raw)["label"] == label


@pytest.mark.parametrize("raw", ["", "maybe", "I cannot determine.", "The answer is yes.",
    "Yes and no", "No or yes", "Yes/no", "not yes"])
def test_invalid_or_ambiguous_output_is_not_a_strict_negative(raw):
    result = parse_answer(raw)
    assert result["label"] is None and result["error"]
    assert result["paper_legacy_label"] in ("supported", "unsupported")


def test_truncated_yes_and_legacy_substring_disagreement_are_explicit():
    result = parse_answer("Yes", truncated=True)
    assert result["label"] is None and result["paper_legacy_label"] == "supported"
    result = parse_answer("No, yesterday is not a visible object.")
    assert result["label"] == "unsupported" and result["paper_legacy_label"] == "supported"


def fake_verifier(*, bad_prefix=False, eos=True):
    verifier = object.__new__(FaithScoreVerifier)
    verifier.torch, verifier.device, verifier.dtype = torch, "cpu", torch.float32
    verifier.max_new_tokens, verifier.model_name = 32, "frozen-base"
    seen = []
    def preprocess(image, **kw):
        seen.append(image.size)
        return {"pixel_values": torch.zeros(1, 3, 4, 4)}
    def generate(**kw):
        ids = kw["input_ids"].clone()
        if bad_prefix:
            ids[0, 0] = 999
        suffix = torch.tensor([[89, 101, 115] + ([2] if eos else [])])
        return torch.cat([ids, suffix], 1)
    def decode(ids, **kw):
        assert kw == {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        return "".join(chr(i) for i in ids if i != 2)
    verifier.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0, decode=decode)
    verifier.query_ids = lambda statement: torch.tensor([1, 3, 9])
    verifier.image_processor = SimpleNamespace(preprocess=preprocess)
    verifier.model = SimpleNamespace(config=SimpleNamespace(), generate=generate)
    return verifier, seen


def test_original_non_square_image_is_not_padded_and_source_prefix_checked(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (20, 10)).save(path)
    verifier, seen = fake_verifier()
    result = verifier(path, "Describe.", "A blue car.")
    assert seen == [(20, 10)]
    assert result["label"] == "supported" and result["raw_answer"] == "Yes"
    assert result["response_ids"] == [89, 101, 115, 2]
    assert STATEMENT_TEMPLATE.format(claim="A blue car.").startswith("Statement: A blue car.")
    verifier, _ = fake_verifier(bad_prefix=True)
    with pytest.raises(ValueError, match="prefix"):
        verifier(path, "Describe.", "A blue car.")


def test_no_eos_is_an_abstention_instead_of_using_partial_answer(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (20, 10)).save(path)
    verifier, _ = fake_verifier(eos=False)
    result = verifier(path, "Describe.", "A blue car.")
    assert result["label"] is None and result["error"] == "truncated"


class SharedModel(torch.nn.Module):
    """Tiny adapter-aware stand-in, including old PEFT's trainability side effect."""
    def __init__(self, *, standalone=False, fail=False):
        super().__init__()
        self.base_weight = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.lora_A = torch.nn.Parameter(torch.tensor(0.5))
        self.lora_B = torch.nn.Parameter(torch.tensor(0.2), requires_grad=False)
        self.child = torch.nn.Dropout(0.5)
        self.child.eval()
        self.config = SimpleNamespace(use_cache=False)
        self.generation_config = SimpleNamespace(use_cache=False, seen=[])
        self.disable_adapters = False
        self.standalone, self.fail, self.seen = standalone, fail, []

    @contextmanager
    def disable_adapter(self):
        self.disable_adapters = True
        try:
            yield
        finally:
            self.disable_adapters = False
            self.lora_B.requires_grad_(True)

    def forward(self, value):
        return value * (self.base_weight + (0 if self.disable_adapters else self.lora_A))

    def generate(self, **kwargs):
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        assert all(not module.training for module in self.modules())
        assert self.config.use_cache is True and self.config.cache_shape == (2048,)
        assert kwargs["do_sample"] is False and kwargs["num_beams"] == 1
        assert kwargs["use_cache"] is True
        self.generation_config.seen.append("temporary generation")
        self.seen.append(kwargs)
        if self.fail:
            raise RuntimeError("simulated generation error")
        suffix = [89, 101, 115, 2] if self.standalone or self.disable_adapters else [78, 111, 2]
        ids = kwargs["input_ids"]
        return torch.cat([ids, torch.tensor([suffix] * ids.shape[0])], dim=1)


def shared_backend(*, standalone=False, fail=False):
    model = SharedModel(standalone=standalone, fail=fail)
    tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0,
        decode=lambda ids, **kwargs: "".join(chr(i) for i in ids if i != 2))
    return SimpleNamespace(torch=torch, device="cpu", dtype=torch.float32, model=model,
                           tokenizer=tokenizer, image_processor=object(), model_name="frozen-base")


def model_state(model):
    return dict(modes=[module.training for module in model.modules()],
                trainable=[p.requires_grad for p in model.parameters()],
                weights=[p.detach().clone() for p in model.parameters()],
                config=dict(vars(model.config)), generation=model.generation_config)


def assert_model_restored(model, before):
    assert [module.training for module in model.modules()] == before["modes"]
    assert [p.requires_grad for p in model.parameters()] == before["trainable"]
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), before["weights"]))
    assert vars(model.config) == before["config"]
    assert model.generation_config is before["generation"]
    assert model.generation_config.seen == []
    assert model.disable_adapters is False


def test_shared_verifier_reuses_weights_and_restores_student_gradients_and_state():
    backend = shared_backend()
    before = model_state(backend.model)
    verifier = FaithScoreVerifier.from_backend(backend, max_new_tokens=64)
    assert verifier.model is backend.model and verifier.tokenizer is backend.tokenizer
    assert verifier.image_processor is backend.image_processor
    assert_model_restored(backend.model, before)
    result = verifier._predict_batch(torch.tensor([[1, 3, 9], [1, 3, 9]]), torch.zeros(2, 3, 4, 4))
    assert [row["label"] for row in result] == ["supported", "supported"]
    assert backend.model.seen[0]["max_new_tokens"] == 64
    assert_model_restored(backend.model, before)
    backend.model(torch.tensor(3.0)).backward()
    assert backend.model.lora_A.grad.item() == 3.0
    assert backend.model.base_weight.grad is None and backend.model.lora_B.grad is None


def test_shared_predictions_match_separately_loaded_frozen_base(monkeypatch):
    from mvpg_run import llava_inference
    backend, frozen = shared_backend(), shared_backend(standalone=True)
    monkeypatch.setattr(llava_inference, "load_model_and_tokenizer",
                        lambda *a, **kw: (frozen.model, frozen.tokenizer, frozen.image_processor, frozen.dtype))
    shared = FaithScoreVerifier.from_backend(backend, max_new_tokens=64)
    separate = FaithScoreVerifier("frozen-base", device="cpu", precision="fp32", max_new_tokens=64)
    ids, pixels = torch.tensor([[1, 3, 9]]), torch.zeros(1, 3, 4, 4)
    assert shared._predict_batch(ids, pixels) == separate._predict_batch(ids, pixels)
    assert not hasattr(frozen.model.config, "cache_shape")
    assert frozen.model.config.use_cache is False


@pytest.mark.parametrize("cache_shape", [None, (128,)])
def test_shared_failure_restores_existing_config_and_releases_guard(cache_shape):
    backend = shared_backend(fail=True)
    backend.model.config.cache_shape = cache_shape
    before = model_state(backend.model)
    verifier = FaithScoreVerifier.from_backend(backend)
    with pytest.raises(RuntimeError, match="simulated"):
        verifier._predict_batch(torch.tensor([[1, 3, 9]]), torch.zeros(1, 3, 4, 4))
    assert_model_restored(backend.model, before)
    backend.model.fail = False
    assert verifier._predict_batch(torch.tensor([[1, 3, 9]]), torch.zeros(1, 3, 4, 4))[0]["label"] == "supported"


def test_shared_verification_rejects_overlap_and_preserves_outer_context():
    backend = shared_backend()
    first = FaithScoreVerifier.from_backend(backend)
    second = FaithScoreVerifier.from_backend(backend)
    assert first._inference_lock is second._inference_lock
    with first._frozen_inference():
        with pytest.raises(RuntimeError, match="overlap"):
            second._predict_batch(torch.tensor([[1, 3, 9]]), torch.zeros(1, 3, 4, 4))
        assert backend.model.disable_adapters and backend.model.config.use_cache
    assert backend.model.disable_adapters is False and backend.model.config.use_cache is False


def test_shared_verifier_rejects_mutable_base_and_already_disabled_adapters():
    backend = shared_backend()
    backend.model.base_weight.requires_grad_(True)
    with pytest.raises(ValueError, match="non-LoRA"):
        FaithScoreVerifier.from_backend(backend)
    backend.model.base_weight.requires_grad_(False)
    backend.model.disable_adapters = True
    with pytest.raises(ValueError, match="enabled"):
        FaithScoreVerifier.from_backend(backend)


def test_shared_verifier_requires_original_base_identity_and_adapter_context():
    backend = shared_backend()
    del backend.model_name
    with pytest.raises(ValueError, match="model name"):
        FaithScoreVerifier.from_backend(backend)
    assert FaithScoreVerifier.from_backend(backend, model_name="explicit-base").model_name == "explicit-base"
    backend.model.disable_adapter = None
    with pytest.raises(ValueError, match="disable_adapter"):
        FaithScoreVerifier.from_backend(backend, model_name="explicit-base")


def test_standalone_generation_failure_restores_config_even_with_simple_model():
    verifier, _ = fake_verifier()
    def fail(**kwargs):
        raise RuntimeError("standalone failure")
    verifier.model.generate = fail
    with pytest.raises(RuntimeError, match="standalone failure"):
        verifier._predict_batch(torch.tensor([[1, 3, 9]]), torch.zeros(1, 3, 4, 4))
    assert vars(verifier.model.config) == {}
