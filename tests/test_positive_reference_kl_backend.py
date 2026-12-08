"""Full-vocabulary KL and frozen-base adapter-state checks without LLaVA files."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
import weakref

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mvpg_run.claim_feedback.backends import LlavaBackend, full_vocab_reference_kl


class FixtureDecoder(torch.nn.Module):
    def __init__(self, owner, vocabulary=7):
        super().__init__()
        self.owner = weakref.ref(owner)
        self.embedding = torch.nn.Embedding(vocabulary, vocabulary)
        self.lora_delta = torch.nn.Parameter(torch.zeros(vocabulary))
        self.events = []
        self.checkpointed = False
        self.fail_reference = False
        self.fail_student = False

    def compute(self, embeds):
        owner = self.owner()
        enabled = owner.adapter_enabled
        self.events.append((enabled, torch.is_grad_enabled(), self.training))
        if not enabled and self.fail_reference:
            raise RuntimeError('reference forward failed')
        if enabled and self.fail_student:
            raise RuntimeError('student forward failed')
        return (embeds + self.lora_delta if enabled else embeds).sin()

    def forward(self, inputs_embeds, **kwargs):
        if self.checkpointed and self.training and torch.is_grad_enabled():
            return (checkpoint(self.compute, inputs_embeds, use_reentrant=False),)
        return (self.compute(inputs_embeds),)


class FixtureBase(torch.nn.Module):
    def __init__(self, owner):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=40)
        self.decoder = FixtureDecoder(owner)
        self.lm_head = torch.nn.Linear(7, 7, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.eye(7))
        self.truncate = False

    def get_model(self):
        return self.decoder

    def prepare_inputs_labels_for_multimodal(self, input_ids, attention_mask, labels, images):
        # Image placeholder expands from one prompt token into three positions.
        ids = torch.cat((input_ids[:, :1], torch.zeros((1, 3), dtype=torch.long), input_ids[:, 2:]), 1)
        expanded = torch.cat((labels[:, :1], torch.full((1, 3), -100), labels[:, 2:]), 1)
        if self.truncate:
            ids, expanded = ids[:, :-1], expanded[:, :-1]
        return self.decoder.embedding(ids), expanded, torch.ones_like(expanded)


class FixtureAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter_enabled = True
        self.base = FixtureBase(self)
        self.requires_grad_(False)
        self.base.decoder.lora_delta.requires_grad_(True)

    @contextmanager
    def disable_adapter(self):
        prior = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = prior
            # PEFT 0.6.2 can re-enable LoRA gradients when adapter layers are
            # enabled at context exit, even for an inference-only adapter.
            self.base.decoder.lora_delta.requires_grad_(True)


def fixture():
    torch.manual_seed(72)
    backend = LlavaBackend.__new__(LlavaBackend)
    backend.torch, backend.device = torch, 'cpu'
    backend.model = FixtureAdapter()
    backend.base = backend.model.base
    backend._inputs = lambda record, root=None: (torch.tensor([[1, 0, 3]]), torch.zeros(1))
    return backend


class FullVocabularyKLTests(unittest.TestCase):
    def test_identical_distribution_has_exactly_zero_value_and_gradient(self):
        torch.manual_seed(9)
        reference = torch.randn(11, 257, requires_grad=True)
        student = reference.detach().clone().requires_grad_(True)
        kl = full_vocab_reference_kl(student, reference)
        self.assertTrue(torch.equal(kl, torch.zeros_like(kl)))
        kl.sum().backward()
        self.assertTrue(torch.equal(student.grad, torch.zeros_like(student)))
        self.assertIsNone(reference.grad)

    def test_full_vocab_forward_direction_and_analytic_gradient(self):
        # Dimension 3 can represent EOS; it is not a sampled target token.
        reference = torch.tensor([[2., -1., .3, 4.], [-.3, .1, .2, .8]],
                                 dtype=torch.float64, requires_grad=True)
        student = torch.tensor([[1.2, -.8, -.7, 2.1], [.2, -.5, .9, -.6]],
                               dtype=torch.float64, requires_grad=True)
        expected = torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits=reference.detach()),
            torch.distributions.Categorical(logits=student.detach()))
        kl = full_vocab_reference_kl(student, reference)
        torch.testing.assert_close(kl, expected, rtol=1e-12, atol=1e-12)
        kl.sum().backward()
        torch.testing.assert_close(student.grad, student.detach().softmax(-1) - reference.detach().softmax(-1),
                                   rtol=1e-12, atol=1e-12)
        self.assertIsNone(reference.grad)
        self.assertNotEqual(student.grad[:, 3].abs().sum().item(), 0.)

    def test_malformed_logits_are_rejected(self):
        for left, right in [(torch.ones(3), torch.ones(3)),
                            (torch.ones(2, 3), torch.ones(2, 4)),
                            (torch.ones(2, 3, dtype=torch.long), torch.ones(2, 3)),
                            (torch.full((2, 3), float('nan')), torch.ones(2, 3))]:
            with self.assertRaises(ValueError):
                full_vocab_reference_kl(left, right)


class BackendReferenceTests(unittest.TestCase):
    def test_zero_lora_matches_base_and_has_exact_zero_kl_gradient(self):
        backend = fixture()
        backend.model.train()
        nll, kl = backend.token_nll_and_reference_kl({}, [2, 4, 6])
        self.assertEqual(nll.shape, (3,))
        torch.testing.assert_close(nll, backend.token_nll({}, [2, 4, 6]), rtol=0, atol=0)
        self.assertTrue(torch.equal(kl, torch.zeros_like(kl)))
        kl.sum().backward()
        self.assertTrue(torch.equal(backend.base.decoder.lora_delta.grad, torch.zeros(7)))
        self.assertEqual(backend.base.decoder.events[0], (False, False, False))
        self.assertEqual(backend.base.decoder.events[1], (True, True, True))
        self.assertTrue(backend.model.adapter_enabled)

    def test_reference_stays_original_after_lora_changes_and_uses_shifted_positions(self):
        backend = fixture()
        backend.model.train()
        with torch.no_grad():
            backend.base.decoder.lora_delta.copy_(torch.tensor([.2, -.8, .3, .9, -.1, -.2, 1.]))
        nll, kl = backend.token_nll_and_reference_kl({}, [2, 4, 6])
        # Expanded tail starts after [1, 0, 0, 0, 3]. The previous tokens are
        # therefore 3, 2, 4, not the response tokens 2, 4, 6 themselves.
        previous = backend.base.decoder.embedding(torch.tensor([3, 2, 4])).detach()
        delta = backend.base.decoder.lora_delta.detach()
        reference = previous.sin()
        student = (previous + delta).sin()
        expected = torch.distributions.kl_divergence(
            torch.distributions.Categorical(logits=reference),
            torch.distributions.Categorical(logits=student))
        torch.testing.assert_close(kl, expected, rtol=1e-5, atol=2e-7)
        torch.testing.assert_close(nll, F.cross_entropy(student, torch.tensor([2, 4, 6]), reduction='none'))
        kl.sum().backward()
        expected_grad = ((student.softmax(-1) - reference.softmax(-1)) * (previous + delta).cos()).sum(0)
        torch.testing.assert_close(backend.base.decoder.lora_delta.grad, expected_grad, rtol=1e-5, atol=2e-7)
        for name, parameter in backend.model.named_parameters():
            if 'lora_' not in name:
                self.assertIsNone(parameter.grad, name)

    def test_checkpoint_recomputation_keeps_student_adapters_enabled(self):
        backend = fixture()
        backend.model.train()
        backend.base.decoder.checkpointed = True
        with torch.no_grad():
            backend.base.decoder.lora_delta.fill_(.4)
        nll, kl = backend.token_nll_and_reference_kl({}, [2, 4, 6])
        events_before = len(backend.base.decoder.events)
        (nll.sum() + kl.sum()).backward()
        self.assertGreater(len(backend.base.decoder.events), events_before)
        self.assertTrue(all(enabled and grad for enabled, grad, _ in backend.base.decoder.events[1:]))
        self.assertTrue(backend.model.adapter_enabled)
        self.assertTrue(torch.isfinite(backend.base.decoder.lora_delta.grad).all())

    def test_reference_and_student_errors_restore_mixed_module_modes(self):
        for where in ('reference', 'student'):
            with self.subTest(where=where):
                backend = fixture()
                backend.model.train()
                backend.base.decoder.embedding.eval()
                backend.model.requires_grad_(False)
                modes = [(module, module.training) for module in backend.model.modules()]
                flags = [(parameter, parameter.requires_grad) for parameter in backend.model.parameters()]
                setattr(backend.base.decoder, 'fail_' + where, True)
                with self.assertRaisesRegex(RuntimeError, where + ' forward failed'):
                    backend.token_nll_and_reference_kl({}, [2, 4, 6])
                self.assertTrue(backend.model.adapter_enabled)
                self.assertTrue(torch.is_grad_enabled())
                self.assertTrue(all(module.training == training for module, training in modes))
                self.assertTrue(all(parameter.requires_grad == required for parameter, required in flags))

    def test_inference_only_adapter_stays_frozen_after_old_peft_context_exit(self):
        backend = fixture()
        backend.model.eval()
        backend.model.requires_grad_(False)
        nll, kl = backend.token_nll_and_reference_kl({}, [2, 4, 6])
        self.assertFalse(nll.requires_grad)
        self.assertFalse(kl.requires_grad)
        self.assertTrue(all(not parameter.requires_grad for parameter in backend.model.parameters()))
        self.assertTrue(backend.model.adapter_enabled)

    def test_reference_requires_frozen_non_lora_weights_and_adapter_context(self):
        backend = fixture()
        backend.base.lm_head.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, 'non-LoRA'):
            backend.token_nll_and_reference_kl({}, [2, 4, 6])
        backend = fixture()
        backend.model.disable_adapter = None
        with self.assertRaisesRegex(ValueError, 'disable_adapter'):
            backend.token_nll_and_reference_kl({}, [2, 4, 6])

    def test_truncated_multimodal_tail_is_rejected_and_state_restored(self):
        backend = fixture()
        backend.model.train()
        backend.base.truncate = True
        with self.assertRaisesRegex(ValueError, 'truncated'):
            backend.token_nll_and_reference_kl({}, [2, 4, 6])
        self.assertTrue(backend.model.training)
        self.assertTrue(backend.model.adapter_enabled)


if __name__ == '__main__':
    unittest.main()
