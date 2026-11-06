"""Answer routing, bounded retention and shared-AdamW recovery contracts."""
import json
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import torch

from mvpg_run.claim_feedback.backends import CharacterTokenizer
from mvpg_run.claim_feedback.online_training import train_online


class Backend:
    def __init__(self, *, zero=False, fail_at=None, whole_token=False):
        self.tokenizer = CharacterTokenizer()
        self.model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.model.weight.copy_(torch.tensor([[0., 0.]]) if zero else torch.tensor([[.25, -.15]]))
        self.fail_at = fail_at
        self.generations = []
        self.forwards = []
        self.whole_token = whole_token
        if whole_token:
            class WholeTokenizer:
                def decode(self, ids, **kwargs):
                    return ''.join('ab' for _ in ids)
            self.tokenizer = WholeTokenizer()

    def generate(self, record, **kwargs):
        if self.fail_at is not None and len(self.generations) == self.fail_at:
            raise RuntimeError('intentional interruption')
        self.generations.append((record['id'], random.random(), torch.rand(()).item()))
        return dict(record, response='ab', response_ids=[97] if self.whole_token else [97, 98], claims=[])

    def _losses(self):
        p = self.model.weight[0]
        logq = torch.stack((p, -p), dim=-1).log_softmax(-1)
        return -logq[:, 0], (0.5 * (-torch.log(torch.tensor(2.)) - logq)).sum(-1)

    def token_nll(self, record, ids, **kwargs):
        self.forwards.append(('nll', record['id']))
        return self._losses()[0]

    def token_nll_and_reference_kl(self, record, ids, **kwargs):
        self.forwards.append(('kl', record['id']))
        return self._losses()

    def save(self, path):
        Path(path).mkdir()
        torch.save(self.model.state_dict(), Path(path) / 'model.pt')

    def load_checkpoint(self, path):
        self.model.load_state_dict(torch.load(Path(path) / 'model.pt', weights_only=True))


class Feedback:
    protocol = {'kind': 'unit-fixture-no-visual-judgments'}

    def __init__(self, kinds):
        self.kinds = kinds

    def __call__(self, record):
        kind = self.kinds[record['id']]
        if kind == 'feedback_failed':
            raise RuntimeError('atomic decomposition failed after bounded retries')
        claims = [dict(id='a', text='a', kind='attribute', label='+', weight=1., source_spans=[[0, 1]]),
                  dict(id='b', text='b', kind='attribute', label='-' if kind in ('mixed', 'negative_unaligned') else '+',
                       weight=1., source_spans=[[1, 2]])]
        metadata = {}
        if kind == 'empty':
            claims = []
        elif kind == 'unknown':
            claims[1]['label'] = '?'
        elif kind == 'mixed_unknown':
            claims[0]['label'] = '?'
            claims[1]['label'] = '-'
        elif kind == 'zero_weight':
            claims[1]['weight'] = 0.
        elif kind == 'rejected':
            metadata = {'decomposition': {'rejected': [{'reason': 'ambiguous polarity'}]}}
        elif kind == 'negative_unaligned':
            for c in claims:
                c['source_spans'] = [[0, 2]]
        return dict(record, claims=claims, metadata=metadata)


def rows(root):
    return [json.loads(x) for x in (Path(root) / 'steps.jsonl').read_text().splitlines()]


def run(backend, kinds, root, **kwargs):
    records = [dict(id=key, image=key + '.jpg', question='Describe', response='', claims=[])
               for key in kinds]
    return train_online(backend, records, Feedback(kinds), root,
        max_attempts=kwargs.pop('max_attempts', len(records)),
        max_updates=1000, budget_unit='attempts', checkpoint_every=100,
        checkpoint_every_attempts=kwargs.pop('checkpoint_every_attempts', 2),
        lr=.002, max_update_norm=.01, optimizer_name='adamw',
        audit_loss_change=True, feedback_routing=kwargs.pop('feedback_routing', 'split_nll_kl'),
        retention_kl_coefficient=kwargs.pop('retention_kl_coefficient', .1), **kwargs)


class AnswerRoutingTrainingTests(unittest.TestCase):
    def test_new_routed_run_records_inference_windows_and_rebuilds_logs_without_duplicates(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            run(Backend(), {'mixed': 'mixed', 'clean': 'positive'}, root, routing_window_size=2)
            window = json.loads((root / 'routing_windows.json').read_text())
            self.assertEqual(window['window_definition']['excluded_through_attempt'], 0)
            self.assertEqual(window['complete_windows'][0]['counts']['attempted'], 2)
            before = (root / 'train.log').read_text()
            self.assertEqual(len(before.splitlines()), 2)
            self.assertIn('positive_nll', before)
            self.assertIn('reference_kl', before)
            run(Backend(), {'mixed': 'mixed', 'clean': 'positive'}, root,
                routing_window_size=2, resume='auto')
            self.assertEqual((root / 'train.log').read_text(), before)

    def test_correction_and_retention_use_distinct_objectives_and_delta_caps(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            backend = Backend()
            m = run(backend, {'mixed': 'mixed', 'clean': 'positive'}, root)
            by_id = {x['record_id']: x for x in rows(root)}
            mixed, clean = by_id['mixed'], by_id['clean']
            self.assertEqual({mode for mode, rid in backend.forwards if rid == 'mixed'}, {'nll'})
            self.assertEqual({mode for mode, rid in backend.forwards if rid == 'clean'}, {'kl'})
            self.assertEqual(mixed['positive_objective'], 'nll')
            self.assertEqual(clean['positive_objective'], 'reference_kl')
            self.assertEqual(mixed['effective_max_update_norm'], .01)
            self.assertAlmostEqual(clean['effective_max_update_norm'], .001)
            self.assertFalse(mixed['skipped'])
            self.assertFalse(clean['skipped'])
            self.assertLessEqual(clean['actual_update_norm'], .001)
            self.assertAlmostEqual(clean['positive_loss'], .1 * clean['positive_reference_kl'])
            self.assertAlmostEqual(clean['positive_loss_after'], .1 * clean['positive_reference_kl_after'])
            self.assertIsNone(clean['negative_loss'])
            self.assertEqual(clean['objectives']['negative_tokens'], 0)
            self.assertEqual(m['routing_counts']['correction_updates'], 1)
            self.assertEqual(m['routing_counts']['retention_updates'], 1)

    def test_ambiguous_empty_zero_weight_or_rejected_feedback_never_enters_kl(self):
        kinds = {k: k for k in ('unknown', 'empty', 'zero_weight', 'rejected', 'feedback_failed')}
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            backend = Backend()
            m = run(backend, kinds, root)
            self.assertEqual(backend.forwards, [])
            self.assertEqual(m['counts'], dict(attempted=5, updated=0, skipped=5))
            self.assertEqual(m['routing_counts']['skipped_feedback_attempts'], 5)
            self.assertTrue(all(r['update_branch'] == 'skip' for r in rows(root)))

    def test_unalignable_negative_is_not_reclassified_as_retention(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            backend = Backend()
            m = run(backend, {'x': 'negative_unaligned'}, root)
            self.assertEqual(backend.forwards, [])
            self.assertEqual(rows(root)[0]['reason'], 'no_aligned_negative_tokens')
            self.assertEqual(rows(root)[0]['update_branch'], 'correction')
            self.assertEqual(m['routing_counts']['correction_skipped'], 1)

    def test_unresolved_positive_in_mixed_answer_still_allows_valid_negative_correction(self):
        with tempfile.TemporaryDirectory() as parent:
            backend = Backend()
            m = run(backend, {'x': 'mixed_unknown'}, Path(parent) / 'run')
            self.assertEqual({mode for mode, _ in backend.forwards}, {'nll'})
            self.assertEqual(m['routing_counts']['correction_updates'], 1)

    def test_all_positive_boundary_crossing_is_not_used_for_retention(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            backend = Backend(whole_token=True)
            m = run(backend, {'x': 'positive'}, root)
            self.assertEqual(backend.forwards, [])
            self.assertEqual(rows(root)[0]['reason'], 'unresolved_retention_alignment')
            self.assertEqual(m['routing_counts']['retention_skipped'], 1)

    def test_zero_initial_kl_skips_without_advancing_shared_adamw(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            backend = Backend(zero=True)
            m = run(backend, {'x': 'positive'}, root, max_attempts=3)
            self.assertEqual(m['counts'], dict(attempted=3, updated=0, skipped=3))
            self.assertTrue(all(r['reason'] == 'zero_direction' for r in rows(root)))
            pointer = json.loads((root / 'latest_checkpoint.json').read_text())
            state = torch.load(root / pointer['path'] / 'optimizer_state.pt', weights_only=True)
            self.assertEqual(state['state'], {})

    def test_routed_resume_restores_mixed_history_rng_and_shared_adamw_exactly(self):
        kinds = {'0': 'positive', '1': 'mixed', '2': 'unknown', '3': 'mixed', '4': 'positive'}
        with tempfile.TemporaryDirectory() as parent:
            full_root, crash_root = Path(parent) / 'full', Path(parent) / 'crash'
            full = Backend()
            expected = run(full, kinds, full_root, max_attempts=9)
            crash = Backend(fail_at=3)
            with self.assertRaisesRegex(RuntimeError, 'intentional'):
                run(crash, kinds, crash_root, max_attempts=9)
            recovered = Backend()
            actual = run(recovered, kinds, crash_root, max_attempts=9, resume='auto')
            self.assertTrue(torch.equal(recovered.model.weight, full.model.weight))
            self.assertEqual(actual['counts'], expected['counts'])
            self.assertEqual(actual['routing_counts'], expected['routing_counts'])
            self.assertEqual(recovered.generations, full.generations[2:])
            def optimizer(root):
                p = json.loads((root / 'latest_checkpoint.json').read_text())
                return torch.load(root / p['path'] / 'optimizer_state.pt', weights_only=True)
            for index, state in optimizer(full_root)['state'].items():
                for key, tensor in state.items():
                    self.assertTrue(torch.equal(tensor, optimizer(crash_root)['state'][index][key]))

    def test_coefficient_or_routing_change_cannot_resume_a_sealed_run(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            run(Backend(), {'0': 'mixed'}, root, max_attempts=2)
            with self.assertRaisesRegex(ValueError, 'unchanged protocol'):
                run(Backend(), {'0': 'mixed'}, root, max_attempts=2, resume='auto', retention_kl_coefficient=.2)
            with self.assertRaisesRegex(ValueError, 'unchanged protocol'):
                run(Backend(), {'0': 'mixed'}, root, max_attempts=2, resume='auto', feedback_routing='legacy')

    def test_sealed_routing_counters_must_match_the_journal_before_recovery(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / 'run'
            run(Backend(), {'0': 'mixed'}, root, max_attempts=2)
            pointer_path = root / 'latest_checkpoint.json'
            pointer = json.loads(pointer_path.read_text())
            state_path = root / pointer['path'] / 'online_state.json'
            state = json.loads(state_path.read_text())
            state['routing_counts']['retention_updates'] = 100
            state_path.write_text(json.dumps(state))
            pointer['state_sha256'] = hashlib.sha256(state_path.read_bytes()).hexdigest()
            pointer_path.write_text(json.dumps(pointer))
            original_history = (root / 'steps.jsonl').read_bytes()
            with self.assertRaisesRegex(ValueError, 'Routed checkpoint counters'):
                run(Backend(), {'0': 'mixed'}, root, max_attempts=2, resume='auto')
            self.assertEqual((root / 'steps.jsonl').read_bytes(), original_history)
            self.assertFalse((root / 'recoveries').exists())

    def test_invalid_options_fail_before_generating(self):
        for coefficient in (0, -1, 1.1, float('nan'), True):
            with self.subTest(coefficient=coefficient), tempfile.TemporaryDirectory() as root:
                b = Backend()
                with self.assertRaises(ValueError):
                    run(b, {'x': 'positive'}, root, retention_kl_coefficient=coefficient)
                self.assertEqual(b.generations, [])
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, 'positive_objective=nll'):
            run(Backend(), {'x': 'positive'}, root, positive_objective='reference_kl')


if __name__ == '__main__':
    unittest.main()
