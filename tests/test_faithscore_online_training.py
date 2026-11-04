import json
from pathlib import Path
import random
import tempfile
import unittest

import torch

from mvpg_run.claim_feedback.backends import CharacterTokenizer
from mvpg_run.claim_feedback.online_training import image_order, train_online
from mvpg_run.claim_feedback.training import TrainingTargetNotReached


class Backend:
    def __init__(self, fail_at=None):
        self.tokenizer = CharacterTokenizer()
        self.model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(1.)
        self.generated_weights = []
        self.generations = []
        self.forward_calls = 0
        self.fail_at = fail_at

    def generate(self, record, **kwargs):
        if self.fail_at is not None and len(self.generations) == self.fail_at:
            raise RuntimeError("intentional generation interruption")
        self.generated_weights.append(self.model.weight.detach().clone())
        self.generations.append((record["id"], random.random()))
        return dict(record, response="ab", response_ids=[97, 98], claims=[])

    def token_nll(self, record, ids, **kwargs):
        self.forward_calls += 1
        return self.model.weight[0].square() + 1

    def save(self, path):
        Path(path).mkdir()
        torch.save(self.model.state_dict(), Path(path) / "model.pt")

    def load_checkpoint(self, path):
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", weights_only=True))


class Feedback:
    protocol = {"kind": "fixture-not-a-visual-verifier"}

    def __init__(self, positive_only_ids=()):
        self.positive_only_ids = positive_only_ids

    def __call__(self, record):
        return dict(record, claims=[
            {"id": "a", "text": "a", "kind": "attribute", "label": "+", "weight": 1.,
             "source_spans": [[0, 1]]},
            {"id": "b", "text": "b", "kind": "attribute",
             "label": "+" if record["id"] in self.positive_only_ids else "-", "weight": 1.,
             "source_spans": [[1, 2]]}])


def records(n=3):
    return [{"id": str(i), "image": f"{i}.jpg", "question": "Describe", "response": "", "claims": []}
            for i in range(n)]


def read_rows(root):
    return [json.loads(line) for line in (Path(root) / "steps.jsonl").read_text().splitlines()]


class OnlineTrainingTest(unittest.TestCase):
    def run_training(self, backend, feedback, root, **kwargs):
        return train_online(backend, records(), feedback, root, max_updates=kwargs.pop("max_updates", 3),
            max_attempts=kwargs.pop("max_attempts", 30), checkpoint_every=kwargs.pop("checkpoint_every", 2),
            lr=.01, max_update_norm=.01, **kwargs)

    def test_positive_only_never_runs_training_forward_or_consumes_updates(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "run"
            backend = Backend()
            with self.assertRaises(TrainingTargetNotReached):
                self.run_training(backend, Feedback({"0", "1", "2"}), root, max_attempts=4)
            self.assertEqual(backend.forward_calls, 0)
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["counts"], {"attempted": 4, "updated": 0, "skipped": 4})
            self.assertEqual(manifest["status"], "target_not_reached")
            self.assertTrue(all(row["reason"] == "no_negative_claims" for row in read_rows(root)))
            self.assertTrue((root / "latest_checkpoint.json").is_file())

    def test_current_actor_used_and_checkpoints_count_updates_not_attempts(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "run"
            backend = Backend()
            result = self.run_training(backend, Feedback({"0"}), root)
            self.assertEqual(result["counts"]["updated"], 3)
            self.assertGreater(result["counts"]["attempted"], 3)
            rows = read_rows(root)
            second_state = json.loads((root / "checkpoint-000002" / "online_state.json").read_text())
            self.assertEqual(second_state["counts"]["updated"], 2)
            self.assertEqual(second_state["counts"]["attempted"], next(r["attempt"] for r in rows if r["global_step"] == 2))
            self.assertFalse(torch.equal(backend.generated_weights[0], backend.generated_weights[-1]))
            self.assertEqual({r["record_id"] for r in rows[:3]}, {"0", "1", "2"})

    def test_recovery_rolls_back_unsealed_updates_and_replays_rng(self):
        with tempfile.TemporaryDirectory() as parent:
            full_root, crash_root = Path(parent) / "full", Path(parent) / "crash"
            full = Backend()
            self.run_training(full, Feedback(), full_root, max_updates=5)
            crash = Backend(fail_at=3)
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                self.run_training(crash, Feedback(), crash_root, max_updates=5)
            self.assertEqual(len(read_rows(crash_root)), 3)
            recovered = Backend()
            self.run_training(recovered, Feedback(), crash_root, max_updates=5, resume="auto")
            self.assertTrue(torch.equal(recovered.model.weight, full.model.weight))
            self.assertEqual(recovered.generations, full.generations[2:])
            self.assertEqual(len(read_rows(crash_root)), 5)
            archives = list((crash_root / "recoveries").glob("*/steps.jsonl"))
            self.assertEqual(len(archives), 1)
            self.assertEqual(len(archives[0].read_text().splitlines()), 3)

    def test_completed_checkpoint_can_continue_with_larger_cumulative_budget(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "run"
            self.run_training(Backend(), Feedback(), root, max_updates=2)
            result = self.run_training(Backend(), Feedback(), root, max_updates=5, resume="auto")
            self.assertEqual(result["counts"]["updated"], 5)
            self.assertEqual(len(read_rows(root)), 5)

    def test_changed_feedback_protocol_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "run"
            self.run_training(Backend(), Feedback(), root, max_updates=2)
            changed = Feedback()
            changed.protocol = {"kind": "different-judge"}
            with self.assertRaisesRegex(ValueError, "unchanged protocol"):
                self.run_training(Backend(), changed, root, resume="auto")

    def test_corrupted_adapter_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "run"
            self.run_training(Backend(), Feedback(), root, max_updates=2)
            with (root / "checkpoint-000002" / "model.pt").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "Checkpoint file changed"):
                self.run_training(Backend(), Feedback(), root, resume="auto")

    def test_each_epoch_visits_all_images_once(self):
        first = image_order(5000, 42, 0)
        self.assertEqual(len(first), len(set(first)))
        self.assertEqual(set(first), set(range(5000)))
        self.assertEqual(first, image_order(5000, 42, 0))
        self.assertNotEqual(first, image_order(5000, 42, 1))


if __name__ == "__main__":
    unittest.main()
