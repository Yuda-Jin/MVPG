"""Continuation extends a sealed experiment without restarting its trajectory."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from mvpg_run.claim_feedback.backends import CharacterTokenizer
from mvpg_run.claim_feedback.online_training import train_online
from run.train_faithscore_online import build_parser


class Actor:
    def __init__(self, fail_at=None):
        self.tokenizer = CharacterTokenizer()
        self.model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.model.weight.copy_(torch.tensor([[.25, -.15]]))
        self.generations = []
        self.fail_at = fail_at

    def generate(self, record, **kwargs):
        if self.fail_at is not None and len(self.generations) == self.fail_at:
            raise RuntimeError("intentional interruption")
        self.generations.append((record["id"], random.random(), torch.rand(()).item()))
        return dict(record, response="ab", response_ids=[97, 98], claims=[])

    def _loss(self):
        p = self.model.weight[0]
        logq = torch.stack((p, -p), dim=-1).log_softmax(-1)
        return -logq[:, 0], (.5 * (-torch.log(torch.tensor(2.)) - logq)).sum(-1)

    def token_nll(self, *args, **kwargs):
        return self._loss()[0]

    def token_nll_and_reference_kl(self, *args, **kwargs):
        return self._loss()

    def save(self, path):
        Path(path).mkdir()
        torch.save(self.model.state_dict(), Path(path) / "model.pt")

    def load_checkpoint(self, path):
        self.model.load_state_dict(torch.load(Path(path) / "model.pt", weights_only=True))


class Feedback:
    protocol = {"kind": "continuation-test"}

    def __call__(self, record):
        label = {"0": "+", "1": "-", "2": "?", "3": "-", "4": "+"}[record["id"]]
        return dict(record, claims=[
            dict(id="a", text="a", kind="attribute", label="+", weight=1., source_spans=[[0, 1]]),
            dict(id="b", text="b", kind="attribute", label=label, weight=1., source_spans=[[1, 2]])])


RECORDS = [dict(id=str(index), image=f"{index}.jpg", question="Describe", response="", claims=[]) for index in range(5)]


def train(actor, root, budget, **kwargs):
    options = dict(max_updates=1000, max_attempts=budget, budget_unit="attempts", seed=42,
        checkpoint_every=100, checkpoint_every_attempts=2, lr=.002,
        max_update_norm=.01, optimizer_name="adamw", feedback_routing="split_nll_kl",
        retention_kl_coefficient=.1, audit_loss_change=True, routing_window_size=2,
        config={"model_name": "fixture-7b", "source_sha256": {"trainer.py": "new-source"}}, log_every=100)
    options.update(kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        return train_online(actor, RECORDS, Feedback(), root, **options)


def checkpoint(root):
    pointer = json.loads((root / "latest_checkpoint.json").read_text())
    return root / pointer["path"]


def history(root):
    return [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]


def hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


class OnlineContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def parent(self):
        actor = Actor()
        path = self.root / "parent"
        train(actor, path, 4, config={"model_name": "fixture-7b", "source_sha256": {"trainer.py": "old-source"}})
        return actor, path, checkpoint(path)

    def assert_optimizer_equal(self, left, right):
        left = torch.load(checkpoint(left) / "optimizer_state.pt", weights_only=True)
        right = torch.load(checkpoint(right) / "optimizer_state.pt", weights_only=True)
        self.assertEqual(left["param_groups"], right["param_groups"])
        for key, values in left["state"].items():
            for name, value in values.items():
                self.assertTrue(torch.equal(value, right["state"][key][name]), name)

    def test_extended_trajectory_preserves_rng_adamw_counters_and_parent(self):
        expected_actor, full = Actor(), self.root / "full"
        expected = train(expected_actor, full, 9)
        parent_actor, parent, old = self.parent()
        before = hashes(parent)
        actor, output = Actor(), self.root / "extended"
        actual = train(actor, output, 9, continue_from=old, resume="auto")
        self.assertTrue(torch.equal(actor.model.weight, expected_actor.model.weight))
        self.assertEqual(parent_actor.generations + actor.generations, expected_actor.generations)
        self.assertEqual(actual["counts"], expected["counts"])
        self.assertEqual(actual["routing_counts"], expected["routing_counts"])
        self.assert_optimizer_equal(full, output)
        self.assertEqual(hashes(parent), before)
        self.assertEqual(len(history(output)), 9)
        self.assertEqual(history(output)[:4], history(parent))
        self.assertEqual(history(output)[4]["attempt"], 5)
        self.assertEqual(history(output)[4]["response_words"], 1)
        self.assertEqual(history(output)[4]["response_characters"], 2)
        self.assertEqual(history(output)[4]["rejected_candidate_count"], 0)
        info = actual["continuation"]
        self.assertEqual(info["start_counts"]["attempted"], 4)
        self.assertEqual(info["source_changes"], {"trainer.py": {"parent": "old-source", "current": "new-source"}})
        state = json.loads((checkpoint(output) / "online_state.json").read_text())
        self.assertEqual(state["continuation"], info)
        windows = json.loads((output / "routing_windows.json").read_text())
        self.assertEqual(windows["recorded_attempts"], 5)
        self.assertEqual(windows["complete_window_count"], 2)
        self.assertEqual(windows["complete_windows"][0]["first_attempt"], 5)
        self.assertEqual(windows["partial_window"]["last_attempt"], 9)

    def test_supervisor_recovers_local_state_without_replaying_parent_or_windows(self):
        expected_actor, full = Actor(), self.root / "full"
        train(expected_actor, full, 9)
        _, parent, old = self.parent()
        output = self.root / "extended"
        with self.assertRaisesRegex(RuntimeError, "intentional interruption"):
            train(Actor(fail_at=3), output, 9, continue_from=old, resume="auto")
        local_state = json.loads((checkpoint(output) / "online_state.json").read_text())
        self.assertEqual(local_state["counts"]["attempted"], 6)
        parent.rename(self.root / "parent-unavailable")
        actor = Actor()
        train(actor, output, 9, continue_from=old, resume="auto")
        self.assertEqual(actor.generations, expected_actor.generations[6:])
        self.assertTrue(torch.equal(actor.model.weight, expected_actor.model.weight))
        self.assert_optimizer_equal(full, output)
        windows = json.loads((output / "routing_windows.json").read_text())
        self.assertEqual(windows["recorded_attempts"], 5)
        self.assertEqual(len(history(output)), 9)

    def test_crash_before_local_inherited_snapshot_cannot_reset_to_zero(self):
        expected_actor, full = Actor(), self.root / "full"
        train(expected_actor, full, 7)
        _, _, old = self.parent()
        output = self.root / "extended"
        with patch("mvpg_run.claim_feedback.online_training._save_checkpoint", side_effect=RuntimeError("bootstrap crash")):
            with self.assertRaisesRegex(RuntimeError, "bootstrap crash"):
                train(Actor(), output, 7, continue_from=old, resume="auto")
        self.assertFalse((output / "latest_checkpoint.json").exists())
        actor = Actor()
        train(actor, output, 7, resume="auto")
        self.assertEqual(actor.generations, expected_actor.generations[4:])
        self.assertTrue(torch.equal(actor.model.weight, expected_actor.model.weight))
        self.assert_optimizer_equal(full, output)

    def test_only_budget_and_recorded_code_revisions_can_change(self):
        _, parent, old = self.parent()
        before = hashes(parent)
        changes = [dict(lr=.003), dict(retention_kl_coefficient=.2), dict(seed=43),
            dict(checkpoint_every=99), dict(optimizer_betas=(.8, .999)),
            dict(max_new_tokens=255), dict(positive_objective="reference_kl"),
            dict(config={"model_name": "different-model"}),
            dict(config={"model_name": "fixture-7b", "input_sha256": "different-pool"}),
            dict(routing_window_start=0)]
        for index, change in enumerate(changes):
            actor, output = Actor(), self.root / f"bad-{index}"
            with self.subTest(change=change), self.assertRaises(ValueError):
                train(actor, output, 9, continue_from=old, **change)
            self.assertEqual(actor.generations, [])
            self.assertEqual(hashes(parent), before)
        with self.assertRaisesRegex(ValueError, "extend a completed"):
            train(Actor(), self.root / "no-extension", 4, continue_from=old)
        with self.assertRaisesRegex(ValueError, "new output"):
            train(Actor(), parent, 9, continue_from=old)
        with self.assertRaisesRegex(ValueError, "resume=auto"):
            train(Actor(), self.root / "conflicting-resume", 9, continue_from=old, resume=str(old))

    def test_parent_seal_and_plan_hash_checked_before_new_plan_is_written(self):
        _, parent, old = self.parent()
        plan = json.loads((parent / "plan.json").read_text())
        plan["config"]["source_sha256"]["trainer.py"] = "unsealed-edit"
        (parent / "plan.json").write_text(json.dumps(plan))
        output = self.root / "bad"
        with self.assertRaisesRegex(ValueError, "parent manifest"):
            train(Actor(), output, 9, continue_from=old)
        self.assertFalse((output / "plan.json").exists())

    def test_initial_adapter_lineage_is_inherited_without_resetting_student(self):
        zero_root = self.root / "zero"
        train(Actor(), zero_root, 1)
        zero = zero_root / "checkpoint-000000"
        parent = self.root / "parent"
        train(Actor(), parent, 4, init_checkpoint=zero)
        actor, output = Actor(), self.root / "extended"
        actual = train(actor, output, 7, continue_from=checkpoint(parent), resume="auto")
        expected_actor = Actor()
        train(expected_actor, self.root / "full", 7, init_checkpoint=zero)
        self.assertTrue(torch.equal(actor.model.weight, expected_actor.model.weight))
        parent_plan = json.loads((parent / "plan.json").read_text())
        self.assertEqual(actual["settings"]["initial_checkpoint"], parent_plan["settings"]["initial_checkpoint"])
        with self.assertRaisesRegex(ValueError, "checkpoint interval"):
            train(Actor(), output, 7, resume="auto", checkpoint_every=99)

    def test_cli_accepts_persistent_continuation_and_cumulative_target(self):
        args = build_parser().parse_args(["--input", "images.jsonl", "--output-dir", "new",
            "--model-name", "7b", "--verifier-model", "13b", "--max-attempts", "5000",
            "--budget-unit", "attempts", "--continue-from", "checkpoint943", "--resume", "auto",
            "--routing-window-start", "1000", "--routing-window-size", "100"])
        self.assertEqual(args.max_attempts, 5000)
        self.assertEqual(args.continue_from, "checkpoint943")
        self.assertEqual(args.routing_window_start, 1000)
        self.assertEqual(args.resume, "auto")


if __name__ == "__main__":
    unittest.main()
