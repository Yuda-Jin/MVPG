import json
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import torch

from mvpg_run.claim_feedback.backends import CharacterTokenizer
from mvpg_run.claim_feedback.online_training import OPTIMIZER_PROTOCOL, image_order, train_online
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


class ReferenceKLBackend(Backend):
    """Two shared student logits against a stationary uniform reference."""
    def __init__(self, fail_at=None):
        super().__init__(fail_at)
        with torch.no_grad():
            self.model.weight.zero_()
        self.kl_grad_modes = []

    def token_nll(self, *args, **kwargs):
        raise AssertionError("Reference-KL training must not fall back to positive NLL")

    def token_nll_and_reference_kl(self, record, ids, **kwargs):
        self.forward_calls += 1
        self.kl_grad_modes.append(torch.is_grad_enabled())
        p = self.model.weight[0]
        zero = p[0] * 0
        logits = torch.stack((torch.stack((p.sum(), zero)),
                              torch.stack((p[0] + 2*p[1], zero))))
        logq = logits.log_softmax(-1)
        reference = torch.full_like(logq, .5)
        return -logq[:, 0], (reference * (reference.log() - logq)).sum(-1)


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
            lr=kwargs.pop("lr", .01), max_update_norm=kwargs.pop("max_update_norm", .01), **kwargs)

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

    def test_adamw_seals_moments_and_audits_with_same_grad_mode(self):
        class AuditBackend(Backend):
            def __init__(self):
                super().__init__()
                self.grad_modes = []

            def token_nll(self, *args, **kwargs):
                self.grad_modes.append(torch.is_grad_enabled())
                return super().token_nll(*args, **kwargs)

        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "adamw"
            backend = AuditBackend()
            self.run_training(backend, Feedback({"0"}), root, optimizer_name="adamw", audit_loss_change=True)
            pointer = json.loads((root / "latest_checkpoint.json").read_text())
            checkpoint = root / pointer["path"]
            sealed = json.loads((checkpoint / "online_state.json").read_text())
            self.assertEqual(sealed["schema"], OPTIMIZER_PROTOCOL)
            self.assertEqual(sealed["optimizer"]["name"], "adamw")
            self.assertIn("optimizer_state.pt", sealed["files"])
            payload = torch.load(checkpoint / "optimizer_state.pt", weights_only=True)
            self.assertEqual(len(payload["state"]), 1)
            self.assertTrue(all(float(state["step"]) == 3 for state in payload["state"].values()))
            self.assertTrue(all(backend.grad_modes))
            rows = [row for row in read_rows(root) if not row["skipped"]]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(row["audit_forward_mode"] == "grad_enabled_before_and_after" for row in rows))
            self.assertTrue(all("negative_loss_after" in row for row in rows))
            self.assertGreater(pointer["attempted"], pointer["updated"])

    def test_adamw_exact_resume_restores_moments_weights_and_rng(self):
        with tempfile.TemporaryDirectory() as parent:
            full_root, crash_root = Path(parent) / "full", Path(parent) / "crash"
            feedback = Feedback({"0"})
            full = Backend()
            self.run_training(full, feedback, full_root, max_updates=6, optimizer_name="adamw")
            crash = Backend(fail_at=5)
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                self.run_training(crash, feedback, crash_root, max_updates=6, optimizer_name="adamw")
            old_pointer = json.loads((crash_root / "latest_checkpoint.json").read_text())
            resumed = Backend()
            self.run_training(resumed, feedback, crash_root, max_updates=6, optimizer_name="adamw", resume="auto")
            self.assertTrue(torch.equal(resumed.model.weight, full.model.weight))
            self.assertEqual(resumed.generations, full.generations[old_pointer["attempted"]:])
            def load_final(root):
                path = root / json.loads((root / "latest_checkpoint.json").read_text())["path"]
                return torch.load(path / "optimizer_state.pt", weights_only=True)
            expected, actual = load_final(full_root), load_final(crash_root)
            self.assertEqual(expected["param_groups"], actual["param_groups"])
            self.assertEqual(set(expected["state"]), set(actual["state"]))
            for index in expected["state"]:
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(expected["state"][index][key], actual["state"][index][key]))

    def test_adamw_resume_requires_optimizer_file_seal(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "adamw"
            self.run_training(Backend(), Feedback(), root, max_updates=2, optimizer_name="adamw")
            checkpoint = root / "checkpoint-000002"
            path = checkpoint / "online_state.json"
            state = json.loads(path.read_text())
            del state["files"]["optimizer_state.pt"]
            path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "sealed optimizer state"):
                self.run_training(Backend(), Feedback(), root, optimizer_name="adamw", resume=str(checkpoint))

    def test_adamw_resume_rejects_changed_file_and_resealed_wrong_moments(self):
        with tempfile.TemporaryDirectory() as parent:
            for damage in ("bytes", "lr", "step"):
                root = Path(parent) / damage
                self.run_training(Backend(), Feedback(), root, max_updates=2, optimizer_name="adamw")
                checkpoint = root / "checkpoint-000002"
                path = checkpoint / "optimizer_state.pt"
                if damage == "bytes":
                    with path.open("ab") as handle:
                        handle.write(b"changed")
                    message = "Checkpoint file changed"
                else:
                    payload = torch.load(path, weights_only=True)
                    if damage == "lr":
                        payload["param_groups"][0]["lr"] *= 2
                        message = "hyperparameters differ"
                    else:
                        next(iter(payload["state"].values()))["step"].fill_(9)
                        message = "step count differs"
                    torch.save(payload, path)
                    sealed_path = checkpoint / "online_state.json"
                    sealed = json.loads(sealed_path.read_text())
                    sealed["files"]["optimizer_state.pt"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    sealed_path.write_text(json.dumps(sealed))
                with self.assertRaisesRegex(ValueError, message):
                    self.run_training(Backend(), Feedback(), root, optimizer_name="adamw", resume=str(checkpoint))

    def test_adamw_positive_only_skips_keep_zero_optimizer_state(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "adamw"
            backend = Backend()
            with self.assertRaises(TrainingTargetNotReached):
                self.run_training(backend, Feedback({"0", "1", "2"}), root,
                                  optimizer_name="adamw", max_attempts=4)
            checkpoint = root / json.loads((root / "latest_checkpoint.json").read_text())["path"]
            payload = torch.load(checkpoint / "optimizer_state.pt", weights_only=True)
            self.assertEqual(payload["state"], {})
            self.assertEqual(backend.forward_calls, 0)
            self.assertTrue(torch.equal(backend.model.weight, torch.ones_like(backend.model.weight)))

    def test_new_adamw_run_can_start_from_exact_sgd_zero_checkpoint(self):
        with tempfile.TemporaryDirectory() as parent:
            initial_root, new_root = Path(parent) / "old", Path(parent) / "new"
            old = Backend()
            self.run_training(old, Feedback(), initial_root, max_updates=2)
            backend = Backend()
            with torch.no_grad():
                backend.model.weight.fill_(9.)
            result = self.run_training(backend, Feedback(), new_root, max_updates=2,
                optimizer_name="adamw", init_checkpoint=initial_root / "checkpoint-000000")
            self.assertTrue(torch.equal(backend.generated_weights[0], torch.ones_like(backend.model.weight)))
            self.assertEqual(result["counts"]["updated"], 2)
            plan = json.loads((new_root / "plan.json").read_text())
            self.assertEqual(plan["settings"]["initial_checkpoint"]["path"], str(initial_root / "checkpoint-000000"))
            with self.assertRaisesRegex(ValueError, "zero-update"):
                self.run_training(Backend(), Feedback(), Path(parent) / "bad", optimizer_name="adamw",
                                  init_checkpoint=initial_root / "checkpoint-000002")

    def test_online_cli_exposes_optimizer_and_initial_checkpoint(self):
        from run.train_faithscore_online import build_parser
        required = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
        self.assertEqual(build_parser().parse_args(required).optimizer, "sgd")
        args = build_parser().parse_args(required + ["--optimizer", "adamw", "--lr", "0.002",
            "--optimizer-beta1", "0.8", "--optimizer-beta2", "0.99", "--optimizer-eps", "0.000001",
            "--weight-decay", "0.01", "--init-checkpoint", "initial"])
        self.assertEqual((args.optimizer, args.lr, args.optimizer_beta1, args.optimizer_beta2), ("adamw", .002, .8, .99))
        self.assertEqual((args.optimizer_eps, args.weight_decay, args.init_checkpoint), (.000001, .01, "initial"))

    def test_attempt_budget_completes_even_when_every_generation_is_skipped(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "attempts"
            backend = Backend()
            result = self.run_training(backend, Feedback({"0", "1", "2"}), root,
                budget_unit="attempts", max_attempts=7, checkpoint_every_attempts=2,
                optimizer_name="adamw")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["budget_unit"], "attempts")
            self.assertEqual(result["target_attempts"], 7)
            self.assertIsNone(result["target_updates"])
            self.assertEqual(result["counts"], {"attempted": 7, "updated": 0, "skipped": 7})
            self.assertEqual(result["feedback_status_counts"], {"all_claims_supported": 7})
            self.assertEqual(len(backend.generations), 7)
            self.assertEqual(backend.forward_calls, 0)
            pointer = json.loads((root / "latest_checkpoint.json").read_text())
            self.assertEqual((pointer["attempted"], pointer["updated"]), (7, 0))
            checkpoint = root / pointer["path"]
            state = json.loads((checkpoint / "online_state.json").read_text())
            self.assertEqual(state["counts"], result["counts"])
            self.assertEqual(state["target_attempts"], 7)
            self.assertEqual(torch.load(checkpoint / "optimizer_state.pt", weights_only=True)["state"], {})
            self.assertTrue((root / "checkpoint-000000-attempt-00000002").is_dir())
            self.assertTrue((root / "checkpoint-000000-attempt-00000006").is_dir())

    def test_attempt_budget_does_not_stop_at_the_successful_update_limit(self):
        with tempfile.TemporaryDirectory() as parent:
            backend = Backend()
            result = self.run_training(backend, Feedback(), Path(parent) / "attempts",
                budget_unit="attempts", max_attempts=5, max_updates=1, checkpoint_every=500)
            self.assertEqual(result["counts"], {"attempted": 5, "updated": 5, "skipped": 0})
            self.assertEqual(len(backend.generations), 5)
            self.assertEqual(result["status"], "completed")

    def test_attempt_final_snapshot_includes_skips_after_the_last_update(self):
        class OneUpdateFeedback(Feedback):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def __call__(self, record):
                self.calls += 1
                return Feedback(() if self.calls == 1 else {record["id"]})(record)

        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "attempts"
            result = self.run_training(Backend(), OneUpdateFeedback(), root, budget_unit="attempts",
                max_attempts=5, checkpoint_every=1, optimizer_name="adamw")
            self.assertEqual(result["counts"], {"attempted": 5, "updated": 1, "skipped": 4})
            pointer = json.loads((root / "latest_checkpoint.json").read_text())
            self.assertEqual(pointer["path"], "checkpoint-000001-attempt-00000005")
            state = json.loads((root / pointer["path"] / "online_state.json").read_text())
            self.assertEqual(state["counts"], result["counts"])
            self.assertEqual(len((root / pointer["path"] / "history.jsonl").read_text().splitlines()), 5)
            payload = torch.load(root / pointer["path"] / "optimizer_state.pt", weights_only=True)
            self.assertTrue(all(float(item["step"]) == 1 for item in payload["state"].values()))

    def test_attempt_checkpoint_resume_keeps_generation_budget_weights_moments_and_rng(self):
        with tempfile.TemporaryDirectory() as parent:
            full_root, crash_root = Path(parent) / "full", Path(parent) / "crash"
            kwargs = dict(budget_unit="attempts", max_attempts=7, max_updates=1,
                          checkpoint_every=500, checkpoint_every_attempts=2, optimizer_name="adamw")
            full = Backend()
            self.run_training(full, Feedback({"0"}), full_root, **kwargs)
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                self.run_training(Backend(fail_at=3), Feedback({"0"}), crash_root, **kwargs)
            pointer = json.loads((crash_root / "latest_checkpoint.json").read_text())
            self.assertEqual(pointer["attempted"], 2)
            resumed = Backend()
            result = self.run_training(resumed, Feedback({"0"}), crash_root, resume="auto", **kwargs)
            self.assertEqual(result["counts"]["attempted"], 7)
            self.assertEqual(len(read_rows(crash_root)), 7)
            self.assertEqual(resumed.generations, full.generations[2:])
            self.assertTrue(torch.equal(resumed.model.weight, full.model.weight))
            def optimizer_state(path):
                checkpoint = path / json.loads((path / "latest_checkpoint.json").read_text())["path"]
                return torch.load(checkpoint / "optimizer_state.pt", weights_only=True)
            a, b = optimizer_state(full_root), optimizer_state(crash_root)
            self.assertEqual(a["param_groups"], b["param_groups"])
            for index in a["state"]:
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(a["state"][index][key], b["state"][index][key]))

    def test_attempt_budget_is_frozen_when_resuming(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "attempts"
            self.run_training(Backend(), Feedback(), root, budget_unit="attempts", max_attempts=3)
            with self.assertRaisesRegex(ValueError, "unchanged protocol"):
                self.run_training(Backend(), Feedback(), root, budget_unit="attempts", max_attempts=4, resume="auto")

    def test_exhausted_decomposition_counts_as_a_generation_without_fabricated_labels(self):
        class FailedFeedback:
            protocol = {"kind": "always-fails-decomposition"}

            def __call__(self, record):
                raise RuntimeError("atomic decomposition failed after bounded retries")

        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "attempts"
            backend = Backend()
            result = self.run_training(backend, FailedFeedback(), root, budget_unit="attempts", max_attempts=4)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["counts"], {"attempted": 4, "updated": 0, "skipped": 4})
            self.assertEqual(result["reasons"], {"feedback_failed": 4})
            self.assertEqual(result["feedback_status_counts"], {"feedback_failed": 4})
            self.assertEqual(backend.forward_calls, 0)
            for row in read_rows(root):
                self.assertEqual(row["positive_claims"], 0)
                self.assertEqual(row["negative_claims"], 0)
                artifact = json.loads((root / row["artifact"]).read_text())
                self.assertEqual(artifact["stage"], "feedback_failed")
                self.assertIn("generated", artifact)
                self.assertNotIn("feedback", artifact)

    def test_attempt_feedback_status_does_not_treat_empty_or_unknown_claims_as_supported(self):
        class MixedFeedback(Feedback):
            def __call__(self, record):
                result = super().__call__(record)
                if record["id"] == "0":
                    result["claims"] = []
                elif record["id"] == "1":
                    for claim in result["claims"]:
                        claim.update(label="?", weight=0.)
                return result

        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "attempts"
            result = self.run_training(Backend(), MixedFeedback({"2"}), root,
                budget_unit="attempts", max_attempts=3)
            self.assertEqual(result["feedback_status_counts"], {
                "no_verifiable_claims": 1, "unresolved_without_negative": 1, "all_claims_supported": 1})
            self.assertTrue(all(row["reason"] == "no_negative_claims" for row in read_rows(root)))

    def test_feedback_configuration_failure_still_aborts_attempt_budget(self):
        class FailedFeedback:
            protocol = {"kind": "bad-configuration"}

            def __call__(self, record):
                raise RuntimeError("decomposer authentication/configuration error: HTTP 401")

        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "attempts"
            with self.assertRaisesRegex(RuntimeError, "configuration"):
                self.run_training(Backend(), FailedFeedback(), root, budget_unit="attempts", max_attempts=4)
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["counts"]["attempted"], 0)

    def test_attempt_and_canonicalization_cli_are_explicit(self):
        from run.train_faithscore_online import build_parser
        required = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
        default = build_parser().parse_args(required)
        self.assertEqual(default.budget_unit, "updates")
        self.assertIsNone(default.checkpoint_every_attempts)
        self.assertFalse(default.canonicalize_uncertainty)
        args = build_parser().parse_args(required + ["--budget-unit", "attempts", "--max-attempts", "1000",
             "--checkpoint-every-attempts", "100", "--canonicalize-uncertainty"])
        self.assertEqual((args.budget_unit, args.max_attempts, args.checkpoint_every_attempts), ("attempts", 1000, 100))
        self.assertTrue(args.canonicalize_uncertainty)


    def test_reference_kl_is_explicit_in_cli_plan_signature_and_all_rows(self):
        from run.train_faithscore_online import build_parser
        required = ["--input", "images", "--output-dir", "out", "--model-name", "base", "--verifier-model", "judge"]
        self.assertEqual(build_parser().parse_args(required).positive_objective, "nll")
        self.assertEqual(build_parser().parse_args(required + ["--positive-objective", "reference_kl"]).positive_objective,
                         "reference_kl")
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "kl"
            backend = ReferenceKLBackend()
            result = self.run_training(backend, Feedback({"0"}), root, budget_unit="attempts", max_attempts=5,
                optimizer_name="adamw", positive_objective="reference_kl", audit_loss_change=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["counts"]["attempted"], 5)
            self.assertEqual(result["positive_objective"], "reference_kl")
            self.assertTrue(all(backend.kl_grad_modes))
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["settings"]["positive_objective"], "reference_kl")
            self.assertEqual(plan["signature"]["positive_reference_kl"]["reference_policy"], "original_frozen_base_without_lora")
            self.assertEqual(plan["settings"]["positive_reference_kl"]["vocabulary"], "full")
            self.assertEqual(plan["settings"]["positive_reference_kl"]["positions"], "aligned_positive_response_tokens_only")
            rows = read_rows(root)
            self.assertTrue(any(row["skipped"] for row in rows))
            self.assertTrue(all(row["positive_objective"] == "reference_kl" for row in rows))
            for row in rows:
                if row["skipped"]:
                    continue
                self.assertEqual(row["positive_loss"], row["positive_reference_kl"])
                self.assertEqual(row["positive_loss_after"], row["positive_reference_kl_after"])
                self.assertEqual(row["audit_forward_mode"], "grad_enabled_before_and_after")
            updated = [row for row in rows if not row["skipped"]]
            self.assertGreaterEqual(len(updated), 2)
            self.assertEqual(updated[0]["positive_loss"], 0.)
            self.assertEqual(updated[0]["positive_gradient_norm"], 0.)
            self.assertTrue(any(row["positive_gradient_norm"] > 0 for row in updated[1:]))
            self.assertTrue(all(torch.isfinite(p).all() for p in backend.model.parameters()))

    def test_reference_kl_capability_failure_precedes_generation_and_output_creation(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "kl"
            backend = Backend()
            with self.assertRaisesRegex(ValueError, "token_nll_and_reference_kl"):
                self.run_training(backend, Feedback(), root, positive_objective="reference_kl")
            self.assertEqual(backend.generations, [])
            self.assertFalse(root.exists())

    def test_reference_kl_rejects_resuming_under_a_different_positive_objective(self):
        with tempfile.TemporaryDirectory() as parent:
            for original, changed in (("nll", "reference_kl"), ("reference_kl", "nll")):
                root = Path(parent) / original
                backend = ReferenceKLBackend() if original == "reference_kl" else Backend()
                self.run_training(backend, Feedback(), root, budget_unit="attempts", max_attempts=3,
                    positive_objective=original)
                next_backend = ReferenceKLBackend() if changed == "reference_kl" else Backend()
                with self.assertRaisesRegex(ValueError, "unchanged protocol"):
                    self.run_training(next_backend, Feedback(), root, budget_unit="attempts", max_attempts=3,
                        positive_objective=changed, resume="auto")
                self.assertEqual(next_backend.generations, [])

    def test_reference_kl_attempt_resume_restores_weights_optimizer_and_skip_budget(self):
        with tempfile.TemporaryDirectory() as parent:
            full_root, crash_root = Path(parent) / "full", Path(parent) / "crash"
            kwargs = dict(budget_unit="attempts", max_attempts=7, max_updates=1, checkpoint_every=500,
                checkpoint_every_attempts=2, optimizer_name="adamw", positive_objective="reference_kl")
            full = ReferenceKLBackend()
            self.run_training(full, Feedback({"0"}), full_root, **kwargs)
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                self.run_training(ReferenceKLBackend(fail_at=3), Feedback({"0"}), crash_root, **kwargs)
            recovered = ReferenceKLBackend()
            result = self.run_training(recovered, Feedback({"0"}), crash_root, resume="auto", **kwargs)
            self.assertEqual(result["counts"]["attempted"], 7)
            self.assertEqual(len(read_rows(crash_root)), 7)
            self.assertTrue(any(row["skipped"] for row in read_rows(crash_root)))
            self.assertEqual(recovered.generations, full.generations[2:])
            self.assertTrue(torch.equal(recovered.model.weight, full.model.weight))
            def state(root):
                checkpoint = root / json.loads((root / "latest_checkpoint.json").read_text())["path"]
                return torch.load(checkpoint / "optimizer_state.pt", weights_only=True)
            expected, actual = state(full_root), state(crash_root)
            self.assertEqual(expected["param_groups"], actual["param_groups"])
            for index in expected["state"]:
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(expected["state"][index][key], actual["state"][index][key]))

    def test_reference_kl_all_supported_answers_still_skip_without_forward(self):
        with tempfile.TemporaryDirectory() as parent:
            backend = ReferenceKLBackend()
            result = self.run_training(backend, Feedback({"0", "1", "2"}), Path(parent) / "kl",
                budget_unit="attempts", max_attempts=4, optimizer_name="adamw", positive_objective="reference_kl")
            self.assertEqual(result["counts"], {"attempted": 4, "updated": 0, "skipped": 4})
            self.assertEqual(backend.forward_calls, 0)


if __name__ == "__main__":
    unittest.main()
