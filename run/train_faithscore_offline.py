"""Train on one sealed frozen-base rollout/feedback corpus, without new rollouts.

The existing routed trainer retains its historical ``attempt`` field names.
Here an attempt is one presentation of a fixed cached example, not a fresh
student generation. The corpus provenance records this distinction explicitly.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from run.train_faithscore_online import build_parser as online_parser, make_backend
from mvpg_run.claim_feedback.offline_feedback import (
    FrozenCorpus, FrozenFeedback, ReplayBackend, file_sha256, SPAN_CORPUS_SCHEMA,
)


def build_parser():
    parser = online_parser()
    parser.description = __doc__
    parser.add_argument("--corpus", required=True,
                        help="Completed frozen-base corpus directory; never regenerated during training")
    parser.set_defaults(budget_unit="attempts", max_updates=10000, max_attempts=10000,
        checkpoint_every=1000, checkpoint_every_attempts=1000, rollout_batch_size=4,
        batch_update_schedule="per_sample_routed", retention_objective="reference_kl",
        feedback_routing="split_nll_kl", positive_objective="nll", optimizer="adamw",
        lr=0.002, max_update_norm=0.01, decomposition_batch_size=1, verifier_batch_size=None,
        canonicalize_uncertainty=None, log_every=100, tensorboard=True, audit_loss_change=True)
    return parser


def validate_configuration(args, corpus):
    """Reject silent changes to the online/offline ablation's defining controls."""
    span = bool(args.spancalib_model_root)
    if args.verifier_batch_size is None:
        args.verifier_batch_size = 1 if span else 4
    if args.canonicalize_uncertainty is None:
        args.canonicalize_uncertainty = not span
    required = {"budget_unit": "attempts",
        "rollout_batch_size": 4, "batch_update_schedule": "per_sample_routed",
        "positive_objective": "nll", "feedback_routing": "split_nll_kl",
        "retention_objective": "reference_kl"}
    for key, value in required.items():
        if getattr(args, key) != value:
            raise ValueError(f"Offline ablation requires {key}={value}")
    if args.continue_from:
        raise ValueError("Offline ablation starts from a sealed zero-update adapter, not --continue-from")
    if not args.init_checkpoint:
        raise ValueError("Provide the online control's sealed zero-update --init-checkpoint")
    if args.verifier_python or args.share_verifier_backbone:
        raise ValueError("Offline training does not instantiate a visual verifier")
    if args.max_attempts <= 0 or args.expected_images <= 0:
        raise ValueError("Offline image and presentation budgets must be positive")
    manifest = corpus.manifest
    if args.student_family != manifest.get("student_family", "llava15"):
        raise ValueError("Offline student family differs from the frozen corpus")
    if args.student_family == "qwen25_vl":
        processor = manifest.get("qwen_processor", {})
        for option, key in (("qwen_min_pixels", "min_pixels"), ("qwen_max_pixels", "max_pixels"),
                            ("qwen_attention_implementation", "attn_implementation")):
            requested = getattr(args, option)
            if requested is not None and requested != processor.get(key):
                raise ValueError(f"Offline {option} differs from the frozen Qwen processor")
        if manifest.get("qwen_sampling_overrides") != {"repetition_penalty": 1.0, "top_k": 50}:
            raise ValueError("Offline Qwen sampling differs from the online control")
    if span != (manifest["schema"] == SPAN_CORPUS_SCHEMA):
        raise ValueError("Offline feedback backend differs from the frozen corpus")
    if span:
        from run.train_faithscore_online import _validate_feedback_args
        _validate_feedback_args(args)
        if (Path(args.spancalib_model_root).resolve() != Path(manifest["spancalib_model_root"]).resolve()
                or Path(args.spancalib_python).absolute() != Path(manifest["feedback_protocol"]["worker_python"]).absolute()):
            raise ValueError("Offline SpanCalib model/runtime provenance differs from the corpus")
        if any(manifest["feedback_protocol"][key] != getattr(args, key)
               for key in ("positive_weight", "negative_weight")):
            raise ValueError("Offline SpanCalib label weights differ from the corpus")
    elif not args.verifier_model or args.spancalib_python:
        raise ValueError("Offline FaithScore replay requires its original verifier model identity")
    for key in (("model_name",) if span else ("model_name", "verifier_model")):
        if Path(getattr(args, key)).resolve() != Path(manifest[key]).resolve():
            raise ValueError(f"Offline {key} differs from the frozen corpus")
    if args.precision != manifest["precision"]:
        raise ValueError("Offline precision differs from frozen rollout precision")
    expected_generation = {"max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature, "top_p": args.top_p,
        "batch_size": args.rollout_batch_size, "seed": args.seed}
    if manifest["generation"] != expected_generation:
        raise ValueError("Offline replay generation settings differ from the sealed corpus")
    preparation = manifest.get("preparation_settings", {})
    for key in ("canonicalize_uncertainty", "decomposition_batch_size", "verifier_batch_size",
                "positive_weight", "negative_weight", "verifier_max_new_tokens"):
        if key in preparation and preparation[key] != getattr(args, key):
            raise ValueError(f"Offline {key} differs from the corpus feedback configuration")


def training_configuration(args, corpus):
    configuration = {"model_name": str(Path(args.model_name).resolve()),
        "precision": args.precision,
        "input": str(Path(args.input).resolve()), "input_sha256": corpus.input_sha256,
        "gradient_checkpointing": True, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "student_family": args.student_family, "canonicalize_uncertainty": args.canonicalize_uncertainty,
        "retention_objective": args.retention_objective, "positive_objective": args.positive_objective,
        "feedback_routing": args.feedback_routing, "retention_kl_coefficient": args.retention_kl_coefficient,
        "rollout_batch_size": args.rollout_batch_size,
        "decomposition_batch_size": args.decomposition_batch_size,
        "verifier_batch_size": args.verifier_batch_size, "batch_update_schedule": args.batch_update_schedule,
        "data_source": "offline_frozen_base", "counter_unit": "fixed_example_presentations",
        "fresh_rollouts": args.expected_images, "offline_feedback": corpus.provenance,
        "reference_model": str(Path(args.model_name).resolve()),
        "reference_execution": "same_student_backbone_with_lora_disabled"}
    if args.spancalib_model_root:
        configuration.update(span_feedback=corpus.manifest["feedback_protocol"],
            verifier_execution="offline_frozen_spancalib_replay_v1")
    else:
        configuration["verifier_model"] = str(Path(args.verifier_model).resolve())
        configuration["verifier_execution"] = "offline_frozen_faithscore_replay_v1"
    if args.student_family == "qwen25_vl":
        configuration.update(qwen_processor=corpus.manifest["qwen_processor"],
            student_runtime=corpus.manifest["student_runtime"],
            qwen_sampling_overrides=corpus.manifest["qwen_sampling_overrides"])
    source_files = [Path(__file__), REPO / "run/train_faithscore_online.py",
        REPO / "mvpg_run/llava_inference.py", *[
            REPO / "mvpg_run/claim_feedback" / name for name in (
                "offline_feedback.py", "online_training.py", "optimization.py", "backends.py",
                "data.py", "metrics.py", "routing_windows.py", "training_diagnostics.py",
                "checkpointing.py", "training.py")]]
    if args.spancalib_model_root:
        source_files.append(REPO / "mvpg_run/claim_feedback/spancalib_verifier.py")
    if args.student_family == "qwen25_vl":
        source_files.append(REPO / "mvpg_run/claim_feedback/qwen_backend.py")
    configuration["source_sha256"] = {
        str(path.relative_to(REPO)): file_sha256(path) for path in source_files}
    return configuration


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    corpus = FrozenCorpus(args.corpus, args.input, expected_images=args.expected_images)
    validate_configuration(args, corpus)
    # The sibling lock keeps a new train directory genuinely empty until the
    # unchanged trainer seals its plan. There is no API client or 13B model here.
    from mvpg_run.claim_feedback.grounded_judge import output_lock
    root = Path(args.output_dir).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(root.parent / (root.name + ".training.lock")):
        from mvpg_run.claim_feedback.training import seed_everything
        from mvpg_run.claim_feedback.online_training import train_online
        seed_everything(args.seed)
        student = make_backend(args)
        if args.student_family == "qwen25_vl":
            if student.processor_config != corpus.manifest["qwen_processor"]:
                raise ValueError("Student native Qwen processor differs from the frozen generator")
            if student.runtime_versions != corpus.manifest["student_runtime"]:
                raise ValueError("Student Qwen runtime differs from the frozen generator")
        validation = corpus.validate_alignments(student.tokenizer)
        configuration = training_configuration(args, corpus)
        provenance = dict(corpus.provenance, validation=validation,
            target_fixed_example_presentations=args.max_attempts,
            planned_epochs=args.max_attempts / args.expected_images)
        sidecar = root.parent / (root.name + ".offline_data.json")
        sidecar.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"offline_corpus_validated": provenance}, ensure_ascii=False), flush=True)
        result = train_online(ReplayBackend(student, corpus), corpus.records, FrozenFeedback(corpus), root,
            max_updates=args.max_updates, max_attempts=args.max_attempts,
            checkpoint_every=args.checkpoint_every, seed=args.seed,
            lr=args.lr, alpha=args.alpha, beta=args.beta, max_update_norm=args.max_update_norm,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
            image_root=args.image_root, resume=args.resume, config=configuration,
            tensorboard=args.tensorboard, audit_loss_change=args.audit_loss_change, log_every=args.log_every,
            optimizer_name=args.optimizer, optimizer_betas=(args.optimizer_beta1, args.optimizer_beta2),
            optimizer_eps=args.optimizer_eps, weight_decay=args.weight_decay, init_checkpoint=args.init_checkpoint,
            budget_unit=args.budget_unit, checkpoint_every_attempts=args.checkpoint_every_attempts,
            positive_objective=args.positive_objective, feedback_routing=args.feedback_routing,
            retention_kl_coefficient=args.retention_kl_coefficient, retention_objective=args.retention_objective,
            routing_window_start=args.routing_window_start, routing_window_size=args.routing_window_size,
            rollout_batch_size=args.rollout_batch_size, batch_update_schedule=args.batch_update_schedule)
        summary = dict(provenance, status=result["status"], counts=result["counts"],
            fixed_example_presentations=result["counts"]["attempted"],
            final_checkpoint=result.get("final_checkpoint"))
        (root / "offline_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
