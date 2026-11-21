"""Launch current-policy visual language training with frozen FaithScore feedback."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--student-family", choices=("llava15", "qwen25_vl"), default="llava15")
    parser.add_argument("--qwen-min-pixels", type=int)
    parser.add_argument("--qwen-max-pixels", type=int)
    parser.add_argument("--qwen-attention-implementation", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--verifier-python", help="Run the unchanged LLaVA FaithScore verifier in its existing Python environment")
    parser.add_argument("--verifier-model")
    parser.add_argument("--spancalib-model-root", type=Path,
                        help="Use frozen local SpanCalib dual-branch direct span feedback instead of FaithScore")
    parser.add_argument("--spancalib-python", type=Path,
                        help="Python environment containing the released SpanCalib models' runtime")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verifier-device", default="cuda")
    parser.add_argument("--share-verifier-backbone", action="store_true",
                        help="Use the student's identical frozen base for FaithScore with LoRA disabled")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--max-updates", type=int, default=5000)
    parser.add_argument("--max-attempts", type=int, default=100000)
    parser.add_argument("--budget-unit", choices=("updates", "attempts"), default="updates",
                        help="attempts completes after max-attempts image generations, including skipped updates")
    parser.add_argument("--expected-images", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--checkpoint-every-attempts", type=int,
                        help="Also seal a checkpoint after this many committed image-generation attempts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rollout-batch-size", type=int, default=1,
                        help="Images generated from the same actor snapshot before optimization")
    parser.add_argument("--batch-update-schedule", choices=("shared", "split_routed", "per_sample_routed"), default="shared",
                        help="Shared step, separate corrections plus mean KL, or one step per valid response")
    parser.add_argument("--retention-objective", choices=("reference_kl", "nll_protected_kl"),
                        help="All-positive objective; omitted preserves the previous schedule-specific protocol")
    parser.add_argument("--skip-fully-positive", action="store_true",
                        help="Routing ablation: skip fully supported answers without a KL or optimizer step")
    parser.add_argument("--decomposition-batch-size", type=int, default=1,
                        help="Answers per DeepSeek request, with separate requests overlapped within the rollout batch")
    parser.add_argument("--verifier-batch-size", type=int, default=1,
                        help="Maximum equal-length FaithScore prompts decoded in one inference call")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd",
                        help="sgd retains the original manual update; adamw uses stateful proposals with actual-step guards")
    parser.add_argument("--optimizer-beta1", type=float, default=0.9)
    parser.add_argument("--optimizer-beta2", type=float, default=0.999)
    parser.add_argument("--optimizer-eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=1.)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--max-update-norm", type=float, default=1e-3)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--resume", help="auto, or an immutable online checkpoint directory")
    parser.add_argument("--continue-from", help="Extend a sealed completed attempt-budget checkpoint into a NEW output directory; budgets stay cumulative")
    parser.add_argument("--routing-window-start", type=int,
                        help="Only summarize routed attempts after this number; defaults to the continuation parent count")
    parser.add_argument("--routing-window-size", type=int, default=100,
                        help="Committed image-attempts per routing summary window (default: 100)")
    parser.add_argument("--init-checkpoint", help="Sealed zero-update snapshot for a new experiment; not a continuation of its counters")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--audit-loss-change", action="store_true")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--decomposer-model")
    parser.add_argument("--canonicalize-uncertainty", action="store_true",
                        help="Ground definite candidate propositions extracted from hedged visual statements")
    parser.add_argument("--api-timeout", type=float, default=120.)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument("--decomposition-max-tokens", type=int, default=4096)
    parser.add_argument("--verifier-max-new-tokens", type=int, default=64)
    parser.add_argument("--positive-weight", type=float, default=1.)
    parser.add_argument("--negative-weight", type=float, default=1.)
    parser.add_argument("--positive-objective", choices=("nll", "reference_kl"), default="nll",
                        help="Positive anchors use NLL or full-vocabulary KL(original frozen base || student)")
    parser.add_argument("--feedback-routing", choices=("legacy", "split_nll_kl"), default="legacy",
                        help="split_nll_kl corrects mixed answers with NLL and retains verified all-positive answers with KL")
    parser.add_argument("--retention-kl-coefficient", type=float, default=0.1,
                        help="Routed retention multiplies both KL loss and the actual update norm cap by this factor")
    parser.add_argument("--sentence-correction", action="store_true",
                        help="Use verified source sentences as the correction units")
    return parser


def _gradient_inputs(module, args, kwargs):
    """Checkpointed frozen decoder inputs need an autograd leaf after MM concat."""
    import torch
    embeds = kwargs.get("inputs_embeds")
    if module.training and torch.is_grad_enabled() and embeds is not None and not embeds.requires_grad:
        kwargs = dict(kwargs, inputs_embeds=embeds.detach().requires_grad_(True))
    return args, kwargs


def make_backend(args):
    if args.student_family == "qwen25_vl":
        from mvpg_run.claim_feedback.qwen_backend import Qwen25VLBackend
        return Qwen25VLBackend(args.model_name, device=args.device, precision=args.precision,
            train=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
            min_pixels=args.qwen_min_pixels, max_pixels=args.qwen_max_pixels,
            attn_implementation=args.qwen_attention_implementation)
    from mvpg_run.claim_feedback.backends import LlavaBackend
    import inspect
    import functools
    import torch.utils.checkpoint as checkpoint_module

    class OnlineLlavaBackend(LlavaBackend):
        def generate(self, record, **kwargs):
            self.model.eval()
            self.model.config.use_cache = True
            self.model.config.cache_shape = (2048,)
            try:
                return super().generate(record, **kwargs)
            finally:
                self.model.config.use_cache = False

        def generate_batch(self, records, **kwargs):
            self.model.eval()
            self.model.config.use_cache = True
            self.model.config.cache_shape = (2048,)
            try:
                return super().generate_batch(records, **kwargs)
            finally:
                self.model.config.use_cache = False

        def token_nll(self, record, ids, **kwargs):
            # LLaVA/Vicuna dropout and our LoRA dropout are zero. Training mode
            # activates decoder checkpointing without stochastic regularization.
            self.model.train()
            self.model.config.use_cache = False
            return super().token_nll(record, ids, **kwargs)

        def token_nll_and_reference_kl(self, record, ids, **kwargs):
            self.model.train()
            self.model.config.use_cache = False
            return super().token_nll_and_reference_kl(record, ids, **kwargs)

    backend = OnlineLlavaBackend(args.model_name, device=args.device, precision=args.precision,
                                train=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    enable = backend.base.gradient_checkpointing_enable
    if "gradient_checkpointing_kwargs" in inspect.signature(enable).parameters:
        enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        # Transformers 4.34 calls torch.utils.checkpoint.checkpoint directly.
        # Its reentrant default is incompatible with our two autograd.grad
        # calls. This process-local default also covers that legacy decoder.
        checkpoint_module.checkpoint = functools.partial(checkpoint_module.checkpoint, use_reentrant=False)
        enable()
    if callable(getattr(backend.base, "enable_input_require_grads", None)):
        backend.base.enable_input_require_grads()
    backend.base.get_model().register_forward_pre_hook(_gradient_inputs, with_kwargs=True)
    return backend


def _validate_shared_verifier_args(args):
    """Sharing changes allocation only: the frozen verifier must be the same base."""
    if args.share_verifier_backbone and (getattr(args, "verifier_python", None)
            or getattr(args, "student_family", "llava15") != "llava15"):
        raise ValueError("Shared FaithScore requires a LLaVA student and no external verifier worker")
    if not args.share_verifier_backbone:
        return
    if Path(args.model_name).expanduser().resolve() != Path(args.verifier_model).expanduser().resolve():
        raise ValueError("shared verifier requires identical student base and verifier model paths")
    import torch
    student_device, verifier_device = torch.device(args.device), torch.device(args.verifier_device)
    if student_device.type != verifier_device.type:
        raise ValueError("shared verifier requires the same student and verifier device")
    if student_device != verifier_device:
        if student_device.type == "cuda":
            current = torch.cuda.current_device()
            indices = [device.index if device.index is not None else current
                       for device in (student_device, verifier_device)]
            if indices[0] == indices[1]:
                return
        raise ValueError("shared verifier requires the same student and verifier device")


def _validate_feedback_args(args):
    """Keep direct local span feedback separate from the FaithScore API path."""
    if args.spancalib_model_root:
        if not args.spancalib_python or args.feedback_routing != "split_nll_kl":
            raise ValueError("SpanCalib requires --spancalib-python and --feedback-routing split_nll_kl")
        if args.verifier_model or args.verifier_python or args.share_verifier_backbone:
            raise ValueError("SpanCalib cannot be combined with a FaithScore verifier")
        if args.decomposer_model or args.canonicalize_uncertainty or args.decomposition_batch_size != 1:
            raise ValueError("SpanCalib reads original answers directly and does not use claim decomposition")
        if args.verifier_batch_size != 1:
            raise ValueError("SpanCalib currently verifies whole answers sequentially; use --verifier-batch-size 1")
    elif args.spancalib_python:
        raise ValueError("--spancalib-python requires --spancalib-model-root")
    elif not args.verifier_model:
        raise ValueError("FaithScore requires --verifier-model")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if min(args.rollout_batch_size, args.decomposition_batch_size, args.verifier_batch_size) < 1:
        parser.error("batch sizes must be positive")
    if args.decomposition_batch_size > args.rollout_batch_size:
        parser.error("decomposition batch size cannot exceed the rollout batch size")
    if args.batch_update_schedule in ("split_routed", "per_sample_routed") and args.rollout_batch_size < 2:
        parser.error(f"{args.batch_update_schedule} requires a rollout batch size of at least two")
    try:
        _validate_feedback_args(args)
        _validate_shared_verifier_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    import fcntl
    lock_path = Path(args.output_dir).resolve().parent / (Path(args.output_dir).name + ".training.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    training_lock = lock_path.open("a")
    fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from mvpg_run.claim_feedback.data import read_jsonl
    from mvpg_run.claim_feedback.online_training import train_online
    from mvpg_run.claim_feedback.training import seed_everything
    raw = list(read_jsonl(args.input, validate=False))
    if len(raw) != args.expected_images or len({r["image"] for r in raw}) != len(raw):
        raise ValueError("Expected the configured number of unique training images")
    # Training references, old generated answers and labels are not exposed to
    # actor generation. The data preparation stage supplies benchmark exclusions.
    records = [{"id": str(r["id"]), "image": r["image"], "question": r["question"],
                "response": "", "claims": [], "metadata": r.get("metadata", {})} for r in raw]
    seed_everything(args.seed)
    verifier_process = None
    span_process = None
    try:
        if args.spancalib_model_root:
            from mvpg_run.claim_feedback.spancalib_online import OnlineSpanCalib
            span_process = OnlineSpanCalib(args.spancalib_python, args.spancalib_model_root,
                image_root=args.image_root, device=args.verifier_device,
                positive_weight=args.positive_weight, negative_weight=args.negative_weight)
            feedback = span_process.__enter__()
            backend = make_backend(args)
        elif args.verifier_python:
            from mvpg_run.claim_feedback.faithscore_runtime import make_feedback
            from mvpg_run.claim_feedback.faithscore_worker import FaithScoreVerifierProcess
            verifier_process = FaithScoreVerifierProcess(args.verifier_model,
                python_executable=args.verifier_python, device=args.verifier_device,
                precision=args.precision, max_new_tokens=args.verifier_max_new_tokens,
                # Keep worker startup logs beside the run: train_online requires
                # a genuinely empty directory before it seals a new plan.
                log_path=Path(args.output_dir).parent / (Path(args.output_dir).name + ".verifier_worker.log"))
            feedback = make_feedback(args, verifier=verifier_process)
            backend = make_backend(args)
        elif args.share_verifier_backbone:
            from mvpg_run.claim_feedback.faithscore_runtime import make_feedback
            from mvpg_run.claim_feedback.faithscore_verifier import FaithScoreVerifier
            backend = make_backend(args)
            verifier = FaithScoreVerifier.from_backend(backend, model_name=args.verifier_model,
                max_new_tokens=args.verifier_max_new_tokens)
            feedback = make_feedback(args, verifier=verifier)
        else:
            from mvpg_run.claim_feedback.faithscore_runtime import make_feedback
            feedback = make_feedback(args)
            backend = make_backend(args)
        configuration = {"model_name": str(Path(args.model_name).resolve()),
            "precision": args.precision,
            "input": str(Path(args.input).resolve()),
            "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
            "gradient_checkpointing": True, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha}
        if args.spancalib_model_root:
            configuration.update(span_feedback=feedback.configuration,
                verifier_execution="independent_local_spancalib_dual_worker_v1")
        else:
            configuration["verifier_model"] = str(Path(args.verifier_model).resolve())
        if args.student_family != "llava15":
            configuration.update(student_family=args.student_family, qwen_processor=backend.processor_config,
                student_runtime=backend.runtime_versions,
                reference_model=str(Path(args.model_name).resolve()),
                reference_execution="same_student_backbone_with_lora_disabled")
        if args.verifier_python:
            configuration.update(verifier_execution="independent_oldenv_faithscore_worker_v1",
                verifier_python=str(Path(args.verifier_python).resolve()))
        if args.canonicalize_uncertainty:
            configuration["canonicalize_uncertainty"] = True
        if args.share_verifier_backbone:
            configuration["verifier_execution"] = "shared_frozen_base_with_student_lora_disabled_v1"
        if args.retention_objective is not None:
            configuration["retention_objective"] = args.retention_objective
        if args.skip_fully_positive:
            configuration["skip_fully_positive"] = True
        if args.positive_objective == "reference_kl":
            configuration["positive_objective"] = args.positive_objective
        if args.feedback_routing == "split_nll_kl":
            configuration.update(feedback_routing=args.feedback_routing,
                                 retention_kl_coefficient=args.retention_kl_coefficient)
        if args.rollout_batch_size > 1:
            configuration.update(rollout_batch_size=args.rollout_batch_size,
                                 decomposition_batch_size=args.decomposition_batch_size,
                                 verifier_batch_size=args.verifier_batch_size)
        if args.batch_update_schedule in ("split_routed", "per_sample_routed"):
            configuration["batch_update_schedule"] = args.batch_update_schedule
        source_files = [Path(__file__), *[REPO / "mvpg_run/claim_feedback" / name for name in (
            "online_training.py", "faithscore_runtime.py", "faithscore_feedback.py",
            "faithscore_verifier.py", "optimization.py", "backends.py", "data.py")],
            REPO / "mvpg_run/llava_inference.py"]
        if args.student_family == "qwen25_vl":
            source_files.append(REPO / "mvpg_run/claim_feedback/qwen_backend.py")
        if args.spancalib_model_root:
            source_files += [REPO / "mvpg_run/claim_feedback/spancalib_online.py",
                             REPO / "mvpg_run/claim_feedback/spancalib_verifier.py"]
        if args.verifier_python:
            source_files += [REPO / "mvpg_run/claim_feedback/faithscore_worker.py",
                             REPO / "run/faithscore_verifier_worker.py"]
        if args.positive_objective == "reference_kl" or args.feedback_routing == "split_nll_kl":
            source_files.append(REPO / "mvpg_run/claim_feedback/metrics.py")
        saved_plan_path = Path(args.output_dir) / "plan.json"
        has_saved_windows = (saved_plan_path.is_file()
            and bool(json.loads(saved_plan_path.read_text(encoding="utf-8")).get("routing_windows")))
        if (args.continue_from or args.routing_window_start is not None or has_saved_windows
                or (not saved_plan_path.exists() and args.feedback_routing == "split_nll_kl" and args.budget_unit == "attempts")):
            source_files.append(REPO / "mvpg_run/claim_feedback/routing_windows.py")
        source_files.append(REPO / "mvpg_run/claim_feedback/training_diagnostics.py")
        if args.sentence_correction:
            configuration["sentence_correction"] = True
            source_files.append(REPO / "mvpg_run/claim_feedback/sentence_supervision.py")
        configuration["source_sha256"] = {
            str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
        result = train_online(backend, records, feedback, args.output_dir,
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
            retention_kl_coefficient=args.retention_kl_coefficient,
            retention_objective=args.retention_objective,
            skip_fully_positive=args.skip_fully_positive,
            sentence_correction=args.sentence_correction,
            continue_from=args.continue_from, routing_window_start=args.routing_window_start,
            routing_window_size=args.routing_window_size, rollout_batch_size=args.rollout_batch_size,
            batch_update_schedule=args.batch_update_schedule)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    finally:
        if span_process is not None:
            span_process.close()
        if verifier_process is not None:
            verifier_process.close()


if __name__ == "__main__":
    raise SystemExit(main())
