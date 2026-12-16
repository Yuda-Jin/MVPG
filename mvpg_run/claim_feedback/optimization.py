"""Masked objectives and bounded response updates with direction modulation.

The signs refer to *parameter updates*: error NLL is increased and the positive
objective (NLL or reference KL) is decreased. Projection adapts gradient-conflict
methods, not an original optimizer.  It only constrains the selected average
positive loss to first order; it does not guarantee free-generation retention.

``max_update_norm`` bounds the norm of the actual representable parameter
delta, including parameter-dtype rounding.  ``correction_tolerance`` is tested
on the direction before positive norm rescaling; the post-rescaling sign and
absolute tolerance are reported separately.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import torch


MODES = ("modulated", "fixed", "positive", "negative", "project_only", "cfc")


def _number(name: str, value: Any, *, minimum: float = 0.0,
            strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value) or (value <= minimum if strict else value < minimum):
        relation = ">" if strict else ">="
        raise ValueError(f"{name} must be finite and {relation} {minimum}")
    return value


def masked_objectives(token_nll: torch.Tensor, units: Iterable[Mapping[str, Any]], *,
                      positive_token_loss: torch.Tensor | None = None):
    """Return separately normalized (positive, negative, statistics) objectives.

    Each retained unit contributes its mean token loss, weighted by ``weight``.
    ``positive_token_loss`` may replace NLL only for positive units, for example
    with full-vocabulary reference KL at the same response-token positions.
    Negative units always use ``token_nll``. The default remains unchanged.
    Empty, zero-weight, and explicitly unresolved units do not contribute.
    Alignment must already have resolved duplicate ownership: duplicate token
    indices, including indices shared across retained units, raise an error.
    No graph is detached from the returned objectives.
    """
    if not isinstance(token_nll, torch.Tensor) or token_nll.ndim != 1:
        raise ValueError("token_nll must be a one-dimensional torch.Tensor")
    if not token_nll.is_floating_point() or not torch.isfinite(token_nll).all().item():
        raise ValueError("token_nll must contain finite real floating-point values")
    if positive_token_loss is not None:
        if (not isinstance(positive_token_loss, torch.Tensor)
                or positive_token_loss.shape != token_nll.shape
                or positive_token_loss.device != token_nll.device):
            raise ValueError("positive_token_loss must match token_nll shape and device")
        if (not positive_token_loss.is_floating_point()
                or not torch.isfinite(positive_token_loss).all().item()):
            raise ValueError("positive_token_loss must contain finite real floating-point values")
    stats = {"input_units": 0, "skipped_units": 0,
             "positive_units": 0, "negative_units": 0,
             "positive_tokens": 0, "negative_tokens": 0,
             "positive_weight": 0.0, "negative_weight": 0.0}
    groups: dict[str, list[tuple[float, torch.Tensor]]] = {"+": [], "-": []}
    used: set[int] = set()
    dtype = torch.float64 if (token_nll.dtype == torch.float64 or
        (positive_token_loss is not None and positive_token_loss.dtype == torch.float64)) else torch.float32
    for unit in units:
        stats["input_units"] += 1
        if not isinstance(unit, Mapping):
            raise ValueError("every aligned unit must be a mapping")
        label = unit.get("label")
        if label not in ("+", "-", "?"):
            raise ValueError("aligned unit label must be '+', '-', or '?'")
        weight = _number("unit weight", unit.get("weight", 1.0))
        indices = unit.get("token_indices", [])
        if not isinstance(indices, (list, tuple)):
            raise ValueError("token_indices must be a list or tuple of integers")
        if any(isinstance(t, bool) or not isinstance(t, Integral) for t in indices):
            raise ValueError("token_indices must contain integers")
        indices = [int(t) for t in indices]
        if len(indices) != len(set(indices)):
            raise ValueError("a unit contains duplicate token indices")
        if any(t < 0 or t >= token_nll.numel() for t in indices):
            raise ValueError("token index lies outside token_nll")
        if label == "?" or weight == 0.0 or not indices:
            stats["skipped_units"] += 1
            continue
        if used.intersection(indices):
            raise ValueError("source-token ownership must be resolved before computing losses")
        used.update(indices)
        index = torch.tensor(indices, dtype=torch.long, device=token_nll.device)
        values = positive_token_loss if label == "+" and positive_token_loss is not None else token_nll
        mean = values.index_select(0, index).to(dtype=dtype).mean()
        groups[label].append((weight, mean))
        prefix = "positive" if label == "+" else "negative"
        stats[prefix + "_units"] += 1
        stats[prefix + "_tokens"] += len(indices)
    losses = {}
    for label, values in groups.items():
        if not values:
            losses[label] = None
            continue
        # Scale weights first to avoid overflow in an otherwise valid weighted
        # mean. Confidence weights are normally in [0, 1], but relative weights
        # remain supported by this loss helper.
        scale = max(w for w, _ in values)
        denominator = math.fsum(w / scale for w, _ in values)
        loss = sum((w / scale / denominator) * mean for w, mean in values)
        if not torch.isfinite(loss).item():
            raise ValueError("weighted objective is not finite")
        losses[label] = loss
        prefix = "positive" if label == "+" else "negative"
        try:
            total = math.fsum(w for w, _ in values)
        except OverflowError:
            total = float("inf")
        stats[prefix + "_weight"] = total
    return losses["+"], losses["-"], stats


def _parameters(model_or_parameters):
    values = (model_or_parameters.parameters() if hasattr(model_or_parameters, "parameters")
              else model_or_parameters)
    params = []
    seen = set()
    for p in values:
        if not isinstance(p, torch.Tensor):
            raise ValueError("parameters must be torch tensors")
        if not p.requires_grad:
            continue
        if not p.is_leaf or not p.is_floating_point():
            raise ValueError("trainable parameters must be real floating-point leaf tensors")
        if id(p) in seen:
            raise ValueError("duplicate trainable parameter")
        seen.add(id(p))
        params.append(p)
    return params


def _dot(left, right):
    # Per-tensor FP64 reductions avoid a giant concatenated adapter vector and
    # reduce errors in nearly orthogonal directions. Parameters may span devices.
    try:
        result = math.fsum(torch.sum(a.to(torch.float64) * b.to(torch.float64)).item()
                           for a, b in zip(left, right))
    except (OverflowError, ValueError) as exc:
        raise ValueError("nonfinite direction reduction; no parameters were changed") from exc
    if not math.isfinite(result):
        raise ValueError("nonfinite direction reduction; no parameters were changed")
    return result


def _norm(vector):
    return math.sqrt(max(0.0, _dot(vector, vector)))


def _cosine(left, right):
    denominator = _norm(left) * _norm(right)
    return max(-1.0, min(1.0, _dot(left, right) / denominator)) if denominator else None


def _finite(vector):
    return all(torch.isfinite(t).all().item() for t in vector)


def _validate_loss(loss, name):
    if loss is not None and (not isinstance(loss, torch.Tensor) or loss.ndim != 0
                             or not loss.is_floating_point()
                             or not torch.isfinite(loss.detach()).item()):
        raise ValueError(f"{name} must be a finite scalar floating-point tensor or None")


def _gradient(loss, params, retain_graph):
    if loss is None or not loss.requires_grad:
        grads = [None] * len(params)
    else:
        grads = torch.autograd.grad(loss, params, allow_unused=True,
                                    retain_graph=retain_graph)
    result = []
    for p, grad in zip(params, grads):
        dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
        if grad is None:
            result.append(torch.zeros_like(p, dtype=dtype))
        elif grad.layout != torch.strided:
            raise ValueError("sparse gradients are not supported by response_step")
        else:
            result.append(grad.detach().to(dtype=dtype))
    return result


def _finite_optimizer_state(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all().item())
    if isinstance(value, Mapping):
        return all(_finite_optimizer_state(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite_optimizer_state(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def _adamw_candidate(params, optimizer, direction, g_pos, g_neg, stats, *, lr,
                     max_update_norm, protected_mode, use_positive, use_negative,
                     protection_tolerance, correction_tolerance, audit_displacement=None):
    """Commit a bounded projected-AdamW proposal, or restore its entire state.

    AdamW's moments consume the already modulated gradient. Its actual proposal
    is then constrained in parameter space, since preconditioning and momentum
    do not preserve the input gradient's dot products. Accepted moments describe
    that input gradient, as in projected adaptive optimization; they do not claim
    to encode the subsequently projected displacement. Rejections roll back both
    parameters and moments, including the optimizer step counter.
    """
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError("optimizer must be torch.optim.AdamW or None")
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    if len(owned) != len(params) or {id(p) for p in owned} != {id(p) for p in params}:
        raise ValueError("AdamW must own exactly the selected trainable parameters")
    if any(float(group["lr"]) != lr for group in optimizer.param_groups):
        raise ValueError("AdamW parameter-group learning rates must match lr")
    if not _finite_optimizer_state(optimizer.state):
        raise ValueError("nonfinite AdamW state before the proposed update")
    stats.update(optimizer="adamw", optimizer_proposal_norm=0.0,
                 optimizer_proposal_positive_dot=None,
                 optimizer_proposal_correction_dot=None,
                 optimizer_proposal_projected=False,
                 optimizer_correction_fallback=False,
                 optimizer_rounding_repairs=0,
                 optimizer_state_advanced=False)
    old_values = [p.detach().clone() for p in params]
    old_state = copy.deepcopy(optimizer.state_dict())
    old_grads = [p.grad for p in params]
    committed = False
    gpos_sq = _dot(g_pos, g_pos) if use_positive else 0.0
    gpos_norm = math.sqrt(max(0.0, gpos_sq))
    direction_norm = stats["direction_norm"]
    # The guard uses FP64 reductions, but the vector arithmetic and parameter
    # addition still round. A tiny inward margin avoids an exact boundary when
    # the adaptive proposal requires a positive-halfspace projection.
    epsilon = max(torch.finfo(p.dtype).eps for p in params)

    def skip(reason):
        stats["reason"] = reason
        return stats

    def restore_values():
        with torch.no_grad():
            for p, old in zip(params, old_values):
                p.copy_(old)

    def constrain(candidate, margin_factor):
        candidate_norm = _norm(candidate)
        if protected_mode and use_positive:
            dot = _dot(g_pos, candidate)
            if dot > 0.0:
                if gpos_sq <= protection_tolerance:
                    return None
                margin = margin_factor * epsilon * gpos_norm * candidate_norm
                candidate = [a - ((dot + margin) / gpos_sq) * g
                             for a, g in zip(candidate, g_pos)]
                stats["optimizer_proposal_projected"] = True
        if protected_mode and use_negative and _dot(g_neg, candidate) <= 0.0:
            # A stale momentum direction can point against today's correction.
            # The previously certified current direction supplies a feasible
            # fallback, preserving the adaptive proposal's magnitude budget.
            if not candidate_norm:
                return None
            fallback, length = direction, direction_norm
            if stats["mode"] == "cfc" and use_positive:
                # AdamW consumed raw negative NLL ascent. Its fallback must
                # independently satisfy the supported-span constraint.
                cross = _dot(g_pos, direction)
                if cross > 0:
                    if gpos_sq <= protection_tolerance:
                        return None
                    coeff = (cross + margin_factor * epsilon * gpos_norm * length) / gpos_sq
                    fallback = [d - coeff*g for d, g in zip(direction, g_pos)]
                    length = _norm(fallback)
                    if not length or _dot(g_neg, fallback) <= correction_tolerance:
                        return None
            candidate = [d * (candidate_norm / length) for d in fallback]
            stats["optimizer_correction_fallback"] = True
        return candidate

    try:
        for p, d in zip(params, direction):
            p.grad = (-d).to(dtype=p.dtype)
        optimizer.step()
        if not _finite_optimizer_state(optimizer.state):
            raise ValueError("nonfinite AdamW candidate state; update rolled back")
        proposal = [p.detach().to(dtype=d.dtype) - old.to(dtype=d.dtype)
                    for p, old, d in zip(params, old_values, direction)]
        if not _finite(proposal) or not _finite([p.detach() for p in params]):
            raise ValueError("nonfinite AdamW candidate parameter; update rolled back")
        # The optimizer state is provisional until a representable, certified
        # displacement is found. All candidate additions use the original point.
        restore_values()
        proposal_norm = _norm(proposal)
        stats["optimizer_proposal_norm"] = proposal_norm
        stats["optimizer_proposal_positive_dot"] = _dot(g_pos, proposal) if use_positive else None
        stats["optimizer_proposal_correction_dot"] = _dot(g_neg, proposal) if use_negative else None
        if not proposal_norm:
            return skip("zero_actual_update")
        candidate = constrain(proposal, 8.0)
        if candidate is None:
            return skip("optimizer_no_feasible_proposal")
        scale = 1.0
        for attempt in range(25):
            candidate_norm = _norm(candidate)
            if not candidate_norm:
                return skip("zero_actual_update")
            scale = min(scale, max_update_norm / candidate_norm)
            values = [old + (delta * scale).to(dtype=p.dtype)
                      for p, old, delta in zip(params, old_values, candidate)]
            if not _finite(values):
                raise ValueError("nonfinite projected AdamW parameter; update rolled back")
            actual = [new.to(dtype=d.dtype) - old.to(dtype=d.dtype)
                      for new, old, d in zip(values, old_values, direction)]
            if not _finite(actual):
                raise ValueError("nonfinite projected AdamW delta; update rolled back")
            actual_norm = _norm(actual)
            if actual_norm > max_update_norm:
                stats["rounding_backoffs"] += 1
                # Do not halve an otherwise useful update for a tiny cap
                # overshoot. A common 1% inward rescale is recertified below.
                scale *= 0.99 * max_update_norm / actual_norm
                continue
            if actual_norm == 0.0:
                return skip("zero_actual_update")
            neg_dot = _dot(g_neg, actual) if use_negative else None
            pos_dot = _dot(g_pos, actual) if use_positive else None
            negative_ok = not (protected_mode and use_negative) or neg_dot > 0.0
            positive_ok = not (protected_mode and use_positive) or pos_dot <= 0.0
            if negative_ok and positive_ok:
                break
            stats["optimizer_rounding_repairs"] += 1
            # Repair the *observed representable* displacement, not just its
            # unrounded ancestor. Increasing the inward margin is useful for
            # parameter additions whose rounding straddles the guard boundary.
            candidate = constrain(actual, 8.0 * (2.0 ** attempt))
            if candidate is None:
                return skip("optimizer_no_feasible_proposal")
            scale = 1.0
        else:
            return skip("optimizer_actual_direction_guard")
        stats["actual_update_norm"] = actual_norm
        stats["norm_scale"] = actual_norm / proposal_norm
        stats["actual_correction_dot"] = neg_dot
        stats["actual_positive_dot"] = pos_dot
        if use_negative:
            stats["actual_correction_sign_ok"] = neg_dot > 0.0
            stats["actual_correction_above_tolerance"] = neg_dot > correction_tolerance
        if use_positive:
            stats["positive_guard_satisfied"] = pos_dot <= 0.0
        if audit_displacement is not None:
            stats["sample_audits"] = audit_displacement(actual)
        with torch.no_grad():
            for p, value in zip(params, values):
                p.copy_(value)
        stats.update(skipped=False, reason="updated", optimizer_state_advanced=True)
        committed = True
        return stats
    finally:
        if not committed:
            restore_values()
            optimizer.load_state_dict(old_state)
        for p, grad in zip(params, old_grads):
            p.grad = grad


@dataclass
class _ResponseDirection:
    parameters: list[torch.Tensor]
    direction: list[torch.Tensor] | None
    positive_gradient: list[torch.Tensor] | None
    negative_gradient: list[torch.Tensor] | None
    stats: dict[str, Any]


def response_direction(model_or_parameters, positive_loss, negative_loss, *,
                       mode="modulated", alpha=1.0, beta=1.0,
                       protection_tolerance=1e-12, correction_tolerance=0.0,
                       beta_backoff=0.5, max_backoffs=20):
    """Compute a response-local direction and release the loss graph.

    A missing direction means the response failed a pre-update guard. The
    returned gradients are detached and ordered like the trainable parameters.
    This function does not advance the optimizer or write any parameter value.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    alpha = _number("alpha", alpha)
    beta = _number("beta", beta)
    protection_tolerance = _number("protection_tolerance", protection_tolerance)
    correction_tolerance = _number("correction_tolerance", correction_tolerance)
    beta_backoff = _number("beta_backoff", beta_backoff, strict=True)
    if beta_backoff >= 1:
        raise ValueError("beta_backoff must be strictly between 0 and 1")
    if isinstance(max_backoffs, bool) or not isinstance(max_backoffs, Integral) or max_backoffs < 0:
        raise ValueError("max_backoffs must be a nonnegative integer")
    _validate_loss(positive_loss, "positive_loss")
    _validate_loss(negative_loss, "negative_loss")
    use_positive = positive_loss is not None and mode != "negative"
    use_negative = negative_loss is not None and mode != "positive"
    protected_mode = mode in ("modulated", "project_only")
    branch = ("both" if use_positive and use_negative else
              "positive_only" if use_positive else "negative_only" if use_negative else "none")
    stats = {"mode": mode, "branch": branch, "skipped": True, "reason": None,
             "positive_loss": float(positive_loss.detach().item()) if positive_loss is not None else None,
             "negative_loss": float(negative_loss.detach().item()) if negative_loss is not None else None,
             "conflict": False, "projection_applied": False, "protection_active": False,
             "beta_used": 0.0 if mode == "project_only" else beta, "backoffs": 0,
             "positive_gradient_norm": 0.0, "negative_gradient_norm": 0.0,
             "direction_norm": 0.0, "actual_update_norm": 0.0,
             "pre_direction_cosine": None, "post_direction_cosine": None,
             "correction_dot": None, "positive_dot": None,
             "actual_correction_dot": None, "actual_positive_dot": None,
             "correction_guard_satisfied": None,
             "actual_correction_sign_ok": None,
             "actual_correction_above_tolerance": None,
             "positive_guard_satisfied": None,
             "norm_scale": 0.0, "rounding_backoffs": 0}

    def skip(reason):
        stats["reason"] = reason
        return _ResponseDirection(params, None, None, None, stats)

    params = _parameters(model_or_parameters)
    if not params:
        return skip("no_trainable_parameters")
    if branch == "none":
        return skip("no_selected_objective")
    g_pos = _gradient(positive_loss if use_positive else None, params,
                      retain_graph=use_negative)
    g_neg = _gradient(negative_loss if use_negative else None, params, retain_graph=False)
    if not _finite(g_pos) or not _finite(g_neg):
        raise ValueError("nonfinite objective gradient; no parameters were changed")
    d_pos = [-g for g in g_pos]
    d_neg = g_neg
    stats["positive_gradient_norm"] = _norm(g_pos)
    stats["negative_gradient_norm"] = _norm(g_neg)
    stats["pre_direction_cosine"] = _cosine(d_neg, d_pos) if branch == "both" else None
    cross = _dot(d_neg, d_pos)
    stats["conflict"] = branch == "both" and cross < 0.0
    d_correct = d_neg
    if mode == "cfc":
        if not use_negative or not stats["negative_gradient_norm"]:
            return skip("no_corrective_direction")
        stats.update(beta_used=0.0, direction_norm=stats["negative_gradient_norm"],
                     protection_active=use_positive, correction_dot=_dot(g_neg, g_neg),
                     positive_dot=-cross if use_positive else None)
        return _ResponseDirection(params, g_neg, g_pos if use_positive else None, g_neg, stats)
    if protected_mode and branch == "both":
        positive_norm_sq = _dot(d_pos, d_pos)
        stats["protection_active"] = positive_norm_sq > protection_tolerance
        if cross < 0:
            if positive_norm_sq <= protection_tolerance:
                return skip("near_zero_protection")
            coefficient = cross / positive_norm_sq
            d_correct = [a - coefficient * b for a, b in zip(d_neg, d_pos)]
            stats["projection_applied"] = True
            if mode == "project_only":
                # Repair outward roundoff only. Keep both strict sign checks.
                residual = _dot(g_pos, d_correct)
                eps = max(torch.finfo(v.dtype).eps for v in d_correct)
                scale = math.sqrt(positive_norm_sq) * stats["negative_gradient_norm"]
                stats["projection_residual"] = residual
                if 0 < residual <= 8 * eps * scale:
                    inward = (residual + 2 * eps * scale) / positive_norm_sq
                    d_correct = [v + inward * p for v, p in zip(d_correct, d_pos)]
                    stats["projection_roundoff_repaired"] = True
        stats["post_direction_cosine"] = _cosine(d_correct, d_pos)

    beta_used = stats["beta_used"] if use_positive else 0.0
    alpha_used = alpha if use_negative else 0.0
    # Scalar checks permit coefficient search without allocating a new complete
    # adapter direction for every backoff attempt.
    if protected_mode and use_negative:
        correction_base = alpha_used * _dot(g_neg, d_correct)
        positive_interaction = _dot(g_neg, d_pos)
        valid = correction_base + beta_used * positive_interaction > correction_tolerance
        for _ in range(int(max_backoffs)):
            if valid or beta_used == 0.0:
                break
            beta_used *= beta_backoff
            stats["backoffs"] += 1
            valid = correction_base + beta_used * positive_interaction > correction_tolerance
        if not valid and beta_used != 0.0:
            beta_used = 0.0
            stats["backoffs"] += 1
            valid = correction_base > correction_tolerance
        stats["beta_used"] = beta_used
        stats["correction_guard_satisfied"] = valid
        if not valid:
            return skip("no_corrective_direction")
    else:
        stats["beta_used"] = beta_used

    direction = [alpha_used * a + beta_used * b for a, b in zip(d_correct, d_pos)]
    if not _finite(direction):
        raise ValueError("nonfinite update direction; no parameters were changed")
    direction_norm = _norm(direction)
    stats["direction_norm"] = direction_norm
    if direction_norm == 0.0:
        return skip("zero_direction")
    stats["correction_dot"] = _dot(g_neg, direction) if use_negative else None
    stats["positive_dot"] = _dot(g_pos, direction) if use_positive else None
    if protected_mode and use_negative and stats["correction_dot"] <= correction_tolerance:
        stats["correction_guard_satisfied"] = False
        return skip("correction_guard_after_rounding")
    if protected_mode and use_positive and stats["positive_dot"] > 0.0:
        stats["positive_guard_satisfied"] = False
        return skip("positive_direction_guard")

    return _ResponseDirection(params, direction, g_pos if use_positive else None,
                              g_neg if use_negative else None, stats)


def response_step(model_or_parameters, positive_loss, negative_loss, *,
                  mode="modulated", lr, alpha=1.0, beta=1.0,
                  max_update_norm=1.0, protection_tolerance=1e-12,
                  correction_tolerance=0.0, beta_backoff=0.5, max_backoffs=20,
                  optimizer=None):
    """Apply one bounded response update, with manual SGD by default.

    ``model_or_parameters`` is an nn.Module or an iterable of leaf parameters.
    ``fixed`` is the unmodified weighted-sum control: no projection, coefficient
    backoff, or preservation guard. ``positive`` and ``negative`` only use their
    named objective. ``project_only`` sets the active positive coefficient to 0;
    it still uses a positive gradient as a constraint when available.

    Protected modes check correction on the pre-clipping direction and audit
    its sign and positive-loss first-order change on the representable delta.
    All candidate values are validated before any parameter is mutated. Numerical
    guards may skip otherwise useful steps; they do not establish a finite-step
    loss or capability guarantee.

    Passing an AdamW instance uses a genuine optimizer proposal followed by
    actual-delta protection/correction constraints and the same global norm
    budget. Accepted AdamW moments track the modulated input gradient; rejected
    proposals restore both parameter and optimizer state. In this path
    ``norm_scale`` reports final-delta norm / raw AdamW-proposal norm.
    """
    lr = _number("lr", lr, strict=True)
    max_update_norm = _number("max_update_norm", max_update_norm, strict=True)
    proposal = response_direction(model_or_parameters, positive_loss, negative_loss,
        mode=mode, alpha=alpha, beta=beta, protection_tolerance=protection_tolerance,
        correction_tolerance=correction_tolerance, beta_backoff=beta_backoff,
        max_backoffs=max_backoffs)
    stats, direction = proposal.stats, proposal.direction
    if direction is None:
        return stats
    params, g_pos, g_neg = proposal.parameters, proposal.positive_gradient, proposal.negative_gradient
    use_positive, use_negative = g_pos is not None, g_neg is not None
    protected_mode = mode in ("modulated", "project_only", "cfc")
    if mode == "cfc" and optimizer is None:
        raise ValueError("CFC needs an AdamW proposal")

    def skip(reason):
        stats["reason"] = reason
        return stats

    if optimizer is not None:
        return _adamw_candidate(params, optimizer, direction, g_pos, g_neg, stats,
            lr=lr, max_update_norm=max_update_norm, protected_mode=protected_mode,
            use_positive=use_positive, use_negative=use_negative,
            protection_tolerance=protection_tolerance,
            correction_tolerance=correction_tolerance)

    scale = min(lr, max_update_norm / stats["direction_norm"])
    values = []
    deltas = []
    # Quantization can overshoot an ideal norm cap. Reduce the common positive
    # scale and recompute complete candidate values before committing anything.
    for attempt in range(25):
        values = [p.detach() + (d * scale).to(dtype=p.dtype)
                  for p, d in zip(params, direction)]
        if not _finite(values):
            raise ValueError("nonfinite candidate parameter; no parameters were changed")
        deltas = [new.to(dtype=d.dtype) - p.detach().to(dtype=d.dtype)
                  for new, p, d in zip(values, params, direction)]
        if not _finite(deltas):
            raise ValueError("nonfinite representable delta; no parameters were changed")
        actual_norm = _norm(deltas)
        if actual_norm <= max_update_norm:
            break
        stats["rounding_backoffs"] += 1
        scale *= min(0.5, 0.99 * max_update_norm / actual_norm)
    else:
        return skip("actual_update_norm_guard")
    stats["norm_scale"] = scale / lr
    if actual_norm == 0.0:
        return skip("zero_actual_update")
    stats["actual_correction_dot"] = _dot(g_neg, deltas) if use_negative else None
    stats["actual_positive_dot"] = _dot(g_pos, deltas) if use_positive else None
    if use_negative:
        stats["actual_correction_sign_ok"] = stats["actual_correction_dot"] > 0.0
        stats["actual_correction_above_tolerance"] = stats["actual_correction_dot"] > correction_tolerance
        if protected_mode and not stats["actual_correction_sign_ok"]:
            return skip("actual_correction_guard")
    if use_positive:
        stats["positive_guard_satisfied"] = stats["actual_positive_dot"] <= 0.0
        if protected_mode and not stats["positive_guard_satisfied"]:
            return skip("actual_positive_guard")

    with torch.no_grad():
        for p, new in zip(params, values):
            p.copy_(new)
    stats["skipped"] = False
    stats["reason"] = "updated"
    stats["actual_update_norm"] = actual_norm
    return stats


def retention_step(model_or_parameters, positive_loss, reference_kl, *, optimizer, lr,
                   kl_coefficient, max_update_norm, protection_tolerance=1e-12):
    """Descend supported-token NLL plus KL projected to respect that NLL.

    Only the conflicting component of KL is removed. NLL keeps coefficient one.
    AdamW's actual displacement is also guarded against increasing NLL to first
    order. KL need not decrease, and this is not a finite-step NLL guarantee.
    """
    lr = _number("lr", lr, strict=True)
    kl_coefficient = _number("kl_coefficient", kl_coefficient, strict=True)
    max_update_norm = _number("max_update_norm", max_update_norm, strict=True)
    protection_tolerance = _number("protection_tolerance", protection_tolerance)
    _validate_loss(positive_loss, "positive_loss")
    _validate_loss(reference_kl, "reference_kl")
    if positive_loss is None or reference_kl is None:
        raise ValueError("Retention modulation requires supported-token NLL and reference KL")
    params = _parameters(model_or_parameters)
    if not params:
        raise ValueError("Retention modulation requires trainable parameters")
    g_nll = _gradient(positive_loss, params, retain_graph=True)
    g_kl = _gradient(reference_kl, params, retain_graph=False)
    if not _finite(g_nll) or not _finite(g_kl):
        raise ValueError("Nonfinite retention gradient; no parameters were changed")
    dot = _dot(g_nll, g_kl)
    norm_sq = _dot(g_nll, g_nll)
    stats = dict(mode="nll_protected_kl", branch="positive_only", skipped=True,
        reason=None, positive_loss=float(positive_loss.detach()), negative_loss=None,
        positive_reference_kl=float(reference_kl.detach()),
        weighted_reference_kl=kl_coefficient * float(reference_kl.detach()),
        retention_kl_coefficient=kl_coefficient, positive_gradient_norm=math.sqrt(norm_sq),
        negative_gradient_norm=0.0, kl_gradient_norm=_norm(g_kl),
        kl_nll_dot_before=dot, kl_nll_dot_after=dot, kl_projection_applied=False,
        conflict=dot < 0, projection_applied=False, protection_active=norm_sq > protection_tolerance,
        direction_norm=0.0, actual_update_norm=0.0, positive_dot=None,
        actual_positive_dot=None, positive_guard_satisfied=None,
        actual_correction_dot=None, actual_correction_sign_ok=None,
        actual_correction_above_tolerance=None, norm_scale=0.0, rounding_backoffs=0)
    if dot < 0:
        if norm_sq <= protection_tolerance:
            stats["reason"] = "near_zero_protection"
            return stats
        g_kl = [value - (dot / norm_sq) * guard for value, guard in zip(g_kl, g_nll)]
        stats.update(kl_projection_applied=True, projection_applied=True,
                     kl_nll_dot_after=_dot(g_nll, g_kl))
    stats["projected_kl_gradient_norm"] = _norm(g_kl)
    direction = [-nll - kl_coefficient * kl for nll, kl in zip(g_nll, g_kl)]
    if not _finite(direction):
        raise ValueError("Nonfinite retention direction; no parameters were changed")
    stats["direction_norm"] = _norm(direction)
    stats["positive_dot"] = _dot(g_nll, direction)
    if not stats["direction_norm"]:
        stats["reason"] = "zero_direction"
        return stats
    if stats["positive_dot"] > 0:
        stats["reason"] = "positive_direction_guard"
        return stats
    return _adamw_candidate(params, optimizer, direction, g_nll, None, stats,
        lr=lr, max_update_norm=max_update_norm, protected_mode=True,
        use_positive=True, use_negative=False, protection_tolerance=protection_tolerance,
        correction_tolerance=0.0)


def commit_response_batch(model_or_parameters, proposals, *, optimizer, lr, max_update_norm,
                          protect_mean_positive=False):
    """Mean valid response-local directions and commit one bounded AdamW step.

    All proposals must be evaluated at the same current parameters. The shared
    displacement is audited against each response separately. A positive-only
    batch can also constrain the displacement against its mean loss gradient.
    """
    lr = _number("lr", lr, strict=True)
    max_update_norm = _number("max_update_norm", max_update_norm, strict=True)
    if type(protect_mean_positive) is not bool:
        raise ValueError("protect_mean_positive must be a boolean")
    params = _parameters(model_or_parameters)
    proposals = list(proposals)
    if any(len(item.parameters) != len(params) or
           any(source is not current for source, current in zip(item.parameters, params))
           for item in proposals):
        raise ValueError("Batch directions must use the same trainable parameters in order")
    valid = [item for item in proposals if item.direction is not None]
    if protect_mean_positive and any(item.positive_gradient is None or item.negative_gradient is not None
                                     for item in valid):
        raise ValueError("Mean-positive protection requires positive-only directions")
    stats = {"mode": "modulated_batch", "skipped": True, "reason": "no_selected_objective",
             "actual_update_norm": 0.0, "direction_norm": 0.0, "rounding_backoffs": 0,
             "optimizer_state_advanced": False, "sample_audits": [{} for _ in proposals],
             "direction_count": len(valid), "norm_scale": None}
    if not valid:
        return stats

    direction = [torch.zeros_like(value) for value in valid[0].direction]
    for item in valid:
        for total, value in zip(direction, item.direction):
            total.add_(value, alpha=1.0 / len(valid))
    stats["direction_norm"] = _norm(direction)
    if stats["direction_norm"] == 0.0:
        stats["reason"] = "zero_direction"
        return stats

    def audit_displacement(delta):
        audits = []
        for item in proposals:
            audit = {}
            if item.direction is not None:
                if item.positive_gradient is not None:
                    dot = _dot(item.positive_gradient, delta)
                    audit.update(actual_positive_dot=dot, positive_guard_satisfied=dot <= 0.0)
                if item.negative_gradient is not None:
                    dot = _dot(item.negative_gradient, delta)
                    audit.update(actual_correction_dot=dot, actual_correction_sign_ok=dot > 0.0)
            audits.append(audit)
        return audits

    g_pos = [-value for value in direction] if protect_mean_positive else None
    return _adamw_candidate(params, optimizer, direction, g_pos, None, stats, lr=lr,
        max_update_norm=max_update_norm, protected_mode=protect_mean_positive, use_positive=protect_mean_positive,
        use_negative=False, protection_tolerance=1e-12, correction_tolerance=0.0,
        audit_displacement=audit_displacement)
