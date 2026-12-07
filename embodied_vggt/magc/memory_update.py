"""Apply bounded runtime-memory updates and select an accepted candidate."""

from __future__ import annotations


from dataclasses import dataclass
from typing import Any

import torch

from .references import ReferenceBank
from .saved_tensors import save_replay_on_cpu
from embodied_vggt.magc.geometry_loss import _global_counts
from embodied_vggt.magc.gradients import (
    base_geometry_losses,
    compute_partition_loss,
)


@dataclass
class RefineResult:
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    log: dict[str, Any]
    accepted: bool


def _relative_clip(delta: torch.Tensor, reference: torch.Tensor, max_relative: float):
    reference_norm = torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
    delta_norm = torch.linalg.vector_norm(delta.float())
    max_norm = max_relative * reference_norm
    scale = torch.clamp(max_norm / delta_norm.clamp_min(1e-30), max=1.0)
    return delta * scale.to(delta.dtype)


def make_weight_candidate(
    weights_base: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    gradients: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lam: float,
    *,
    initial_relative_step: float = 1e-4,
    max_relative_step: float = 1e-3,
    eta_max: float = 1e5,
    gradient_floor: float = 1e-8,
    backtrack_factor: float = 1.0,
) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
    if not 0.0 <= float(lam) <= 1.0:
        raise ValueError("Refinement strength is outside the supported range")
    if len(weights_base) != 3 or len(gradients) != 3:
        raise ValueError("MAGC requires three fast-weight tensors and gradients")
    candidate: list[torch.Tensor] = []
    diagnostics = {
        "eta": [],
        "eta_uncapped": [],
        "base_weight_norm": [],
        "unweighted_relative_step": [],
        "relative_delta": [],
        "unweighted_gradient_norm": [],
        "weighted_gradient_norm": [],
    }
    for base, gradient in zip(weights_base, gradients):
        if base.shape != gradient.shape:
            raise ValueError("MAGC gradient shape differs from its fast weight")
        g = gradient.detach()
        g_norm = torch.linalg.vector_norm(g.float())
        base_norm = torch.linalg.vector_norm(base.float()).clamp_min(1e-12)
        if not torch.isfinite(g_norm) or float(g_norm) < gradient_floor:
            delta = torch.zeros_like(base)
            eta = 0.0
            desired_eta = 0.0
        else:
            desired_eta = (
                float(initial_relative_step)
                * float(base_norm)
                / max(float(g_norm), gradient_floor)
            )
            eta = min(float(eta_max), desired_eta)
            delta = _relative_clip(-eta * g, base, max_relative_step)
        delta = delta * float(backtrack_factor)
        new_weight = base + float(lam) * delta
        rel_delta = float(
            (torch.linalg.vector_norm((new_weight - base).float()) / base_norm).cpu()
        )
        unweighted_rel_delta = float(
            (torch.linalg.vector_norm(delta.float()) / base_norm).cpu()
        )
        candidate.append(new_weight.detach())
        diagnostics["eta"].append(float(eta))
        diagnostics["eta_uncapped"].append(float(desired_eta))
        diagnostics["base_weight_norm"].append(float(base_norm.cpu()))
        diagnostics["unweighted_relative_step"].append(unweighted_rel_delta)
        diagnostics["relative_delta"].append(rel_delta)
        diagnostics["unweighted_gradient_norm"].append(float(g_norm.cpu()))
        diagnostics["weighted_gradient_norm"].append(float(g_norm.cpu()) * float(lam))
    diagnostics["max_relative_bound"] = (
        float(max_relative_step) * float(lam) * float(backtrack_factor)
    )
    return tuple(candidate), diagnostics


def refine_runtime_weights(
    model,
    collector,
    batches,
    bank: ReferenceBank,
    *,
    lam: float,
    native_weights=None,
    on_first_trial_block=None,
    beta_motion: float = 0.5,
    beta_keep: float = 1.0,
    huber_delta: float = 0.05,
    initial_relative_step: float = 1e-4,
    max_relative_step: float = 1e-3,
    eta_max: float = 1e5,
    gradient_floor: float = 1e-8,
    backtracking_trials: int = 2,
    backtracking_factor: float = 0.5,
    guard_tolerance: float = 2e-3,
) -> RefineResult:
    if lam == 0.0:
        raise ValueError(
            "Disabled refinement must be bypassed before collector/reference construction"
        )
    if not bank.has_fit_support:
        base = tuple(
            weight.detach().clone() for weight in collector.shared_fast_weights[20]
        )
        return RefineResult(
            base,
            {
                "status": "fallback_no_fit_reference",
                "reason": "no valid fit ground/geometry support",
            },
            False,
        )
    if sum(_global_counts(bank, "guard").values()) <= 0:
        base = tuple(
            weight.detach().clone() for weight in collector.shared_fast_weights[20]
        )
        return RefineResult(
            base,
            {
                "status": "fallback_no_guard_reference",
                "reason": "no guard support for fixed acceptance check",
            },
            False,
        )

    if native_weights is None:
        device = next(model.parameters()).device
        native_weights = tuple(
            tuple(value.detach().to(device, copy=True) for value in collector.shared_fast_weights[layer])
            for layer in (20, 23)
        )
    weights_base, weights23 = native_weights
    weights_leaf = tuple(value.detach().requires_grad_(True) for value in weights_base)
    with save_replay_on_cpu(model.parameters(), snapshots=(*weights_base, *weights23)):
        gradients, fit_log, guard_base = base_geometry_losses(
            model, collector, batches, bank, weights_leaf, weights23,
            beta_motion=beta_motion, beta_keep=beta_keep, huber_delta=huber_delta,
        )
    if not all(torch.isfinite(grad).all() for grad in gradients) or not any(
        torch.count_nonzero(grad).item() for grad in gradients
    ):
        return RefineResult(
            weights_base,
            {"status": "fallback_invalid_or_zero_gradient", "fit": fit_log},
            False,
        )

    factor = 1.0
    last_guard = guard_base
    for attempt in range(backtracking_trials + 1):
        candidate, delta_log = make_weight_candidate(
            weights_base,
            gradients,
            lam,
            initial_relative_step=initial_relative_step,
            max_relative_step=max_relative_step,
            eta_max=eta_max,
            gradient_floor=gradient_floor,
            backtrack_factor=factor,
        )
        guard_candidate = compute_partition_loss(
            model,
            collector,
            batches,
            bank,
            candidate,
            weights23,
            split="guard",
            on_block=on_first_trial_block if attempt == 0 else None,
            beta_motion=beta_motion,
            beta_keep=beta_keep,
            huber_delta=huber_delta,
        )
        limit = float(guard_base["loss_total"]) + float(guard_tolerance)
        accepted = bool(
            torch.isfinite(torch.as_tensor(guard_candidate["loss_total"]))
            and guard_candidate["loss_total"] <= limit
        )
        last_guard = guard_candidate
        if accepted:
            return RefineResult(
                candidate,
                {
                    "status": "accepted",
                    "accepted": True,
                    "backtracking_attempts": attempt,
                    "backtracking_factor": factor,
                    "fit": fit_log,
                    "guard_base": guard_base,
                    "guard_candidate": guard_candidate,
                    "guard_limit": limit,
                    "update": delta_log,
                },
                True,
            )
        factor *= float(backtracking_factor)

    return RefineResult(
        weights_base,
        {
            "status": "fallback_guard_rejected",
            "accepted": False,
            "backtracking_attempts": backtracking_trials,
            "backtracking_factor": factor / float(backtracking_factor),
            "fit": fit_log,
            "guard_base": guard_base,
            "guard_candidate": last_guard,
            "guard_limit": float(guard_base["loss_total"]) + float(guard_tolerance),
            "update": delta_log,
        },
        False,
    )
