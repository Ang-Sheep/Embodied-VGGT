"""Compose chunk transforms and solve the grouped Sim(3) graph."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pypose as pp
import torch

from scal3r.utils.loop.fastloop.solve_python import solve_system_py
from scal3r.utils.loop.optimizer import Sim3LoopOptimizer


Sim3 = tuple[float, np.ndarray, np.ndarray]
LoopConstraint = tuple[int, int, Sim3]


def compose_adjacent_transforms(adjacent_sim3: Sequence[Sim3]) -> np.ndarray:
    """Accumulate raw sequential Sim(3) edges into float32 chunk poses.

    This intentionally mirrors the Scal3R chunk-pose accumulation convention.
    It accepts only adjacent measurements, so Loop factors cannot influence
    the initialization through this function.
    """
    pose = np.eye(4, dtype=np.float32)
    poses = [pose.copy()]
    for edge_id, (scale, rotation, translation) in enumerate(adjacent_sim3):
        scale = float(scale)
        rotation = np.asarray(rotation, dtype=np.float32)
        translation = np.asarray(translation, dtype=np.float32).reshape(3)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"adjacent edge {edge_id} has invalid scale")
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError(f"adjacent edge {edge_id} has invalid rotation")
        if np.max(np.abs(rotation.T @ rotation - np.eye(3))) > 1e-3:
            raise ValueError(f"adjacent edge {edge_id} rotation is not orthonormal")
        if np.linalg.det(rotation) <= 0 or not np.isfinite(translation).all():
            raise ValueError(f"adjacent edge {edge_id} has invalid Sim(3) values")
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = np.float32(scale) * rotation
        transform[:3, 3] = translation
        pose = pose @ transform
        poses.append(pose.copy())
    return np.asarray(poses, dtype=np.float32)


def _canonical_groups(groups: Sequence[Sequence[int]], n_nodes: int):
    canonical = [tuple(map(int, group)) for group in groups]
    flattened = [node for group in canonical for node in group]
    if sorted(flattened) != list(range(n_nodes)):
        raise ValueError("groups must partition graph nodes exactly once")
    if any(
        len(group) not in (1, 3)
        or (len(group) == 3 and group != tuple(range(group[0], group[0] + 3)))
        for group in canonical
    ):
        raise ValueError("each group must be a singleton or a consecutive triplet")
    canonical.sort(key=lambda group: group[0])
    fixed_index = next(index for index, group in enumerate(canonical) if 0 in group)
    canonical.append(canonical.pop(fixed_index))
    node_to_group = np.empty(n_nodes, dtype=np.int64)
    for group_id, group in enumerate(canonical):
        for node in group:
            node_to_group[node] = group_id
    return canonical, node_to_group


def _node_ginv(xi: torch.Tensor, node_to_group: torch.Tensor, input_poses: pp.Sim3):
    # Every node in one group receives the same left Sim(3) correction.
    return (pp.Exp(pp.sim3(xi[node_to_group])) @ input_poses).Inv().Log()


def _edge_constants(
    input_poses: pp.Sim3,
    loop_measurements: pp.Sim3,
    loop_i: torch.Tensor,
    loop_j: torch.Tensor,
):
    """Build constants in the exact orientation used by Scal3R's residual."""
    inverse_poses = input_poses.Inv()
    n_nodes = len(input_poses)
    current = torch.arange(1, n_nodes, dtype=torch.long)
    previous = current - 1
    adjacent = inverse_poses[previous] @ inverse_poses[current].Inv()
    constants = pp.Sim3(torch.cat((adjacent.data, loop_measurements.data), dim=0))
    edge_i = torch.cat((current, loop_i))
    edge_j = torch.cat((previous, loop_j))
    return constants, edge_i, edge_j


def _edge_residual(constants: pp.Sim3, pose_i: pp.sim3, pose_j: pp.sim3):
    return (constants @ pp.Exp(pose_i) @ pp.Exp(pose_j).Inv()).Log().tensor()


def _group_jacobians(
    xi: torch.Tensor,
    node_to_group: torch.Tensor,
    input_poses: pp.Sim3,
    constants: pp.Sim3,
    edge_i: torch.Tensor,
    edge_j: torch.Tensor,
    epsilon: float = 1e-5,
):
    """Finite-difference the original edge residual in shared-group coordinates."""
    base = _node_ginv(xi, node_to_group, input_poses)
    n_edges = len(edge_i)
    jac_i = torch.empty((n_edges, 7, 7), dtype=xi.dtype)
    jac_j = torch.empty_like(jac_i)
    for component in range(7):
        plus = xi.clone()
        minus = xi.clone()
        plus[:, component] += epsilon
        minus[:, component] -= epsilon
        plus_nodes = _node_ginv(plus, node_to_group, input_poses)
        minus_nodes = _node_ginv(minus, node_to_group, input_poses)
        jac_i[:, :, component] = (
            _edge_residual(constants, plus_nodes[edge_i], base[edge_j])
            - _edge_residual(constants, minus_nodes[edge_i], base[edge_j])
        ) / (2 * epsilon)
        jac_j[:, :, component] = (
            _edge_residual(constants, base[edge_i], plus_nodes[edge_j])
            - _edge_residual(constants, base[edge_i], minus_nodes[edge_j])
        ) / (2 * epsilon)
    if not torch.isfinite(jac_i).all() or not torch.isfinite(jac_j).all():
        raise FloatingPointError("nonfinite cross-loop group Jacobian")
    return jac_i, jac_j


def _optimize_grouped(
    adjacent_sim3: Sequence[Sim3],
    loop_constraints: Sequence[LoopConstraint],
    groups: Sequence[Sequence[int]],
    initial_nodes: np.ndarray,
    max_iterations: int,
    lambda_init: float,
):
    """Perform one shared-left-correction grouped Sim(3) PGO pass."""
    optimizer = Sim3LoopOptimizer(
        max_iterations=max_iterations, lambda_init=lambda_init, device="cpu"
    )
    input_data = (
        optimizer.sequential_to_absolute_poses(list(adjacent_sim3))
        .data.double()
        .clone()
    )
    # Normalize quaternions before composing group transforms.
    input_data[:, 3:7] /= input_data[:, 3:7].norm(dim=1, keepdim=True)
    input_poses = pp.Sim3(input_data)

    canonical, node_map_np = _canonical_groups(groups, len(input_poses))
    loop_measurements, loop_i, loop_j = optimizer.build_loop_constraints(
        list(loop_constraints)
    )
    loop_measurements = pp.Sim3(loop_measurements.data.double())
    constants, edge_i, edge_j = _edge_constants(
        input_poses, loop_measurements, loop_i, loop_j
    )

    node_to_group = torch.from_numpy(node_map_np).long()
    xi = torch.zeros((len(canonical), 7), dtype=torch.float64)
    fixed_group = len(canonical) - 1  # The group containing node zero fixes the gauge.
    damping = float(lambda_init)
    history: list[dict[str, Any]] = []

    for iteration in range(max_iterations):
        node_state = _node_ginv(xi, node_to_group, input_poses)
        residual = _edge_residual(constants, node_state[edge_i], node_state[edge_j])
        if not torch.isfinite(residual).all():
            raise FloatingPointError("nonfinite cross-loop PGO residual")
        current_cost = float(residual.square().mean())
        jac_i, jac_j = _group_jacobians(
            xi, node_to_group, input_poses, constants, edge_i, edge_j
        )

        group_i = node_to_group[edge_i]
        group_j = node_to_group[edge_j]
        delta = solve_system_py(
            jac_i, jac_j, group_i, group_j, residual, 0.0, damping, fixed_group
        ).double()
        if not torch.isfinite(delta).all():
            raise FloatingPointError("nonfinite cross-loop PGO update")
        delta[fixed_group] = 0

        proposal = xi + delta
        proposed_state = _node_ginv(proposal, node_to_group, input_poses)
        proposed_residual = _edge_residual(
            constants, proposed_state[edge_i], proposed_state[edge_j]
        )
        proposed_cost = float(proposed_residual.square().mean())
        accepted = bool(np.isfinite(proposed_cost) and proposed_cost < current_cost)
        if accepted:
            xi = proposal
            damping /= 2
        else:
            damping *= 2
        history.append(
            {
                "iteration": iteration,
                "cost": current_cost,
                "candidate_cost": proposed_cost,
                "accepted": accepted,
                "step_norm": float(delta.norm()),
                "lambda": damping,
            }
        )
        if (
            current_cost < 1e-5
            and iteration >= 4
            and len(history) >= 5
            and history[-5]["cost"] / max(history[-1]["cost"], np.finfo(float).tiny)
            < 1.5
        ):
            break

    final_data = (pp.Exp(pp.sim3(xi[node_to_group])) @ input_poses).data
    final_data = final_data.detach().cpu().numpy()
    optimized_poses = (
        pp.Sim3(torch.from_numpy(final_data)).matrix().detach().cpu().numpy()
    )
    source_poses = input_poses.matrix().detach().cpu().numpy()

    float64_relative_error = 0.0
    for group in canonical:
        if len(group) != 3:
            continue
        for first, second in (
            (group[0], group[1]),
            (group[1], group[2]),
            (group[0], group[2]),
        ):
            before = np.linalg.inv(source_poses[first]) @ source_poses[second]
            after = np.linalg.inv(optimized_poses[first]) @ optimized_poses[second]
            float64_relative_error = max(
                float64_relative_error, float(np.max(np.abs(before - after)))
            )
    if float64_relative_error > 1e-8:
        raise RuntimeError("group-internal relative Sim(3) changed in float64")

    nodes = optimized_poses.astype(np.float32)
    float32_relative_error = 0.0
    for group in canonical:
        if len(group) != 3:
            continue
        for first, second in (
            (group[0], group[1]),
            (group[1], group[2]),
            (group[0], group[2]),
        ):
            before = np.linalg.inv(
                initial_nodes[first].astype(np.float64)
            ) @ initial_nodes[second].astype(np.float64)
            after = np.linalg.inv(nodes[first].astype(np.float64)) @ nodes[
                second
            ].astype(np.float64)
            float32_relative_error = max(
                float32_relative_error, float(np.max(np.abs(before - after)))
            )
    if float32_relative_error > 1e-4:
        raise RuntimeError(
            "group-internal relative Sim(3) changed after float32 export"
        )
    if nodes.shape != (len(adjacent_sim3) + 1, 4, 4) or not np.isfinite(nodes).all():
        raise RuntimeError("invalid optimized cross-loop node poses")

    return (
        nodes,
        history,
        {
            "group_relative_max_abs_float64": float64_relative_error,
            "group_relative_max_abs_float32": float32_relative_error,
            "optimizer": "scal3r.utils.loop.optimizer.Sim3LoopOptimizer",
            "solve_system": "scal3r.utils.loop.fastloop.solve_python.solve_system_py",
        },
    )
