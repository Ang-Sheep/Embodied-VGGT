"""Embodied-VGGT cross-loop optimization.

The policy ranks consecutive triplets, protects original-loop endpoints,
initializes from raw adjacent edges, and performs one grouped Sim(3) PGO pass.
Dataset loading and camera assembly are provided by the caller.

The input transform convention matches :class:`Sim3LoopOptimizer`:
``(scale, rotation, translation)`` is a forward relative Sim(3) transform and
loop tuples are ``(source_node, target_node, transform)``. Do not derive the
adjacent input from a trajectory that has already been optimized with loops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_vggt.loop_selection import (
    POLICY_ID,
    GroupSelection,
    rank_triplet_candidates as rank_triplet_candidates,
    select_loop_protected_groups,
)
from embodied_vggt.loop_graph import (
    Sim3,
    LoopConstraint,
    compose_adjacent_transforms,
    _optimize_grouped,
)


Assembler = Callable[[np.ndarray], np.ndarray]
MAX_ITERATIONS = 30
LAMBDA_INIT = 1e-6


@dataclass
class LoopResult:
    """Chunk poses, camera poses, and optimization diagnostics."""

    nodes_c2w: np.ndarray
    trajectory_c2w: np.ndarray
    selection: GroupSelection
    status: str
    optimizer_history: list[dict[str, Any]]
    diagnostics: dict[str, Any]


def optimize_loop_graph(
    raw_adjacent_sim3: Sequence[Sim3],
    original_loop_constraints: Sequence[LoopConstraint],
    ranked_selection: Mapping[str, Any],
    assembler: Assembler,
) -> LoopResult:
    """Optimize grouped chunk poses, then assemble the camera trajectory.

    Adjacent measurements initialize the nodes. Loop edges trigger one grouped
    PGO pass; without loops, the assembled trajectory uses those initial nodes.
    """
    adjacent = list(raw_adjacent_sim3)
    loops = list(original_loop_constraints)
    if not adjacent and loops:
        raise ValueError("a single-chunk graph cannot contain loop edges")

    initial_nodes = compose_adjacent_transforms(adjacent)
    selection = select_loop_protected_groups(
        ranked_selection, loops, len(initial_nodes)
    )
    diagnostics: dict[str, Any] = {
        "raw_adjacent_edge_count": len(adjacent),
        "original_loop_count": len(loops),
        "loop_pgo_passes": 0,
        "selected_triplet_count": len(selection.selected_triplets),
        "loop_vetoed_triplet_starts": list(selection.vetoed_triplet_starts),
        "policy_id": POLICY_ID,
        "max_iterations": MAX_ITERATIONS,
        "lambda_init": LAMBDA_INIT,
    }

    if not loops:
        nodes = initial_nodes
        history: list[dict[str, Any]] = []
        status = "IDENTITY_NO_LOOP_RAW_SUPERPOINT_ALIGNMENT"
    else:
        nodes, history, pgo_diagnostics = _optimize_grouped(
            adjacent,
            loops,
            selection.groups,
            initial_nodes,
            max_iterations=MAX_ITERATIONS,
            lambda_init=LAMBDA_INIT,
        )
        diagnostics.update(pgo_diagnostics)
        diagnostics["loop_pgo_passes"] = 1
        status = (
            "GROUPED_CROSS_LOOP_PGO_COMPLETE"
            if selection.selected_triplets
            else "SINGLETON_PGO_COMPLETE"
        )

    trajectory = np.asarray(assembler(nodes))
    if trajectory.size == 0 or not np.isfinite(trajectory).all():
        raise RuntimeError(
            "original Assembler returned an empty or nonfinite trajectory"
        )
    return LoopResult(
        nodes_c2w=nodes,
        trajectory_c2w=trajectory,
        selection=selection,
        status=status,
        optimizer_history=history,
        diagnostics=diagnostics,
    )
