"""Rank triplets and select groups while protecting loop endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_vggt.loop_graph import LoopConstraint


POLICY_ID = "EMBODIED_VGGT_CROSS_LOOP"
FEATURE_ORDER = ("OR", "OT", "OP", "OS", "XR", "XT")
RANKED_FEATURES = ("OS", "XT")
POOL_PERCENT = 50
SCORE_MEAN_WEIGHT = 0.25


@dataclass(frozen=True)
class GroupSelection:
    """A complete node partition and its diagnostics."""

    groups: tuple[tuple[int, ...], ...]
    selected_triplets: tuple[tuple[int, int, int], ...]
    vetoed_triplet_starts: tuple[int, ...]
    pool_size: int


def rank_triplet_candidates(
    candidate_features: Sequence[Mapping[str, Any]], n_nodes: int
) -> dict[str, Any]:
    """Rank triplets from the current feature rows.

    Each of the ``n_nodes - 2`` candidate rows must provide ``triple_id``,
    ``valid``, and the six feature values ``OR, OT, OP, OS, XR, XT``.
    Only valid rows participate in feature ranking. Feature ranks use average
    ties and the normalization ``rank / M_valid - 0.5 / M_valid``.
    The score is ``max(OS, XT) + 0.25 * mean(OS, XT)``. Candidates sort by
    score, then mean rank, then physical triplet id. The pool size is
    ``min(floor(0.50 * (n_nodes - 2)), M_valid)``.

    Feature extraction is performed before this ranking step.
    """
    from scipy.stats import rankdata

    n_nodes = int(n_nodes)
    if n_nodes < 1:
        raise ValueError("a chunk graph must have at least one node")
    n_candidates = max(n_nodes - 2, 0)
    if len(candidate_features) != n_candidates:
        raise ValueError("feature table must contain every N-2 triplet exactly once")

    by_id: dict[int, Mapping[str, Any]] = {}
    for row in candidate_features:
        triple_id = int(row["triple_id"])
        if not 0 <= triple_id < n_candidates or triple_id in by_id:
            raise ValueError("feature table has an invalid or duplicate triplet id")
        by_id[triple_id] = row
    if sorted(by_id) != list(range(n_candidates)):
        raise ValueError("feature table is missing a triplet id")

    valid_ids = []
    for triple_id in range(n_candidates):
        valid_flag = by_id[triple_id]["valid"]
        if isinstance(valid_flag, str):
            normalized_flag = valid_flag.strip().lower()
            if normalized_flag not in {"true", "false", "1", "0"}:
                raise ValueError("valid must be a boolean or a boolean CSV value")
            is_valid = normalized_flag in {"true", "1"}
        elif isinstance(valid_flag, (bool, np.bool_)):
            is_valid = bool(valid_flag)
        else:
            raise ValueError("valid must be a boolean or a boolean CSV value")
        if is_valid:
            valid_ids.append(triple_id)
    valid_id_set = set(valid_ids)
    feature_ranks: dict[str, np.ndarray] = {}
    if valid_ids:
        count = len(valid_ids)
        for feature in FEATURE_ORDER:
            values = np.asarray(
                [float(by_id[triple_id][feature]) for triple_id in valid_ids],
                dtype=np.float64,
            )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"valid feature rows contain nonfinite {feature} values"
                )
            feature_ranks[feature] = (
                rankdata(values, method="average") / count - 0.5 / count
            )

    scored: list[tuple[float, float, int]] = []
    for row_index, triple_id in enumerate(valid_ids):
        selected_ranks = [
            float(feature_ranks[name][row_index]) for name in RANKED_FEATURES
        ]
        mean_rank = float(np.mean(selected_ranks))
        score = max(selected_ranks) + SCORE_MEAN_WEIGHT * mean_rank
        scored.append((score, mean_rank, triple_id))
    scored.sort()

    pool_size = min((POOL_PERCENT * n_candidates) // 100, len(scored))
    decisions: dict[str, dict[str, Any]] = {}
    for triple_id in range(n_candidates):
        if triple_id not in valid_id_set:
            decisions[str(triple_id)] = {
                "decision": "INVALID_SUPPORT",
                "reason": str(by_id[triple_id].get("invalid_reasons", "")),
            }
    for rank, (score, mean_rank, triple_id) in enumerate(scored):
        decisions[str(triple_id)] = {
            "decision": "IN_POOL" if rank < pool_size else "OUTSIDE_POOL",
            "rank": rank,
            "score": score,
            "selected_mean_rank": mean_rank,
        }

    return {
        "policy_id": POLICY_ID,
        "features": list(RANKED_FEATURES),
        "ratio_percent": POOL_PERCENT,
        "M": n_candidates,
        "M_valid": len(valid_ids),
        "K_pool": pool_size,
        "candidate_decisions": decisions,
        "feature_order": list(FEATURE_ORDER),
        "score_worst_weight": 1.0,
        "score_mean_weight": SCORE_MEAN_WEIGHT,
    }


def select_loop_protected_groups(
    selection: Mapping[str, Any],
    loop_constraints: Sequence[LoopConstraint],
    n_nodes: int,
) -> GroupSelection:
    """Apply the ranked, in-pool greedy triplet rule.

    Candidates are visited in ascending stored rank. A candidate is skipped
    when it overlaps a previously selected triplet. A candidate whose three
    nodes contain both endpoints of any original loop is vetoed; the consumed
    slot is not backfilled. Every unselected node becomes a singleton group.
    The input loop list is only inspected here and is never changed.
    """
    n_nodes = int(n_nodes)
    if n_nodes < 1:
        raise ValueError("n_nodes must be positive")
    if int(selection["M"]) != max(n_nodes - 2, 0):
        raise ValueError("cross-loop selection node count differs from the graph")

    pool_size = int(selection["K_pool"])
    if pool_size < 0:
        raise ValueError("K_pool must be nonnegative")
    ranked = sorted(
        (
            (int(start), decision)
            for start, decision in selection["candidate_decisions"].items()
            if "rank" in decision
        ),
        key=lambda item: item[1]["rank"],
    )

    endpoints: list[tuple[int, int]] = []
    for source, target, _measurement in loop_constraints:
        source, target = int(source), int(target)
        if not (0 <= source < n_nodes and 0 <= target < n_nodes):
            raise ValueError("original loop endpoint is outside the graph")
        endpoints.append((source, target))

    used: set[int] = set()
    triplets: list[tuple[int, int, int]] = []
    vetoed: list[int] = []
    for start, decision in ranked:
        rank = int(decision["rank"])
        if rank >= pool_size:
            break
        nodes = (start, start + 1, start + 2)
        if nodes[0] < 0 or nodes[-1] >= n_nodes:
            raise ValueError("ranked cross-loop triplet is outside the graph")
        node_set = set(nodes)
        if any(
            source in node_set and target in node_set for source, target in endpoints
        ):
            vetoed.append(start)
            continue
        if used.intersection(node_set):
            continue
        triplets.append(nodes)
        used.update(node_set)

    groups = tuple(
        sorted(
            triplets + [(node,) for node in range(n_nodes) if node not in used],
            key=lambda group: group[0],
        )
    )
    flat = [node for group in groups for node in group]
    if sorted(flat) != list(range(n_nodes)):
        raise RuntimeError(
            "cross-loop groups must partition all graph nodes exactly once"
        )
    owner = {node: group_id for group_id, group in enumerate(groups) for node in group}
    if any(owner[source] == owner[target] for source, target in endpoints):
        raise RuntimeError(
            "cross-loop placed both endpoints of an original loop in one group"
        )

    return GroupSelection(
        groups=groups,
        selected_triplets=tuple(triplets),
        vetoed_triplet_starts=tuple(vetoed),
        pool_size=pool_size,
    )
