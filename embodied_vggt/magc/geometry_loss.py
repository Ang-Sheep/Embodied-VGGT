"""Compute fixed-reference shape and motion losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from chunk_reconstruction.utils.cam_utils import decode_camera_params
from chunk_reconstruction.utils.math_utils import affine_inverse, affine_padding
from .references import PairGeometryReference, ReferenceBank
from .sampling import reference_partition
from .memory_replay import ReplayPrediction


def _decode_frames(prediction: ReplayPrediction, frame_ids, image_shape):
    positions = [prediction.frame_ids.index(int(frame)) for frame in frame_ids]
    cam = prediction.cam_map[0, positions]
    return decode_camera_params(
        cam, *image_shape, prediction.cam_param_type, prediction.inverse_camera
    )


def _selected_depth(prediction: ReplayPrediction, frame_id: int):
    index = prediction.selected_frame_ids.index(int(frame_id))
    return prediction.dpt_map[0, index, ..., 0]


def _shape_values(prediction: ReplayPrediction, reference, inverse_intrinsics, side: str):
    depth = _selected_depth(prediction, reference.frame_id)
    uv = reference.pixels_uv.to(device=depth.device)
    pairs = reference.point_pairs.to(device=depth.device)
    pix = torch.stack(
        [
            uv[:, 0].to(depth.dtype) + 0.5,
            uv[:, 1].to(depth.dtype) + 0.5,
            torch.ones(len(uv), device=depth.device, dtype=depth.dtype),
        ],
        dim=-1,
    )
    rays = pix @ inverse_intrinsics.transpose(-1, -2)
    point_depth = depth[uv[:, 1], uv[:, 0]]
    points = rays * point_depth[:, None]
    distances = torch.linalg.vector_norm(
        points[pairs[:, 0]] - points[pairs[:, 1]], dim=-1
    ).clamp_min(1e-12)
    height = reference.height_i if side == "i" else reference.height_j
    return torch.log(distances / float(height))


def _motion_value(pose_u, pose_v, height: float):
    return (
        pose_u[:3, :3].transpose(-1, -2)
        @ (pose_v[:3, 3] - pose_u[:3, 3])
        / float(height)
    )


def _huber_sum(residual: torch.Tensor, delta: float) -> torch.Tensor:
    return F.huber_loss(
        residual, torch.zeros_like(residual), delta=delta, reduction="sum"
    )


def side_loss_sums(prediction, pair, side, split, image_shape, huber_delta):
    """Evaluate one chunk against the fixed targets of an overlap."""
    zero = prediction.cam_map.sum() * 0.0
    sums = dict.fromkeys(("shape_repair", "shape_keep", "motion_repair", "motion_keep"), zero)
    counts = dict.fromkeys(sums, 0)
    observations = {"shape_abs": [], "motion_abs": []}
    shapes = [ref for ref in pair.shape if reference_partition(ref.frame_id, pair.seed) == split]
    if shapes:
        _, intrinsics = _decode_frames(prediction, [ref.frame_id for ref in shapes], image_shape)
        inverse_intrinsics = torch.linalg.inv(intrinsics)
    for index, ref in enumerate(shapes):
        value = _shape_values(prediction, ref, inverse_intrinsics[index], side)
        observations["shape_abs"].append(value)
        residual = value - ref.consensus.to(value)
        weights = ref.weights.to(value)
        for key, mask in (("shape_repair", ref.repair_mask), ("shape_keep", ref.keep_mask)):
            n = int(mask.sum())
            if n:
                mask = mask.to(value.device)
                sums[key] = sums[key] + 0.5 * _huber_sum(residual[mask], 2 * huber_delta) * weights[mask].mean()
                counts[key] += n

    motions = [ref for ref in pair.motion if reference_partition(ref.frame_u, pair.seed) == split]
    if motions:
        frame_ids = list(dict.fromkeys(frame for ref in motions for frame in (ref.frame_u, ref.frame_v)))
        extrinsics, _ = _decode_frames(prediction, frame_ids, image_shape)
        poses = dict(zip(frame_ids, affine_inverse(affine_padding(extrinsics)).unbind()))
    for ref in motions:
        chunk_height = ref.height_i if side == "i" else ref.height_j
        value = _motion_value(poses[ref.frame_u], poses[ref.frame_v], chunk_height)
        observations["motion_abs"].append(value)
        penalty = 0.5 * _huber_sum(value - ref.consensus.to(value), 2 * huber_delta) * ref.weight
        for key, active in (("motion_repair", ref.repair), ("motion_keep", ref.keep)):
            if active:
                sums[key] = sums[key] + penalty
                counts[key] += 3

    return sums, counts, observations


def observation_differences(first, second):
    return {
        "shape_abs": [
            0.5 * (a - b).abs().mean() for a, b in zip(first["shape_abs"], second["shape_abs"], strict=True)
        ],
        "motion_abs": [
            torch.linalg.vector_norm(a - b) for a, b in zip(first["motion_abs"], second["motion_abs"], strict=True)
        ],
    }


def pair_loss_sums(pred_i, pred_j, pair, *, split, image_shape, huber_delta):
    left, counts, a = side_loss_sums(pred_i, pair, "i", split, image_shape, huber_delta)
    right, _, b = side_loss_sums(pred_j, pair, "j", split, image_shape, huber_delta)
    return {
        "sums": {key: left[key] + right[key] for key in left},
        "counts": counts,
        "diagnostics": observation_differences(a, b),
    }


def _global_counts(bank: ReferenceBank, split: str) -> dict[str, float]:
    counts = {
        key: 0.0
        for key in ("shape_repair", "shape_keep", "motion_repair", "motion_keep")
    }
    for pair in bank.pairs.values():
        for ref in pair.shape:
            if reference_partition(ref.frame_id, pair.seed) == split:
                counts["shape_repair"] += float(ref.repair_mask.sum().item())
                counts["shape_keep"] += float(ref.keep_mask.sum().item())
        for ref in pair.motion:
            if reference_partition(ref.frame_u, pair.seed) == split:
                counts["motion_repair"] += 3.0 * float(ref.repair)
                counts["motion_keep"] += 3.0 * float(ref.keep)
    return counts


def _total_from_sums(
    sums: dict[str, torch.Tensor],
    counts: dict[str, float],
    beta_motion: float,
    beta_keep: float,
    *,
    return_log: bool = True,
):
    shape_repair = sums["shape_repair"] / max(counts["shape_repair"], 1.0)
    shape_keep = sums["shape_keep"] / max(counts["shape_keep"], 1.0)
    motion_repair = sums["motion_repair"] / max(counts["motion_repair"], 1.0)
    motion_keep = sums["motion_keep"] / max(counts["motion_keep"], 1.0)
    repair = shape_repair + beta_motion * motion_repair
    keep = shape_keep + beta_motion * motion_keep
    total = repair + beta_keep * keep
    if not return_log:
        return total, {}
    return total, {
        "shape_repair": float(shape_repair.detach().cpu()),
        "shape_keep": float(shape_keep.detach().cpu()),
        "motion_repair": float(motion_repair.detach().cpu()),
        "motion_keep": float(motion_keep.detach().cpu()),
        "repair": float(repair.detach().cpu()),
        "keep": float(keep.detach().cpu()),
    }
