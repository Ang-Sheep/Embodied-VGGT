from __future__ import annotations


import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from chunk_reconstruction.utils.cam_utils import decode_camera_params
from chunk_reconstruction.utils.math_utils import affine_inverse, affine_padding
from chunk_reconstruction.utils.ray_utils import get_rays_from_ij
from ..height_scale import HEIGHT_ESTIMATOR_DEFAULTS, fit_sampled_height
from chunk_reconstruction.utils.offload_utils import materialize_payload

from .sampling import reference_partition


@dataclass(frozen=True)
class ShapeConstraint:
    frame_id: int
    pixels_uv: torch.Tensor  # [N, 2], integer (u, v), fixed by the initial prediction
    point_pairs: torch.Tensor  # [M, 2], indices into pixels_uv
    consensus: torch.Tensor  # [M], log distance / frozen chunk height
    weights: torch.Tensor  # [M], initial prediction confidence
    repair_mask: torch.Tensor
    keep_mask: torch.Tensor
    height_i: float
    height_j: float


@dataclass(frozen=True)
class MotionConstraint:
    frame_u: int
    frame_v: int
    consensus: torch.Tensor  # [3], local motion / frozen chunk height
    weight: float
    repair: bool
    keep: bool
    height_i: float
    height_j: float


@dataclass(frozen=True)
class PairGeometryReference:
    block_i: int
    block_j: int
    shape: tuple[ShapeConstraint, ...]
    motion: tuple[MotionConstraint, ...]
    seed: int = 0


@dataclass
class InitialChunkGeometry:
    block_index: int
    frame_ids: list[int]
    depth: np.ndarray  # [S, H, W]
    confidence: np.ndarray  # [S, H, W]
    intrinsics: np.ndarray  # [S, 3, 3]
    w2c: np.ndarray  # [S, 3, 4]
    c2w: np.ndarray  # [S, 4, 4]
    height: float | None
    height_diagnostics: dict[str, Any]
    h: int
    w: int


@dataclass
class ReferenceBank:
    blocks: dict[int, InitialChunkGeometry] = field(default_factory=dict)
    pairs: dict[tuple[int, int], PairGeometryReference] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    initial_prediction_sha256: str = ""

    @property
    def has_fit_support(self) -> bool:
        return any(
            reference_partition(item.frame_id, self.seed) == "fit"
            for pair in self.pairs.values()
            for item in pair.shape
        ) or any(
            reference_partition(item.frame_u, self.seed) == "fit"
            for pair in self.pairs.values()
            for item in pair.motion
        )


def _decode_initial_chunk(
    raw: Any, batch: Any, block_index: int
) -> InitialChunkGeometry:
    h = int(batch.meta.H[0].item())
    w = int(batch.meta.W[0].item())
    frame_ids = [int(x) for x in batch.src_inds[0].tolist()]
    depth = raw.dpt_map[0].reshape(len(frame_ids), h, w).detach().float().cpu()
    confidence = raw.dpt_cnf[0].reshape(len(frame_ids), h, w).detach().float().cpu()
    cam = raw.cam_map[0].detach().float().cpu()
    w2c, intrinsics = decode_camera_params(
        cam,
        h,
        w,
        batch.meta.cam_param_type[0],
        not bool(batch.meta.use_world_coord[0].item()),
    )
    if hasattr(raw, "scale") or (isinstance(raw, dict) and "scale" in raw):
        scale = raw.scale[0].detach().float().cpu()[None, None, None]
        depth = depth * scale.reshape(-1, 1, 1)
        w2c = w2c.clone()
        w2c[..., :3, 3:] *= scale.reshape(-1, 1, 1)
    c2w = affine_inverse(affine_padding(w2c)).cpu().numpy().astype(np.float64)

    def sample_points(frame, rows, cols):
        y, x = torch.meshgrid(torch.from_numpy(rows), torch.from_numpy(cols), indexing="ij")
        origin, direction = get_rays_from_ij(
            y[None].to(depth.dtype), x[None].to(depth.dtype), intrinsics[frame:frame + 1],
            w2c[frame:frame + 1, :3, :3], w2c[frame:frame + 1, :3, 3:], use_z_depth=True,
        )
        return (origin[0] + direction[0] * depth[frame, y, x].unsqueeze(-1)).numpy()

    height_result = fit_sampled_height(confidence.numpy(), c2w, sample_points, HEIGHT_ESTIMATOR_DEFAULTS)
    height_value = (
        float(height_result["height"]) if height_result.get("valid") else None
    )
    return InitialChunkGeometry(
        block_index=block_index,
        frame_ids=frame_ids,
        depth=depth.numpy(),
        confidence=confidence.numpy(),
        intrinsics=intrinsics.numpy().astype(np.float64),
        w2c=w2c.numpy().astype(np.float64),
        c2w=c2w,
        height=height_value,
        height_diagnostics=height_result,
        h=h,
        w=w,
    )


def _fixed_grid_pixels(height: int, width: int) -> np.ndarray:
    rows = np.unique(np.round(np.linspace(0, height - 1, 16)).astype(np.int64))
    cols = np.unique(np.round(np.linspace(0, width - 1, 16)).astype(np.int64))
    vv, uu = np.meshgrid(rows, cols, indexing="ij")
    return np.stack([uu.reshape(-1), vv.reshape(-1)], axis=-1)


def _initial_shape_values(
    block: InitialChunkGeometry,
    frame_id: int,
    pixels_uv: np.ndarray,
    point_pairs: np.ndarray,
):
    index = block.frame_ids.index(frame_id)
    uv = pixels_uv.astype(np.int64)
    d = block.depth[index, uv[:, 1], uv[:, 0]].astype(np.float64)
    k = block.intrinsics[index]
    pix = np.concatenate([uv.astype(np.float64) + 0.5, np.ones((len(uv), 1))], axis=1)
    rays = pix @ np.linalg.inv(k).T
    local_points = rays * d[:, None]
    distances = np.linalg.norm(
        local_points[point_pairs[:, 0]] - local_points[point_pairs[:, 1]], axis=-1
    )
    return np.log(np.maximum(distances, 1e-12) / float(block.height))


def _classify(diff: np.ndarray, keep_threshold: float, repair_threshold: float):
    absolute = np.abs(diff)
    return (absolute > keep_threshold) & (
        absolute <= repair_threshold
    ), absolute <= keep_threshold


def _make_pair_reference(
    left: InitialChunkGeometry,
    right: InitialChunkGeometry,
    *,
    seed: int,
    shape_keep_max: float,
    shape_repair_max: float,
    motion_keep_max: float,
    motion_repair_max: float,
    max_points_per_frame: int = 256,
    max_pairs_per_frame: int = 128,
) -> PairGeometryReference:
    common = sorted(set(left.frame_ids) & set(right.frame_ids))
    shapes: list[ShapeConstraint] = []
    motions: list[MotionConstraint] = []
    if left.height is not None and right.height is not None:
        grid = _fixed_grid_pixels(left.h, left.w)
        left_index = {frame_id: idx for idx, frame_id in enumerate(left.frame_ids)}
        right_index = {frame_id: idx for idx, frame_id in enumerate(right.frame_ids)}
        for frame_id in common:
            if reference_partition(frame_id, seed) not in {"fit", "guard"}:
                continue
            li, ri = left_index[frame_id], right_index[frame_id]
            depth_l = left.depth[li, grid[:, 1], grid[:, 0]]
            depth_r = right.depth[ri, grid[:, 1], grid[:, 0]]
            conf_l = left.confidence[li, grid[:, 1], grid[:, 0]]
            conf_r = right.confidence[ri, grid[:, 1], grid[:, 0]]
            # Classify relations using the initial prediction.
            valid_l = (
                np.isfinite(depth_l)
                & (depth_l > 1e-6)
                & np.isfinite(conf_l)
                & (conf_l > np.nanmean(left.confidence[li]))
            )
            valid_r = (
                np.isfinite(depth_r)
                & (depth_r > 1e-6)
                & np.isfinite(conf_r)
                & (conf_r > np.nanmean(right.confidence[ri]))
            )
            valid_indices = np.flatnonzero(valid_l & valid_r)
            if len(valid_indices) < 8:
                continue
            valid_indices = valid_indices[:max_points_per_frame]
            pixels = grid[valid_indices]
            pair_count = min(max_pairs_per_frame, len(pixels) // 2)
            if pair_count < 4:
                continue
            pairs = np.stack(
                [np.arange(pair_count), np.arange(pair_count, 2 * pair_count)], axis=-1
            )
            value_l = _initial_shape_values(left, frame_id, pixels, pairs)
            value_r = _initial_shape_values(right, frame_id, pixels, pairs)
            difference = value_l - value_r
            repair, keep = _classify(difference, shape_keep_max, shape_repair_max)
            confidence_pair = np.sqrt(
                np.maximum(conf_l[valid_indices[pairs[:, 0]]], 0.0)
                * np.maximum(conf_l[valid_indices[pairs[:, 1]]], 0.0)
                * np.maximum(conf_r[valid_indices[pairs[:, 0]]], 0.0)
                * np.maximum(conf_r[valid_indices[pairs[:, 1]]], 0.0)
            )
            weights = confidence_pair / max(float(np.nanmedian(confidence_pair)), 1e-8)
            weights = np.clip(weights, 0.1, 10.0)
            accepted = repair | keep
            if not accepted.any():
                continue
            shapes.append(
                ShapeConstraint(
                    frame_id=frame_id,
                    pixels_uv=torch.as_tensor(pixels, dtype=torch.long),
                    point_pairs=torch.as_tensor(pairs, dtype=torch.long),
                    consensus=torch.as_tensor(
                        (value_l + value_r) * 0.5, dtype=torch.float32
                    ),
                    weights=torch.as_tensor(weights, dtype=torch.float32),
                    repair_mask=torch.as_tensor(repair, dtype=torch.bool),
                    keep_mask=torch.as_tensor(keep, dtype=torch.bool),
                    height_i=float(left.height),
                    height_j=float(right.height),
                )
            )

        common_set = set(common)
        for frame_u in common:
            for gap in (5, 15):
                frame_v = frame_u + gap
                if frame_v not in common_set or reference_partition(
                    frame_u, seed
                ) != reference_partition(frame_v, seed):
                    continue
                split = reference_partition(frame_u, seed)
                if split not in {"fit", "guard"}:
                    continue
                il_u, il_v = left_index[frame_u], left_index[frame_v]
                ir_u, ir_v = right_index[frame_u], right_index[frame_v]
                pose_l_u, pose_l_v = left.c2w[il_u], left.c2w[il_v]
                pose_r_u, pose_r_v = right.c2w[ir_u], right.c2w[ir_v]
                motion_l = (
                    pose_l_u[:3, :3].T
                    @ (pose_l_v[:3, 3] - pose_l_u[:3, 3])
                    / float(left.height)
                )
                motion_r = (
                    pose_r_u[:3, :3].T
                    @ (pose_r_v[:3, 3] - pose_r_u[:3, 3])
                    / float(right.height)
                )
                denominator = max(
                    (np.linalg.norm(motion_l) + np.linalg.norm(motion_r)) * 0.5, 0.1
                )
                difference = float(np.linalg.norm(motion_l - motion_r) / denominator)
                repair, keep = _classify(
                    np.asarray([difference]), motion_keep_max, motion_repair_max
                )
                if not bool(repair[0] or keep[0]):
                    continue
                motions.append(
                    MotionConstraint(
                        frame_u=frame_u,
                        frame_v=frame_v,
                        consensus=torch.as_tensor(
                            (motion_l + motion_r) * 0.5, dtype=torch.float32
                        ),
                        weight=1.0,
                        repair=bool(repair[0]),
                        keep=bool(keep[0]),
                        height_i=float(left.height),
                        height_j=float(right.height),
                    )
                )
    return PairGeometryReference(
        left.block_index, right.block_index, tuple(shapes), tuple(motions), seed
    )


def _update_prediction_digest(digest, block_index, raw):
    digest.update(str(block_index).encode("ascii"))
    for name in ("cam_map", "dpt_map", "dpt_cnf"):
        array = getattr(raw, name).detach().contiguous().cpu().numpy()
        digest.update(name.encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))


def build_reference_bank(
    raw_outputs: list[Any],
    batches: list[Any],
    *,
    seed: int = 0,
    shape_keep_max: float = 0.03,
    shape_repair_max: float = 0.15,
    motion_keep_max: float = 0.05,
    motion_repair_max: float = 0.20,
) -> ReferenceBank:
    """Build adjacent-block constraints while materializing only two blocks."""
    bank = ReferenceBank(seed=seed)
    digest = hashlib.sha256()
    block_coverage: dict[str, dict[str, Any]] = {}
    previous: InitialChunkGeometry | None = None
    for block_index, (raw_ref, batch_ref) in enumerate(zip(raw_outputs, batches)):
        raw = materialize_payload(raw_ref, mmap=True)
        _update_prediction_digest(digest, block_index, raw)
        batch = materialize_payload(batch_ref)
        current = _decode_initial_chunk(raw, batch, block_index)
        block_coverage[str(block_index)] = {
            "frames": len(current.frame_ids),
            "height_valid": current.height is not None,
            "height": current.height,
            "height_reason": current.height_diagnostics.get("reason", ""),
        }
        if previous is not None:
            pair = _make_pair_reference(
                previous,
                current,
                seed=seed,
                shape_keep_max=shape_keep_max,
                shape_repair_max=shape_repair_max,
                motion_keep_max=motion_keep_max,
                motion_repair_max=motion_repair_max,
            )
            bank.pairs[(block_index - 1, block_index)] = pair
        previous = current
        del raw, batch
    bank.initial_prediction_sha256 = digest.hexdigest()
    bank.coverage = {
        "blocks": block_coverage,
        "pairs": {
            f"{i}-{j}": {
                "shape_frames": len(pair.shape),
                "shape_fit_frames": sum(
                    reference_partition(item.frame_id, seed) == "fit"
                    for item in pair.shape
                ),
                "shape_guard_frames": sum(
                    reference_partition(item.frame_id, seed) == "guard"
                    for item in pair.shape
                ),
                "motion_pairs": len(pair.motion),
                "motion_fit_pairs": sum(
                    reference_partition(item.frame_u, seed) == "fit"
                    for item in pair.motion
                ),
                "motion_guard_pairs": sum(
                    reference_partition(item.frame_u, seed) == "guard"
                    for item in pair.motion
                ),
            }
            for (i, j), pair in bank.pairs.items()
        },
    }
    return bank
