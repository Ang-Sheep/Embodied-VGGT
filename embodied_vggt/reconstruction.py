from __future__ import annotations
from pathlib import Path
import numpy as np
from .height_scale import estimate_submap_height
from .translation_consensus import huber_location


def load_block(root: Path, entry: dict) -> dict:
    """Read the decoded geometry and camera data needed by adjacent chunks."""
    with np.load(root / entry["file"], allow_pickle=False) as z:
        block = {
            k: z[k]
            for k in (
                "xyz",
                "dpt",
                "confidence",
                "mask",
                "frame_ids",
                "orig_frame_ids",
                "local_c2w",
                "intrinsics",
                "overlap_size",
                "image_shape",
            )
        }
    for key, value in block.items():
        if not value.flags.c_contiguous:
            block[key] = value.copy()
    return block


def assign_frame_owners(
    entries: list[dict], blocks: list[dict], n: int
) -> dict[int, tuple[int, int]]:
    """Choose one existing chunk pose for each physical input frame."""
    prev, curr = [], []
    for j in range(len(blocks) - 1):
        ids_a = np.asarray(blocks[j]["frame_ids"], dtype=np.int64).tolist()
        ids_b = np.asarray(blocks[j + 1]["frame_ids"], dtype=np.int64).tolist()
        orig_a = np.asarray(blocks[j]["orig_frame_ids"], dtype=np.int64).tolist()
        row_a = {fid: row for row, fid in reversed(list(enumerate(ids_a)))}
        row_b = {fid: row for row, fid in reversed(list(enumerate(ids_b)))}
        inter = [fid for fid in orig_a if fid in row_b]
        prev.append([row_a[fid] for fid in inter])
        curr.append([row_b[fid] for fid in inter])
    owners = {}
    for j, block in enumerate(blocks):
        ids = np.asarray(block["frame_ids"], dtype=np.int64).tolist()
        keep = list(range(len(ids)))
        if j < len(blocks) - 1:
            overlap = int(np.asarray(block["overlap_size"]).item())
            drop = set(prev[j][overlap // 2 :])
            keep = [row for row in keep if row not in drop]
        if j > 0:
            overlap = int(np.asarray(blocks[j - 1]["overlap_size"]).item())
            drop = set(curr[j - 1][: overlap // 2])
            keep = [row for row in keep if row not in drop]
        for row in keep:
            fid = int(ids[row])
            if fid in owners:
                raise RuntimeError(f"duplicate Assembler owner for frame {fid}")
            owners[fid] = (j, row)
    if sorted(owners) != list(range(n)):
        raise RuntimeError(f"Assembler owner map does not cover exactly 0..{n - 1}")
    return owners


def assemble_camera_poses(
    chunks: list[np.ndarray],
    blocks: list[dict],
    owners: dict[int, tuple[int, int]],
    n: int,
) -> np.ndarray:
    """Compose local camera poses with chunk transforms in input-frame order."""
    pieces, output_ids = [], []
    rows_by_chunk = [[] for _ in blocks]
    for chunk_index, row in owners.values():
        if 0 <= chunk_index < len(blocks):
            rows_by_chunk[chunk_index].append(int(row))
    for j, (block, owned) in enumerate(zip(blocks, rows_by_chunk)):
        if not owned:
            continue
        rows = np.asarray(sorted(owned), dtype=np.int64)
        ids = np.asarray(block["frame_ids"], dtype=np.int64)[rows]
        pieces.append(chunks[j][None] @ np.asarray(block["local_c2w"])[rows])
        output_ids.extend(ids.tolist())
    if not pieces:
        raise RuntimeError("Assembler has no owned frames")
    poses = np.concatenate(pieces, axis=0)
    output_ids = np.asarray(output_ids, dtype=np.int64)
    order = np.argsort(output_ids, kind="stable")
    if not np.array_equal(output_ids[order], np.arange(n)):
        raise RuntimeError("Assembler output rows are not physical input order")
    poses = poses[order]
    if poses.shape != (n, 4, 4) or not np.isfinite(poses).all():
        raise RuntimeError("invalid assembled camera poses")
    return poses


def height_prior(block: dict) -> dict:
    """Estimate the ground-relative height used to align neighboring chunks."""
    z = estimate_submap_height(
        block["xyz"],
        block["confidence"],
        block["local_c2w"],
        tuple(map(int, np.asarray(block["image_shape"]).reshape(-1))),
        frame_stride=1,
    )
    d = z.get("diagnostics", {})
    return {
        "valid": bool(z.get("valid")),
        "H_chunk": z.get("height"),
        "plane_normal": d.get("fitted_normal"),
        "plane_d": d.get("plane_offset"),
        "reason": z.get("reason", ""),
        "diagnostics": d,
    }


def fit_overlap_translation(
    frames: list[dict], scale: float, R: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Estimate a robust overlap translation with fixed scale and rotation."""
    xs, ys, cs, ct = [], [], [], []
    for f in frames:
        ix = np.searchsorted(f["pixels"], f["selected_pixels"])
        if np.any(ix >= len(f["pixels"])) or not np.array_equal(
            f["pixels"][ix], f["selected_pixels"]
        ):
            raise RuntimeError(
                "Selected pixel selection does not resolve to shared valid observations"
            )
        xs.append(np.asarray(f["src_all"][ix], dtype=np.float64))
        ys.append(np.asarray(f["tgt_all"][ix], dtype=np.float64))
        cs.append(np.asarray(f["cs_all"][ix], dtype=np.float64))
        ct.append(np.asarray(f["ct_all"][ix], dtype=np.float64))
    x, y, c0, c1 = map(np.concatenate, (xs, ys, cs, ct))
    threshold = 0.1 * min(float(np.median(c0)), float(np.median(c1)))
    weights = np.sqrt(np.maximum(c0, 0) * np.maximum(c1, 0)) * (
        (c0 > threshold) & (c1 > threshold)
    )
    delta = y - float(scale) * (x @ np.asarray(R, dtype=np.float64).T)
    robust, converged = huber_location(delta, weights)
    if robust is None or not np.isfinite(robust).all():
        raise RuntimeError("robust translation estimate is invalid")
    return (
        np.asarray(robust, dtype=np.float64),
        {
            "threshold": threshold,
            "valid_weighted_points": int(np.count_nonzero(weights)),
            "huber_converged": bool(converged),
            "weight_sum": float(weights.sum()),
        },
    )
