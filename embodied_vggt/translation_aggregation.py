"""Bounded, frame-balanced Ground/Non-ground regional Translation consensus."""

from __future__ import annotations
import numpy as np
from .ground_aware_superpoints import GROUND, NON


def geometric_median(points, tol=1e-10, max_iter=256):
    p = np.asarray(points, dtype=np.float64)
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        return None, False
    x = np.mean(p, axis=0)
    for _ in range(max_iter):
        d = np.linalg.norm(p - x, axis=1)
        if np.min(d) < tol:
            return p[int(np.argmin(d))].copy(), True
        w = 1 / np.maximum(d, tol)
        n = (p * w[:, None]).sum(0) / w.sum()
        if np.linalg.norm(n - x) < tol:
            return n, True
        x = n
    return x, False


def estimate_ground_aware(
    residuals,
    weights,
    physical_frame_ids,
    region_ids,
    classes,
    confidence,
    *,
    min_region_points=8,
    min_regions_per_class=3,
    min_frames_per_class=3,
):
    residuals = np.asarray(residuals, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    frame_ids = np.asarray(physical_frame_ids)
    region_ids = np.asarray(region_ids)
    classes = np.asarray(classes, dtype=object)
    confidence = np.asarray(confidence, dtype=np.float64)
    if residuals.shape != (len(weights), 3) or not (
        len(frame_ids)
        == len(region_ids)
        == len(classes)
        == len(confidence)
        == len(weights)
    ):
        return {"valid": False, "reason": "INPUT_SHAPE", "translation": None}

    valid = (
        np.isfinite(residuals).all(1)
        & np.isfinite(weights)
        & (weights > 0)
        & np.isfinite(confidence)
    )
    frame_centers = {}
    region_counts = {GROUND: 0, NON: 0}
    frame_counts = {GROUND: set(), NON: set()}
    for category in (GROUND, NON):
        for frame_id in sorted(set(frame_ids[valid & (classes == category)].tolist())):
            frame_mask = valid & (frame_ids == frame_id) & (classes == category)
            centers = []
            for region_id in np.unique(region_ids[frame_mask]):
                mask = frame_mask & (region_ids == region_id)
                if int(mask.sum()) < min_region_points:
                    continue
                region_weights = weights[mask]
                weight_sum = float(region_weights.sum())
                if not np.isfinite(weight_sum) or weight_sum <= 0:
                    continue
                centers.append(
                    np.sum(residuals[mask] * region_weights[:, None], axis=0)
                    / weight_sum
                )
                region_counts[category] += 1
                frame_counts[category].add(int(frame_id))
            if centers:
                frame_centers[(int(frame_id), category)], _ = geometric_median(centers)

    supports = {
        category: {
            "regions": region_counts[category],
            "frames": len(frame_counts[category]),
        }
        for category in (GROUND, NON)
    }
    if any(
        region_counts[category] < min_regions_per_class
        or len(frame_counts[category]) < min_frames_per_class
        for category in (GROUND, NON)
    ):
        return {
            "valid": False,
            "reason": "INSUFFICIENT_GROUND_OR_NONGROUND_SUPPORT",
            "translation": None,
            "supports": supports,
        }

    centers = {}
    for category in (GROUND, NON):
        values = np.asarray(
            [
                value
                for (frame_id, label), value in sorted(frame_centers.items())
                if label == category
            ],
            dtype=np.float64,
        )
        centers[category], _ = geometric_median(values)
    translation = 0.5 * centers[GROUND] + 0.5 * centers[NON]
    return {
        "valid": True,
        "reason": "",
        "translation": translation,
        "supports": supports,
    }
