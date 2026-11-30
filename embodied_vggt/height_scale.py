"""VGGT-Long camera-height estimator adapted to Scal3R point maps."""

from __future__ import annotations

from typing import Any

import numpy as np


HEIGHT_ESTIMATOR_DEFAULTS = {
    "frame_stride": 3,
    "pixel_stride": 4,
    "row_start_fraction": 0.55,
    "column_margin_fraction": 0.0,
    "confidence_mean_multiplier": 1.0,
    "lower_vertical_quantile": 0.05,
    "upper_vertical_quantile": 0.50,
    "trim_iterations": 4,
    "trim_mad_multiplier": 1.5,
    "minimum_points": 1000,
    "maximum_normal_deviation_degrees": 8.0,
}


def _height_result(
    valid: bool,
    height: float | None,
    reason: str,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "valid": bool(valid),
        "height": float(height) if height is not None else None,
        "reason": reason,
        "diagnostics": diagnostics,
    }


def _reshape_frame_maps(
    xyz: np.ndarray,
    confidence: np.ndarray,
    image_shape: tuple[int, int] | list[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(xyz)
    confidence = np.asarray(confidence)
    if confidence.ndim == xyz.ndim and confidence.shape[-1] == 1:
        confidence = confidence[..., 0]

    if xyz.ndim == 4 and xyz.shape[-1] >= 3:
        if confidence.shape != xyz.shape[:3]:
            raise ValueError(
                f"confidence shape {confidence.shape} does not match xyz {xyz.shape[:3]}"
            )
        return xyz[..., :3], confidence

    if xyz.ndim != 3 or xyz.shape[-1] < 3:
        raise ValueError(f"xyz must have shape (F,H,W,3) or (F,H*W,3), got {xyz.shape}")
    if image_shape is None:
        raise ValueError("image_shape is required for flattened Scal3R point maps")
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height <= 0 or width <= 0 or xyz.shape[1] != height * width:
        raise ValueError(
            f"invalid image_shape {(height, width)} for flattened xyz shape {xyz.shape}"
        )
    confidence = confidence.reshape(xyz.shape[0], height, width)
    xyz = xyz[..., :3].reshape(xyz.shape[0], height, width, 3)
    return xyz, confidence


def estimate_submap_height(
    xyz: np.ndarray,
    confidence: np.ndarray,
    c2w: np.ndarray,
    image_shape: tuple[int, int] | list[int] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Estimate camera height with the VGGT-Long S-Height algorithm.

    The nominal up direction is the first predicted camera's local ``-Y``
    axis.  Lower-image samples passing a per-frame mean-confidence threshold
    are pooled, vertically quantile-filtered, and fitted with four rounds of
    confidence-weighted PCA plus MAD trimming.  Geometric and numerical checks return an invalid result when a sequence
    cannot support the estimate, allowing the caller to use its fallback.
    """

    params = dict(HEIGHT_ESTIMATOR_DEFAULTS)
    unknown = set(overrides) - set(params)
    if unknown:
        return _height_result(False, None, f"unknown_parameters:{sorted(unknown)}", {})
    params.update(overrides)
    diagnostics: dict[str, Any] = {"parameters": params.copy()}

    try:
        world_points, world_points_conf = _reshape_frame_maps(
            xyz, confidence, image_shape
        )
        extrinsic = np.asarray(c2w)
        if extrinsic.ndim != 3 or extrinsic.shape[1:] != (4, 4):
            raise ValueError(f"c2w must have shape (F,4,4), got {extrinsic.shape}")
        if extrinsic.shape[0] != world_points.shape[0]:
            raise ValueError(
                f"frame mismatch: xyz={world_points.shape[0]}, c2w={extrinsic.shape[0]}"
            )
    except (TypeError, ValueError) as exc:
        return _height_result(False, None, f"invalid_input:{exc}", diagnostics)

    def sample_points(frame, rows, cols):
        return world_points[frame][np.ix_(rows, cols)]

    return fit_sampled_height(world_points_conf, extrinsic, sample_points, params)


def fit_sampled_height(world_points_conf, extrinsic, sample_points, params):
    """Fit ground height using the requested pixels and each full confidence map."""
    diagnostics = {"parameters": params.copy()}
    frame_count, height, width = world_points_conf.shape
    diagnostics.update(
        frame_count=int(frame_count), image_height=int(height), image_width=int(width)
    )
    if frame_count == 0:
        return _height_result(False, None, "empty_submap", diagnostics)

    nominal_up = extrinsic[0, :3, :3] @ np.array([0.0, -1.0, 0.0])
    norm = float(np.linalg.norm(nominal_up))
    if not np.isfinite(norm) or norm < 1e-9:
        return _height_result(False, None, "invalid_nominal_up", diagnostics)
    nominal_up = nominal_up / norm
    diagnostics["nominal_up"] = nominal_up.tolist()

    frame_stride = int(params["frame_stride"])
    pixel_stride = int(params["pixel_stride"])
    if frame_stride <= 0 or pixel_stride <= 0:
        return _height_result(False, None, "invalid_stride", diagnostics)
    rows = np.arange(
        int(np.floor(float(params["row_start_fraction"]) * height)),
        height,
        pixel_stride,
    )
    cols = np.arange(
        int(np.floor(float(params["column_margin_fraction"]) * width)),
        int(np.ceil((1.0 - float(params["column_margin_fraction"])) * width)),
        pixel_stride,
    )
    if len(rows) == 0 or len(cols) == 0:
        return _height_result(False, None, "empty_pixel_sampling_grid", diagnostics)

    point_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    vertical_parts: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    sampled_frames: list[int] = []
    for frame in range(0, frame_count, frame_stride):
        pts = sample_points(frame, rows, cols).astype(np.float64)
        conf = world_points_conf[frame][np.ix_(rows, cols)].astype(np.float64)
        frame_conf = world_points_conf[frame].astype(np.float64)
        frame_mean_conf = float(np.nanmean(frame_conf))
        camera_center = extrinsic[frame, :3, 3].astype(np.float64)
        finite = (
            np.isfinite(pts).all(axis=-1)
            & np.isfinite(conf)
            & (conf > float(params["confidence_mean_multiplier"]) * frame_mean_conf)
        )
        relative = pts - camera_center
        vertical = relative @ nominal_up
        point_parts.append(pts[finite])
        weight_parts.append(conf[finite])
        vertical_parts.append(vertical[finite])
        centers.append(camera_center)
        sampled_frames.append(frame)

    points = np.concatenate(point_parts, axis=0)
    weights = np.concatenate(weight_parts, axis=0)
    vertical = np.concatenate(vertical_parts, axis=0)
    camera_centers = np.stack(centers, axis=0)
    diagnostics.update(
        sampled_frames=sampled_frames,
        confidence_filtered_points=int(len(points)),
    )
    if len(points) == 0 or not np.isfinite(vertical).any():
        return _height_result(False, None, "no_confident_finite_points", diagnostics)

    try:
        lower, upper = np.quantile(
            vertical,
            (
                float(params["lower_vertical_quantile"]),
                float(params["upper_vertical_quantile"]),
            ),
        )
    except (ValueError, FloatingPointError) as exc:
        return _height_result(
            False, None, f"vertical_quantile_failed:{exc}", diagnostics
        )
    selected = (vertical >= lower) & (vertical <= upper)
    points = points[selected]
    weights = weights[selected]
    diagnostics.update(
        lower_vertical=float(lower),
        upper_vertical=float(upper),
        quantile_selected_points=int(len(points)),
    )
    minimum_points = int(params["minimum_points"])
    if len(points) < minimum_points:
        return _height_result(False, None, "insufficient_quantile_points", diagnostics)

    normal = nominal_up.copy()
    offset = 0.0
    trim_counts: list[int] = []
    try:
        for _ in range(int(params["trim_iterations"])):
            weights = np.clip(weights, 1e-12, None)
            weight_sum = float(weights.sum())
            if not np.isfinite(weight_sum) or weight_sum <= 0.0:
                return _height_result(False, None, "invalid_plane_weights", diagnostics)
            weights = weights / weight_sum
            center = np.sum(points * weights[:, None], axis=0)
            covariance = (points - center).T @ ((points - center) * weights[:, None])
            _, eigenvectors = np.linalg.eigh(covariance)
            normal = eigenvectors[:, 0]
            if float(normal @ nominal_up) < 0.0:
                normal = -normal
            normal_norm = float(np.linalg.norm(normal))
            if not np.isfinite(normal_norm) or normal_norm < 1e-12:
                return _height_result(False, None, "invalid_plane_normal", diagnostics)
            normal = normal / normal_norm
            offset = -float(normal @ center)
            residual = np.abs(points @ normal + offset)
            median = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median)))
            robust_sigma = max(1.4826 * mad, 1e-9)
            keep = (
                residual <= median + float(params["trim_mad_multiplier"]) * robust_sigma
            )
            points = points[keep]
            weights = weights[keep]
            trim_counts.append(int(len(points)))
            if len(points) < minimum_points:
                diagnostics["trim_counts"] = trim_counts
                return _height_result(
                    False, None, "insufficient_trimmed_points", diagnostics
                )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return _height_result(False, None, f"plane_fit_failed:{exc}", diagnostics)

    deviation = float(
        np.degrees(np.arccos(np.clip(float(normal @ nominal_up), -1.0, 1.0)))
    )
    diagnostics.update(
        trim_counts=trim_counts,
        fitted_normal=normal.tolist(),
        plane_offset=float(offset),
        normal_deviation_degrees=deviation,
    )
    if deviation > float(params["maximum_normal_deviation_degrees"]):
        return _height_result(False, None, "normal_deviation_exceeded", diagnostics)

    camera_heights = camera_centers @ normal + offset
    camera_height = float(np.median(camera_heights))
    diagnostics["camera_heights"] = camera_heights.tolist()
    if not np.isfinite(camera_height) or camera_height <= 1e-8:
        return _height_result(False, None, "invalid_camera_height", diagnostics)
    return _height_result(True, camera_height, "", diagnostics)
