import numpy as np
from .frame_matching import match_frame_rows
from .shared_regions import frame_region_labels
from .ground_aware_superpoints import (
    fit_weighted_plane,
    classify_correspondences,
    UNCERTAIN,
)
from .translation_aggregation import estimate_ground_aware


def estimate_ground_band(block, prior):
    """Estimate a fixed robust residual band from the lower-image sampling grid."""
    H, W = map(int, block["image_shape"])
    n = np.asarray(prior["plane_normal"], float)
    d = float(prior["plane_d"])
    Hc = float(prior["H_chunk"])
    rr = np.arange(int(np.floor(0.55 * H)), H, 4)
    cc = np.arange(0, W, 4)
    raster = rr[:, None] * W + cc[None, :]
    vals = []
    counts = []
    xyz = np.asarray(block["xyz"])
    conf = np.asarray(block["confidence"]).reshape(len(xyz), -1)
    for k in range(len(xyz)):
        cfull = conf[k]
        mean = float(np.nanmean(cfull))
        p = xyz[k].reshape(-1, 3)[raster.reshape(-1)].astype(np.float64)
        c = cfull[raster.reshape(-1)].astype(np.float64)
        good = np.isfinite(p).all(1) & np.isfinite(c) & (c > mean)
        if good.any():
            vals.append(p[good] @ n + d)
            counts.append(int(good.sum()))
    if not vals:
        return {
            "valid": False,
            "reason": "NO_GROUND_SAMPLE_SUPPORT",
            "band": 0.015 * Hc,
            "support": 0,
        }
    z = np.concatenate(vals)
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med)))
    sigma = max(1.4826 * mad, 1e-6)
    band = float(np.clip(max(3 * sigma, 0.015 * Hc), 0.015 * Hc, 0.20 * Hc))
    return {
        "valid": True,
        "band": band,
        "signed_median": med,
        "robust_sigma": sigma,
        "support": int(len(z)),
        "sampled_points_per_frame_min": min(counts),
        "max_band": 0.20 * Hc,
    }


def fit_frame_plane(points, confidence, pixels, H, W, frame_mean, prior, band, Hc):
    p = np.asarray(points, dtype=np.float64)
    c = np.asarray(confidence, dtype=np.float64)
    pix = np.asarray(pixels, dtype=np.int64)
    row = pix // W
    col = pix % W
    keep = (
        (row >= int(np.floor(0.55 * H)))
        & (col % 4 == 0)
        & np.isfinite(p).all(1)
        & np.isfinite(c)
        & (c > frame_mean)
    )
    n = np.asarray(prior["plane_normal"], float)
    d = float(prior["plane_d"])
    if keep.any():
        keep &= np.abs(p @ n + d) <= band
    plane = fit_weighted_plane(p[keep], c[keep], n, min_points=100)
    if not plane["valid"]:
        return {
            **plane,
            "main_plane_angle_deg": float("nan"),
            "quality_valid": False,
            "reason": plane.get("reason", "FIT_INVALID"),
        }
    angle = float(np.degrees(np.arccos(np.clip(plane["normal"] @ n, -1, 1))))
    local_band = float(min(0.20 * Hc, max(3 * plane["robust_sigma"], 0.015 * Hc)))
    quality = (
        angle <= 8.0
        and plane["residual_p90"] <= max(2 * band, 0.025 * Hc)
        and plane["robust_sigma"] <= 0.10 * Hc
    )
    return {
        **plane,
        "band": local_band,
        "main_plane_angle_deg": angle,
        "quality_valid": bool(quality),
        "reason": ""
        if quality
        else ("MAIN_PLANE_MISMATCH" if angle > 8 else "LOCAL_PLANE_RESIDUAL_HIGH"),
    }


def align_adjacent_chunks(
    seq,
    j,
    left,
    right,
    prior_source,
    prior_target,
    band_source,
    band_target,
    frames,
    s,
    R,
    t_robust,
    load_image,
):
    expected_scale = float(prior_target["H_chunk"]) / float(prior_source["H_chunk"])
    if (
        abs(s - expected_scale) > 1e-12
        or np.linalg.det(R) <= 0
        or np.max(np.abs(R.T @ R - np.eye(3))) > 2e-4
    ):
        raise RuntimeError(
            f"invalid ground-scale/visual-rotation transform for edge {j}"
        )

    pair_rows = match_frame_rows(left, right)
    row_by_frame = {fid: (li, ri) for fid, li, ri in pair_rows}
    selected = {}

    for frame in frames:
        fid = int(frame["fid"])
        pixels = np.sort(frame["selected_pixels"])
        indices = np.searchsorted(frame["pixels"], pixels)
        if np.any(indices >= len(frame["pixels"])) or not np.array_equal(
            frame["pixels"][indices], pixels
        ):
            raise RuntimeError(
                f"Selected pixel index map failed for edge {j}, frame {fid}"
            )
        values = {
            "pixels": pixels,
            "source": frame["src_all"][indices].astype(np.float64),
            "target": frame["tgt_all"][indices].astype(np.float64),
            "source_confidence": frame["cs_all"][indices].astype(np.float64),
            "target_confidence": frame["ct_all"][indices].astype(np.float64),
        }
        selected[fid] = values


    def concatenate(parts, dtype=None):
        return np.concatenate(parts, dtype=dtype) if parts else np.empty(0, dtype=dtype)

    threshold = 0.1 * min(
        float(np.median(concatenate([v[key] for v in selected.values()])))
        for key in ("source_confidence", "target_confidence")
    )
    residuals = []
    weights = []
    confidence = []
    frame_ids = []
    classes = []
    region_ids = []
    for frame in frames:
        fid = int(frame["fid"])
        values = selected[fid]
        li, ri = row_by_frame[fid]
        height, width = map(int, left["image_shape"])
        source_frame_conf = np.asarray(right["confidence"][ri]).reshape(-1)
        target_frame_conf = np.asarray(left["confidence"][li]).reshape(-1)
        source_plane = fit_frame_plane(
            frame["src_all"],
            frame["cs_all"],
            frame["pixels"],
            height,
            width,
            float(np.nanmean(source_frame_conf)),
            prior_source,
            band_source["band"],
            float(prior_source["H_chunk"]),
        )
        target_plane = fit_frame_plane(
            frame["tgt_all"],
            frame["ct_all"],
            frame["pixels"],
            height,
            width,
            float(np.nanmean(target_frame_conf)),
            prior_target,
            band_target["band"],
            float(prior_target["H_chunk"]),
        )
        labels, _ = classify_correspondences(
            values["source"],
            values["target"],
            source_plane,
            target_plane,
            R,
            s,
            source_plane.get("band", band_source["band"]),
            target_plane.get("band", band_target["band"]),
        )
        if not source_plane.get("quality_valid", False) or not target_plane.get(
            "quality_valid", False
        ):
            labels[:] = UNCERTAIN

        valid = (values["source_confidence"] > threshold) & (
            values["target_confidence"] > threshold
        )
        weights.append(np.sqrt(
            np.maximum(values["source_confidence"], 0) * np.maximum(values["target_confidence"], 0)
        ) * valid)
        residuals.append(values["target"] - s * (values["source"] @ R.T))
        frame_ids.append(np.full(len(values["pixels"]), fid, dtype=np.int64))
        confidence.append(np.minimum(values["source_confidence"], values["target_confidence"]))
        classes.append(labels)
        segments = frame_region_labels(
            frame, right["local_c2w"][ri], left["local_c2w"][li], load_image(seq, fid, height, width)
        )
        region_ids.append(segments.ravel()[values["pixels"]])

    estimate = estimate_ground_aware(
        concatenate(residuals), concatenate(weights), concatenate(frame_ids, np.int64),
        concatenate(region_ids, np.int64), concatenate(classes, object), concatenate(confidence),
    )
    fallback = (
        not bool(estimate["valid"]) or not np.isfinite(estimate["translation"]).all()
    )
    translation = np.asarray(
        t_robust if fallback else estimate["translation"], dtype=float
    )
    if not np.isfinite(translation).all():
        raise RuntimeError(f"invalid translation estimate for edge {j}")
    return {
        "translation": translation,
        "fallback": fallback,
        "fallback_reason": (estimate.get("reason") or "INVALID_TRANSLATION")
        if fallback
        else "",
    }
