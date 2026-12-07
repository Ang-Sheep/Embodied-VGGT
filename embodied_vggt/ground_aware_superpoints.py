"""Ground, non-ground, and uncertain labels from predicted ground planes."""

from __future__ import annotations
import numpy as np

GROUND = "GROUND_CANDIDATE"
NON = "NON_GROUND"
UNCERTAIN = "UNCERTAIN"


def fit_weighted_plane(points, weights, reference_normal=None, min_points=100):
    p = np.asarray(points, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    ok = np.isfinite(p).all(1) & np.isfinite(w) & (w > 0)
    p = p[ok]
    w = w[ok]
    if len(p) < min_points:
        return {"valid": False, "reason": "INSUFFICIENT_SUPPORT", "count": len(p)}
    w = w / w.sum()
    c = (p * w[:, None]).sum(0)
    q = p - c
    cov = (q * w[:, None]).T @ q
    try:
        ev, V = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return {"valid": False, "reason": "NUMERICAL_FAILURE", "count": len(p)}
    ev = np.maximum(ev, 0.0)
    if ev[1] < 1e-10 or ev[1] / max(ev.sum(), 1e-15) < 1e-4:
        return {"valid": False, "reason": "DEGENERATE_SUPPORT", "count": len(p)}
    n = V[:, 0]
    if reference_normal is not None and n @ np.asarray(reference_normal) < 0:
        n = -n
    n = n / np.linalg.norm(n)
    d = -float(n @ c)
    res = np.abs(p @ n + d)
    med = float(np.median(res))
    mad = float(np.median(np.abs(res - med)))
    sigma = max(1.4826 * mad, 1e-6)
    return {
        "valid": True,
        "normal": n,
        "d": d,
        "count": len(p),
        "center": c,
        "eigenvalues": ev[::-1],
        "residual_median": med,
        "residual_p90": float(np.quantile(res, 0.9)),
        "robust_sigma": sigma,
        "band": float(max(3 * sigma, 1e-6)),
    }


def classify_correspondences(
    source_xyz,
    target_xyz,
    source_plane,
    target_plane,
    R,
    scale,
    source_band,
    target_band,
    max_normal_deg=8.0,
):
    """Labels only shared-pixel point pairs; failed local-plane checks yield UNCERTAIN."""
    x = np.asarray(source_xyz, dtype=np.float64)
    y = np.asarray(target_xyz, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    out = np.full(len(x), UNCERTAIN, dtype=object)
    if (
        not source_plane.get("valid")
        or not target_plane.get("valid")
        or x.shape != y.shape
        or x.ndim != 2
        or x.shape[1] != 3
    ):
        return out, {"valid": False, "reason": "INVALID_LOCAL_PLANE"}
    ns = np.asarray(source_plane["normal"])
    nt = np.asarray(target_plane["normal"])
    pred = R @ ns
    angle = float(np.degrees(np.arccos(np.clip(pred @ nt, -1, 1))))
    if not np.isfinite(angle) or angle > max_normal_deg:
        return out, {
            "valid": False,
            "reason": "NORMAL_MISMATCH",
            "normal_angle_deg": angle,
        }
    ds = np.abs(x @ ns + float(source_plane["d"]))
    dt = np.abs(y @ nt + float(target_plane["d"]))
    finite = (
        np.isfinite(x).all(1)
        & np.isfinite(y).all(1)
        & np.isfinite(ds)
        & np.isfinite(dt)
    )
    ground = finite & (ds <= source_band) & (dt <= target_band)
    non = finite & (ds > 2 * source_band) & (dt > 2 * target_band)
    out[ground] = GROUND
    out[non] = NON
    return out, {
        "valid": True,
        "reason": "",
        "normal_angle_deg": angle,
        "ground_count": int(ground.sum()),
        "non_ground_count": int(non.sum()),
        "uncertain_count": int((out == UNCERTAIN).sum()),
        "source_distance_median": float(np.median(ds[finite]))
        if finite.any()
        else float("nan"),
        "target_distance_median": float(np.median(dt[finite]))
        if finite.any()
        else float("nan"),
    }
