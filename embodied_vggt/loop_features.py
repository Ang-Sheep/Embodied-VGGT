from pathlib import Path
from collections import deque
import json
import numpy as np
from scipy.spatial.transform import Rotation

FEATURES = ("OR", "OT", "OP", "OS", "XR", "XT")


def decompose_similarity(M: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    A = np.asarray(M[:3, :3], np.float64)
    s = float(np.cbrt(np.linalg.det(A)))
    R = A / s
    if s <= 0 or not np.isfinite(s) or np.max(np.abs(R.T @ R - np.eye(3))) > 1e-3:
        raise ValueError("invalid chunk Sim(3)")
    return s, R, np.asarray(M[:3, 3], np.float64)


def quantile(x, quantile):
    return float(np.quantile(np.asarray(x, np.float64), quantile, method="linear"))


def so3_deg(A, B):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(A.T @ B).as_rotvec())))


def grid_indices(shape):
    h, w = map(int, shape)
    yy = np.floor((np.arange(32) + 0.5) * h / 32).astype(int)
    xx = np.floor((np.arange(32) + 0.5) * w / 32).astype(int)
    return (yy[:, None] * w + xx[None, :]).reshape(-1)


def load_chunk_geometry(cache: Path, entry: dict, G: np.ndarray) -> dict:
    p = cache / entry["file"]
    gs, gr, gt = decompose_similarity(G)
    with np.load(p, allow_pickle=False) as z:
        frame_ids = np.asarray(z["frame_ids"], np.int64)
        orig_ids = np.asarray(z["orig_frame_ids"], np.int64)
        if len(set(map(int, frame_ids))) != len(frame_ids) or set(
            map(int, frame_ids)
        ) != set(map(int, orig_ids)):
            raise ValueError(f"{entry['index']}: frame identity not one-to-one")
        c2w = np.asarray(z["local_c2w"], np.float64)
        if len(c2w) != len(frame_ids) or not np.isfinite(c2w).all():
            raise ValueError("local_c2w row identity invalid")
        image_shape = tuple(map(int, z["image_shape"]))
        idx = grid_indices(image_shape)
        xyz = np.asarray(z["xyz"][:, idx, :], np.float32)
        allconf = z["confidence"]
        conf = np.asarray(allconf[:, idx, 0], np.float32)
        mask = np.asarray(z["mask"][:, idx, 0], bool)
        med_conf = np.median(allconf.reshape(len(frame_ids), -1), axis=1)
        if xyz.shape != (len(frame_ids), 1024, 3):
            raise ValueError("pixel grid mismatch")
    row = {int(fid): i for i, fid in enumerate(frame_ids)}
    centers = c2w[:, :3, 3] @ (gs * gr).T + gt
    rotations = np.einsum("ij,njk->nik", gr, c2w[:, :3, :3])
    if not np.isfinite(centers).all() or not np.isfinite(rotations).all():
        raise ValueError("invalid camera pose")
    points = np.einsum("ij,nkj->nki", gs * gr, xyz.astype(np.float64)) + gt
    return {
        "row": row,
        "ordered_ids": list(map(int, orig_ids)),
        "centers": centers,
        "rotations": rotations,
        "points": points.astype(np.float32),
        "confidence": conf,
        "mask": mask,
        "median_conf": med_conf,
        "shape": image_shape,
    }


def shared_frame_order(a: dict, b: dict, order: dict) -> list[int]:
    return sorted(set(a["row"]).intersection(b["row"]), key=lambda f: order[f])


def camera_center(c: dict, fid: int):
    return c["centers"][c["row"][fid]]


def camera_rotation(c: dict, fid: int):
    return c["rotations"][c["row"][fid]]


def scene_depth(c: dict) -> float:
    vals = []
    for fid in c["ordered_ids"]:
        i = c["row"][fid]
        good = (
            c["mask"][i]
            & np.isfinite(c["points"][i]).all(axis=1)
            & (c["confidence"][i] > 0.1 * c["median_conf"][i])
        )
        if good.sum() >= 256:
            vals.append(
                np.median(
                    np.linalg.norm(
                        c["points"][i, good].astype(np.float64) - c["centers"][i],
                        axis=1,
                    )
                )
            )
    return float(np.median(vals)) if vals else float("nan")


def overlap_consistency(
    a: dict, b: dict, order: dict, D: float, ell: float, pair_seed: int
) -> dict:
    shared = shared_frame_order(a, b, order)
    out = {
        "shared": len(shared),
        "valid_geometry_frames": 0,
        "min_valid_points": 0,
        "min_valid_pairs": 0,
        "rotation_q90_deg": float("nan"),
        "translation_q90_norm": float("nan"),
        "point_q90_norm": float("nan"),
        "scale_q90": float("nan"),
    }
    if len(shared) < 12 or a["shape"] != b["shape"]:
        return out
    out["rotation_q90_deg"] = quantile(
        [so3_deg(camera_rotation(a, f), camera_rotation(b, f)) for f in shared], 0.90
    )
    out["translation_q90_norm"] = (
        quantile(
            [np.linalg.norm(camera_center(a, f) - camera_center(b, f)) for f in shared],
            0.90,
        )
        / ell
    )
    picks = np.linspace(0, len(shared) - 1, 6).round().astype(int)
    pointq, scaleq, pointcounts, paircounts = [], [], [], []
    for fid in [shared[int(i)] for i in picks]:
        ia, ib = a["row"][fid], b["row"][fid]
        ca, cb = a["confidence"][ia], b["confidence"][ib]
        threshold = 0.1 * min(float(a["median_conf"][ia]), float(b["median_conf"][ib]))
        good = (
            a["mask"][ia]
            & b["mask"][ib]
            & np.isfinite(a["points"][ia]).all(axis=1)
            & np.isfinite(b["points"][ib]).all(axis=1)
            & (ca > threshold)
            & (cb > threshold)
        )
        ids = np.flatnonzero(good)
        if len(ids) < 256:
            continue
        pa = a["points"][ia, ids].astype(np.float64)
        pb = b["points"][ib, ids].astype(np.float64)
        pointcounts.append(len(ids))
        pointq.append(quantile(np.linalg.norm(pa - pb, axis=1), 0.90) / D)
        rng = np.random.default_rng(pair_seed + int(fid))
        ix = rng.integers(0, len(ids), 2048)
        jx = rng.integers(0, len(ids), 2048)
        neq = ix != jx
        da = np.linalg.norm(pa[ix] - pa[jx], axis=1)
        db = np.linalg.norm(pb[ix] - pb[jx], axis=1)
        keep = neq & (da > 0.02 * D) & (db > 0.02 * D)
        goodpairs = np.flatnonzero(keep)[:512]
        paircounts.append(len(goodpairs))
        if len(goodpairs) >= 64:
            scaleq.append(quantile(np.abs(np.log(da[goodpairs] / db[goodpairs])), 0.90))
    out["valid_geometry_frames"] = min(len(pointq), len(scaleq))
    out["min_valid_points"] = min(pointcounts) if pointcounts else 0
    out["min_valid_pairs"] = min(paircounts) if paircounts else 0
    if len(pointq) >= 4 and len(scaleq) >= 4:
        out["point_q90_norm"] = quantile(pointq, 0.90)
        out["scale_q90"] = quantile(scaleq, 0.90)
    return out


def cross_window_consistency(
    b: dict, c: dict, d: dict, order: dict, ell: float
) -> dict:
    bo = b["ordered_ids"]
    do = d["ordered_ids"]
    spans = []
    if not bo or not do:
        return {
            "cross_spans_valid": 0,
            "cross_span_1_valid": False,
            "XR": float("nan"),
            "XT": float("nan"),
            "spans": spans,
        }
    for h in (1, 2, 4, 8):
        if len(bo) < h or len(do) < h:
            continue
        u, v = bo[-h], do[h - 1]
        if (
            u not in c["row"]
            or v not in c["row"]
            or order.get(v, -1) <= order.get(u, -1)
        ):
            continue
        n = order[v] - order[u]
        RB, RD, RC_u, RC_v = (
            camera_rotation(b, u),
            camera_rotation(d, v),
            camera_rotation(c, u),
            camera_rotation(c, v),
        )
        dR_BD = RB.T @ RD
        dR_C = RC_u.T @ RC_v
        dt_BD = RB.T @ (camera_center(d, v) - camera_center(b, u))
        dt_C = RC_u.T @ (camera_center(c, v) - camera_center(c, u))
        spans.append(
            {
                "h": h,
                "u": u,
                "v": v,
                "n_input_steps": n,
                "rotation_deg": so3_deg(dR_BD, dR_C),
                "translation_norm": float(np.linalg.norm(dt_BD - dt_C) / (n * ell)),
            }
        )
    valid = len(spans) >= 3 and any(x["h"] == 1 for x in spans)
    return {
        "cross_spans_valid": len(spans),
        "cross_span_1_valid": any(x["h"] == 1 for x in spans),
        "XR": quantile([x["rotation_deg"] for x in spans], 0.75)
        if valid
        else float("nan"),
        "XT": quantile([x["translation_norm"] for x in spans], 0.75)
        if valid
        else float("nan"),
        "spans": spans,
    }


def compute_triplet_features(s, cache, entries, chunk_transforms, image_count):
    window = deque(maxlen=3)
    order = {}
    rows = []
    total = max(0, len(entries) - 2)
    for index, entry in enumerate(entries):
        chunk = load_chunk_geometry(cache, entry, chunk_transforms[index])
        for fid in chunk["ordered_ids"]:
            order.setdefault(fid, len(order))
        window.append(chunk)
        if len(window) < 3:
            continue
        i = index - 2
        b, c, d = window
        Dc = scene_depth(c)
        steps = [
            np.linalg.norm(camera_center(c, v) - camera_center(c, u))
            for u, v in zip(c["ordered_ids"][:-1], c["ordered_ids"][1:])
        ]
        ell = (
            max(float(np.median(steps)), 0.001 * Dc)
            if np.isfinite(Dc) and Dc > 0
            else float("nan")
        )
        reasons = []
        if not np.isfinite(Dc) or Dc <= 0 or not np.isfinite(ell) or ell <= 0:
            reasons.append("INVALID_LENGTH_DENOMINATOR")
            bc = cd = {
                "shared": 0,
                "valid_geometry_frames": 0,
                "min_valid_points": 0,
                "min_valid_pairs": 0,
            }
            cross = {
                "cross_spans_valid": 0,
                "cross_span_1_valid": False,
                "XR": float("nan"),
                "XT": float("nan"),
                "spans": [],
            }
        else:
            bc = overlap_consistency(b, c, order, Dc, ell, int(s) * 1000000 + i * 2000)
            cd = overlap_consistency(
                c, d, order, Dc, ell, int(s) * 1000000 + i * 2000 + 1000
            )
            cross = cross_window_consistency(b, c, d, order, ell)
        if bc["shared"] < 12 or cd["shared"] < 12:
            reasons.append("INSUFFICIENT_SHARED_POSE_FRAMES")
        if bc["valid_geometry_frames"] < 4 or cd["valid_geometry_frames"] < 4:
            reasons.append("INSUFFICIENT_VALID_GEOMETRY_FRAMES")
        if cross["cross_spans_valid"] < 3 or not cross["cross_span_1_valid"]:
            reasons.append("INSUFFICIENT_CROSS_SPANS")
        vals = {}
        if not reasons:
            vals = {
                "OR": max(bc["rotation_q90_deg"], cd["rotation_q90_deg"]),
                "OT": max(bc["translation_q90_norm"], cd["translation_q90_norm"]),
                "OP": max(bc["point_q90_norm"], cd["point_q90_norm"]),
                "OS": max(bc["scale_q90"], cd["scale_q90"]),
                "XR": cross["XR"],
                "XT": cross["XT"],
            }
            if not all(np.isfinite(x) and x >= 0 for x in vals.values()):
                reasons.append("NONFINITE_FEATURE")
        row = {
            "sequence": s,
            "triple_id": i,
            "B": i,
            "C": i + 1,
            "D": i + 2,
            "D_C": Dc,
            "ell_C": ell,
            "shared_BC": bc["shared"],
            "shared_CD": cd["shared"],
            "geometry_frames_BC": bc["valid_geometry_frames"],
            "geometry_frames_CD": cd["valid_geometry_frames"],
            "min_points_BC": bc["min_valid_points"],
            "min_points_CD": cd["min_valid_points"],
            "min_pairs_BC": bc["min_valid_pairs"],
            "min_pairs_CD": cd["min_valid_pairs"],
            "cross_spans_valid": cross["cross_spans_valid"],
            "cross_span_1_valid": cross["cross_span_1_valid"],
            "cross_spans_json": json.dumps(cross["spans"], separators=(",", ":")),
            "valid": not reasons,
            "invalid_reasons": ";".join(reasons),
        }
        row.update({k: vals.get(k, float("nan")) for k in FEATURES})
        rows.append(row)
        if (i + 1) % 25 == 0 or i + 1 == total:
            print(
                "LOOP_FEATURES",
                s,
                i + 1,
                "/",
                total,
                "valid",
                sum(x["valid"] for x in rows),
                flush=True,
            )
        del b, c, d
    if len(order) != int(image_count):
        raise RuntimeError(
            f"{s}: union of physical frames {len(order)} != manifest image_count"
        )
    return rows
