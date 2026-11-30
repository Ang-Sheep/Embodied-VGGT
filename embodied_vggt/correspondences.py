"""Load shared-pixel correspondences for adjacent chunks."""

from __future__ import annotations
import numpy as np
from .frame_matching import match_frame_rows


def select_overlap_correspondences(left, right, k=10000, *, share_dense=False):
    rows = match_frame_rows(left, right)
    h, w = map(int, left["image_shape"])
    out = []
    if tuple(map(int, right["image_shape"])) != (h, w):
        raise ValueError("paired chunks have different image shapes")
    for fid, li, ri in rows:
        xs = np.asarray(right["xyz"][ri], dtype=np.float32).reshape(-1, 3)
        xt = np.asarray(left["xyz"][li], dtype=np.float32).reshape(-1, 3)
        cs = np.asarray(right["confidence"][ri], dtype=np.float32).reshape(-1)
        ct = np.asarray(left["confidence"][li], dtype=np.float32).reshape(-1)
        ms = np.asarray(right["mask"][ri], dtype=bool).reshape(-1)
        mt = np.asarray(left["mask"][li], dtype=bool).reshape(-1)
        ds = np.asarray(right["dpt"][ri]).reshape(-1)
        dt = np.asarray(left["dpt"][li]).reshape(-1)
        if not all(len(z) == h * w for z in (xs, xt, cs, ct, ms, mt, ds, dt)):
            raise ValueError(
                f"physical frame {fid}: pointmap arrays do not match image dimensions"
            )
        valid = (
            ms
            & mt
            & np.isfinite(xs).all(1)
            & np.isfinite(xt).all(1)
            & np.isfinite(cs)
            & np.isfinite(ct)
            & np.isfinite(ds)
            & np.isfinite(dt)
            & (ds > 0)
            & (dt > 0)
            & (cs > 0)
            & (ct > 0)
        )
        pix = np.flatnonzero(valid)
        if len(pix) < k:
            raise RuntimeError(
                f"physical frame {fid}: overlap alignment requires {k} valid pixel "
                f"pairs, found {len(pix)}"
            )
        rows_valid = slice(None) if share_dense and len(pix) == len(valid) else pix
        score = np.minimum(cs[rows_valid], ct[rows_valid])
        keep = np.argpartition(score, -k)[-k:]
        chosen = pix[keep]
        # `keep` indexes the filtered valid arrays; `chosen` indexes the original image.
        out.append(
            {
                "fid": int(fid),
                "src_all": xs[rows_valid],
                "tgt_all": xt[rows_valid],
                "cs_all": cs[rows_valid],
                "ct_all": ct[rows_valid],
                "pixels": pix,
                "selected_source": xs[chosen],
                "selected_target": xt[chosen],
                "selected_source_confidence": cs[chosen],
                "selected_target_confidence": ct[chosen],
                "selected_pixels": chosen,
                "shape": (h, w),
            }
        )
    return out
