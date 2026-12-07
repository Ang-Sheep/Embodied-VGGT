"""Robust overlap translation using radial Huber weights."""

from __future__ import annotations
import numpy as np


def huber_location(points, weights=None, c=1.345, max_iter=100):
    p = np.asarray(points, dtype=np.float64)
    ok = np.isfinite(p).all(1)
    if not ok.all():
        p = p[ok]
    if not len(p):
        return None, False
    w = (
        np.ones(len(p))
        if weights is None
        else np.asarray(weights, dtype=np.float64)[slice(None) if ok.all() else ok]
    )
    keep = np.isfinite(w) & (w > 0)
    if not keep.all():
        p = p[keep]
        w = w[keep]
    if not len(p):
        return None, False
    x = np.median(p, axis=0)
    for _ in range(max_iter):
        d = np.linalg.norm(p - x, axis=1)
        scale = max(float(np.median(d)) * 1.4826, 1e-9)
        rw = np.minimum(1.0, c * scale / np.maximum(d, 1e-12)) * w
        nxt = np.sum(p * rw[:, None], axis=0) / rw.sum()
        if np.linalg.norm(nxt - x) < 1e-10:
            return nxt, True
        x = nxt
    return x, False
