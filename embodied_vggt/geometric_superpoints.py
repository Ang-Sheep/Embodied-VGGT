"""Shared RGB and geometry partition for overlapping point maps."""

from __future__ import annotations
import numpy as np
from numba import njit


def _centers(labels, rgb, geom, valid, yy, xx):
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    boundaries = np.searchsorted(flat[order], np.arange(int(flat.max()) + 2))
    rgb = rgb.reshape(-1, 3)
    geom = geom.reshape(-1, 4)
    valid, yy, xx = valid.ravel(), yy.ravel(), xx.ravel()
    centers = []
    for first, end in zip(boundaries, boundaries[1:]):
        pixels = order[first:end]
        if not pixels.size:
            centers.append(None)
            continue
        supported = pixels[valid[pixels]]
        centers.append([
            rgb[pixels].mean(axis=0), float(yy[pixels].mean()), float(xx[pixels].mean()),
            geom[supported].mean(axis=0) if supported.size else np.zeros(4, np.float32),
        ])
    return centers


@njit(cache=True, nogil=True)
def _assign_windows(color, geometry, colors, features, centers, ry, rx, spatial_weight,
                    labels, distances):
    height, width = labels.shape
    for group in range(len(centers)):
        cy, cx = centers[group]
        top, left = round(cy), round(cx)
        for y in range(max(0, top - ry), min(height, top + ry + 1)):
            dy = np.float32(y) - cy
            for x in range(max(0, left - rx), min(width, left + rx + 1)):
                c0 = color[0, y, x] - colors[group, 0]
                c1 = color[1, y, x] - colors[group, 1]
                c2 = color[2, y, x] - colors[group, 2]
                rgb_distance = c0*c0 + c1*c1 + c2*c2
                g0 = geometry[0, y, x] - features[group, 0]
                g1 = geometry[1, y, x] - features[group, 1]
                g2 = geometry[2, y, x] - features[group, 2]
                g3 = geometry[3, y, x] - features[group, 3]
                geometric_distance = g0*g0 + g1*g1 + g2*g2 + g3*g3
                dx = np.float32(x) - cx
                distance = rgb_distance + np.float32(0.10) * geometric_distance
                distance += (dy*dy + dx*dx) * spatial_weight
                if distance < distances[y, x]:
                    distances[y, x] = distance
                    labels[y, x] = group


def shared_superpoints(
    rgb, geom_xyz, valid, nrows=154, ncols=518, grid=(8, 8), iterations=5
):
    """Return one per-physical-frame segmentation shared by both pointmaps.

    XYZ is already expressed in each observation's physical camera frame. The
    input geometry is a symmetric summary of both chunks, not a comparison of
    their unaligned chunk-local coordinates.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    geom_xyz = np.asarray(geom_xyz, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(geom_xyz).all(2)
    if (
        rgb.shape != (nrows, ncols, 3)
        or geom_xyz.shape != (nrows, ncols, 3)
        or valid.shape != (nrows, ncols)
    ):
        raise ValueError("RGB/geometry/mask raster dimensions differ")
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0).clip(0, 1)
    # Geometry features: normalized depth and camera-frame surface normal.
    depth = geom_xyz[:, :, 2].copy()
    depth[~valid] = np.nan
    dscale = float(np.nanmedian(np.abs(depth))) if valid.any() else 1.0
    dscale = max(dscale, 1e-4)
    dnorm = np.nan_to_num(depth / dscale, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )
    safe = np.where(valid[:, :, None], geom_xyz, 0.0)
    gy = np.gradient(safe, axis=0)
    gx = np.gradient(safe, axis=1)
    normal = np.cross(gx, gy)
    nn = np.linalg.norm(normal, axis=2, keepdims=True)
    normal = np.divide(
        normal, np.maximum(nn, 1e-8), out=np.zeros_like(normal), where=nn > 1e-8
    )
    features = np.concatenate([dnorm[:, :, None], normal.astype(np.float32)], axis=2)
    yy, xx = np.mgrid[0:nrows, 0:ncols].astype(np.float32)
    gr, gc = grid
    sy = nrows / gr
    sx = ncols / gc
    step = max((sy + sx) / 2.0, 1.0)
    centers = []
    for iy in range(gr):
        for ix in range(gc):
            y = min(int((iy + 0.5) * sy), nrows - 1)
            x = min(int((ix + 0.5) * sx), ncols - 1)
            centers.append(
                [rgb[y, x].copy(), float(y), float(x), features[y, x].copy()]
            )
    labels = np.full((nrows, ncols), -1, dtype=np.int32)
    distances = np.full((nrows, ncols), np.inf, dtype=np.float32)
    # Standard local-window SLIC assignment. Fixed iteration count makes it deterministic.
    radius_y = max(2, int(np.ceil(2 * sy)))
    radius_x = max(2, int(np.ceil(2 * sx)))
    color_planes = np.ascontiguousarray(np.moveaxis(rgb, -1, 0))
    geometry_planes = np.ascontiguousarray(np.moveaxis(features, -1, 0))
    for iteration in range(iterations):
        labels.fill(-1)
        distances.fill(np.inf)
        _assign_windows(
            color_planes, geometry_planes,
            np.asarray([c[0] for c in centers], dtype=np.float32),
            np.asarray([c[3] for c in centers], dtype=np.float32),
            np.asarray([[c[1], c[2]] for c in centers], dtype=np.float32),
            radius_y, radius_x, np.float32((0.65 / step) ** 2), labels, distances,
        )
        # Empty/unreached pixels are assigned to nearest seed deterministically.
        miss = labels < 0
        if miss.any():
            my, mx = np.where(miss)
            seeds = np.asarray([[c[1], c[2]] for c in centers])
            for y, x in zip(my, mx):
                labels[y, x] = int(
                    np.argmin((seeds[:, 0] - y) ** 2 + (seeds[:, 1] - x) ** 2)
                )
        if iteration + 1 < iterations:
            for k, center in enumerate(_centers(labels, rgb, features, valid, yy, xx)):
                if center is not None:
                    centers[k] = center
    return labels
