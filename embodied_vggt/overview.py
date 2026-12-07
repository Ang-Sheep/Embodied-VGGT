"""Orthographic overview of a reconstruction and its predicted cameras."""

import numpy as np
from PIL import Image, ImageDraw


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def draw_overview(path, xyz, colors, poses, cameras):
    centers = poses[:, :, 3]
    mean_up = -poses[:, :, 1].mean(axis=0)
    up = unit(mean_up if np.linalg.norm(mean_up) > 1e-5 else -poses[0, :, 1])
    flat = centers - centers.mean(axis=0)
    flat -= (flat @ up)[:, None] * up
    if np.linalg.norm(flat) > 1e-7:
        along = np.linalg.svd(flat, full_matrices=False)[2][0]
    else:
        along = poses[0, :, 0]
    along = unit(along - np.dot(along, up) * up)
    if np.dot(along, poses[0, :, 0]) < 0:
        along = -along
    across = unit(np.cross(up, along))
    normal = unit(up + 0.7 * across - 0.20 * along)
    right = unit(along - normal * np.dot(normal, along))
    vertical = unit(np.cross(normal, right))
    if np.dot(vertical, up) < 0:
        vertical = -vertical
    axes = np.column_stack((right, -vertical))
    uv, track = xyz @ axes, centers @ axes
    low, high = np.percentile(uv, [0.5, 99.5], axis=0)
    low, high = np.minimum(low, track.min(axis=0)), np.maximum(high, track.max(axis=0))
    width, height = 1920, 1280
    scale = min((width - 150) / max(high[0] - low[0], 1e-6),
                (height - 130) / max(high[1] - low[1], 1e-6))
    center = (low + high) / 2
    def screen(u):
        return (u - center) * scale + [width / 2, height / 2]
    pixels = np.rint(screen(uv)).astype(np.int64)
    order = np.argsort(xyz @ normal, kind="stable")
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    # A two-pixel splat improves visibility on a white background.
    x, y = pixels[order].T
    keep = (x >= 0) & (y >= 0) & (x < width - 1) & (y < height - 1)
    x, y, order = x[keep], y[keep], order[keep]
    # Select the frontmost sample for each raster pixel, including splat overlaps.
    zbuf = np.full((height, width), -1, dtype=np.int32)
    rank = np.arange(len(order), dtype=np.int32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        np.maximum.at(zbuf, (y + dy, x + dx), rank)
    used = zbuf >= 0
    image[used] = colors[order[zbuf[used]]]
    canvas = Image.fromarray(image)
    pen = ImageDraw.Draw(canvas)
    path_pixels = [tuple(p) for p in screen(track)]
    if len(path_pixels) > 1:
        pen.line(path_pixels, fill=(185, 51, 53), width=3)
    length = 15 / scale
    for fid in np.linspace(0, len(poses)-1, min(7, len(poses)), dtype=int):
        K, h, w = cameras[int(fid)]
        corners = np.array([[0, 0, 1], [w-1, 0, 1], [w-1, h-1, 1], [0, h-1, 1]], dtype=float)
        rays = np.linalg.solve(K, corners.T).T
        world = centers[fid] + length * (rays @ poses[fid, :, :3].T)
        ring = [tuple(p) for p in screen(world @ axes)]
        pen.line(ring + [ring[0]], fill=(58, 63, 66), width=2)
        for p in ring:
            pen.line([path_pixels[fid], p], fill=(58, 63, 66), width=1)
    canvas.save(path)
