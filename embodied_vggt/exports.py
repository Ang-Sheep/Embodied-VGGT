"""Export colored geometry in the final reconstruction frame."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from .run_io import sha, write_json

from .settings import DEFAULT_POINTS, PRODUCTS


def supported_pixels(xyz, depth, confidence, mask):
    valid = mask & np.isfinite(xyz).all(axis=-1) & np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
    if not valid.any():
        return np.empty(0, dtype=np.intp)
    cutoff = np.percentile(confidence[valid], 15)
    valid &= confidence >= cutoff
    neighbors = np.zeros(depth.shape, dtype=np.uint8)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        agree = valid[a] & valid[b] & (np.abs(depth[a] - depth[b]) <= 0.08 * np.minimum(depth[a], depth[b]))
        neighbors[a] += agree
        neighbors[b] += agree
    return np.flatnonzero(valid & (neighbors >= 2))


def sample(ids, index, count, limit, frame):
    budget = (index + 1) * limit // count - index * limit // count
    if len(ids) <= budget:
        return ids
    return np.random.default_rng(frame).choice(ids, budget, replace=False)


def filtered_cloud(parts):
    if not parts:
        raise ValueError("No valid colored points in the requested cloud")
    points = np.concatenate([p for p, _ in parts])
    colors = np.concatenate([c for _, c in parts])
    if len(points) < 8:
        return points, colors
    tree = cKDTree(points)
    distances = np.empty(len(points), dtype=np.float64)
    for first in range(0, len(points), 32768):
        sl = slice(first, first + 32768)
        distances[sl] = tree.query(points[sl], k=[8], workers=2)[0][:, 0]
    median = np.median(distances)
    cutoff = max(4 * median, median + 6 * 1.4826 * np.median(np.abs(distances - median)))
    keep = distances <= cutoff
    return points[keep], colors[keep]


def write_ply(path, points, rgb):
    dtype = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        for start in range(0, len(points), 65536):
            rows = slice(start, start + 65536)
            data = np.empty(len(points[rows]), dtype=dtype)
            data["xyz"], data["rgb"] = points[rows], rgb[rows]
            data.tofile(stream)


def export_reconstruction(run, products, max_points=DEFAULT_POINTS, *, destination=None):
    from chunk_reconstruction.utils.image_utils import preprocess_image_path
    from chunk_reconstruction.utils.pgo.backend_cache import BackendCache

    run = Path(run)
    if not products or not set(products).issubset(PRODUCTS) or max_points < 1:
        raise ValueError("Select an export product and a positive point budget")
    state = json.loads((run / "run_manifest.json").read_text())
    if state["status"] != "INFERENCE_COMPLETE":
        raise ValueError("A completed reconstruction is required")
    cache = BackendCache(run / "decoded_cache")
    if sha(cache.root / "manifest.json") != state["cache_manifest_sha256"]:
        raise ValueError("Decoded cache does not match the completed trajectory")
    for filename in ("chunk_nodes.npz", "prediction_kitti.txt"):
        if sha(run / filename) != state["output_hashes"][filename]:
            raise ValueError(f"Output differs from the completed reconstruction: {filename}")
    with np.load(run / "chunk_nodes.npz", allow_pickle=False) as archive:
        nodes = archive["nodes"]
    frames = json.loads((run / "input_images.json").read_text())
    owners = json.loads((run / "frame_ownership.json").read_text())
    entries = cache.normal_entries
    if nodes.shape != (len(entries), 4, 4) or not np.isfinite(nodes).all():
        raise ValueError("Invalid chunk-to-world transforms")
    if len(owners) != len(frames) or frames != cache.manifest["input_images"]:
        raise ValueError("Camera, image and chunk records disagree")
    destination = Path(destination or run / "exports")
    if destination.exists():
        raise FileExistsError(f"Choose a new export directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    global_needed = bool({"cloud", "overview"}.intersection(products))
    global_parts = []
    checked = set()
    cameras = {}
    report = {"coordinate_frame": "final reconstruction", "max_points": max_points,
              "confidence_percentile": 15, "adjacent_depth_tolerance": 0.08,
              "required_pixel_neighbors": 2, "spatial_neighbor_rank_including_self": 8,
              "spatial_rule": "distance <= max(4 * median, median + 6 * 1.4826 * MAD)",
              "chunk_points": {}, "chunk_samples_before_spatial_filter": {}}
    with TemporaryDirectory(dir=destination.parent, prefix=".cloud-") as tmp:
        stage = Path(tmp) / "exports"
        stage.mkdir()
        if "chunks" in products:
            (stage / "chunks").mkdir()
        for idx, entry in enumerate(entries):
            block_path = cache.file_path(entry["file"])
            if sha(block_path) != entry["sha256"]:
                raise ValueError(f"Changed decoded block: {block_path.name}")
            with np.load(block_path, allow_pickle=False) as block:
                h, w = map(int, block["image_shape"])
                ids = block["frame_ids"]
                xyz = block["xyz"].reshape(len(ids), h, w, 3)
                depth = block["dpt"].reshape(len(ids), h, w)
                confidence = block["confidence"].reshape(len(ids), h, w)
                mask = block["mask"].reshape(len(ids), h, w)
                intrinsics = block["intrinsics"]
            chunk_parts = []
            for row, frame_id in enumerate(ids):
                fid = int(frame_id)
                owner = owners[str(fid)] == [idx, row]
                if owner:
                    cameras[fid] = (intrinsics[row], h, w)
                if "chunks" not in products and not (global_needed and owner):
                    continue
                pixels = supported_pixels(xyz[row], depth[row], confidence[row], mask[row].astype(bool, copy=False))
                if not len(pixels):
                    continue
                record = frames[fid]
                if fid not in checked:
                    if sha(Path(record["file"])) != record["sha256"]:
                        raise ValueError(f"RGB frame changed since inference: {fid}")
                    checked.add(fid)
                rgb = preprocess_image_path(record["file"], cache.manifest["preprocessing"], h, w).rgb.numpy()
                def collect(selected, parts):
                    if len(selected):
                        selected_xyz = xyz[row].reshape(-1, 3)[selected]
                        world = selected_xyz @ nodes[idx, :3, :3].T + nodes[idx, :3, 3]
                        colors = np.rint(rgb[selected].clip(0, 1) * 255).astype(np.uint8)
                        parts.append((world.astype(np.float32), colors))
                if "chunks" in products:
                    collect(sample(pixels, row, len(ids), max_points, fid), chunk_parts)
                if global_needed and owner:
                    collect(sample(pixels, fid, len(frames), max_points, fid), global_parts)
            if "chunks" in products:
                report["chunk_samples_before_spatial_filter"][str(idx)] = sum(len(p) for p, _ in chunk_parts)
                pts, colors = filtered_cloud(chunk_parts)
                write_ply(stage / "chunks" / f"chunk_{idx:03d}.ply", pts, colors)
                report["chunk_points"][str(idx)] = len(pts)
            del xyz, depth, confidence, mask, chunk_parts
        if global_needed:
            report["global_samples_before_spatial_filter"] = sum(len(p) for p, _ in global_parts)
            points, colors = filtered_cloud(global_parts)
            global_parts.clear()
            report["global_points"] = len(points)
            if "cloud" in products:
                write_ply(stage / "reconstruction.ply", points, colors)
            if "overview" in products:
                from .overview import draw_overview
                poses = np.loadtxt(run / "prediction_kitti.txt", ndmin=2).reshape(-1, 3, 4)
                draw_overview(stage / "overview.png", points, colors, poses, cameras)
        write_json(stage / "export.json", report)
        os.rename(stage, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing the finished trajectory")
    parser.add_argument("--output", required=True, type=Path, help="New export directory")
    parser.add_argument("--export", nargs="+", required=True, choices=PRODUCTS)
    args = parser.parse_args()
    print(export_reconstruction(args.run.expanduser(), args.export, destination=args.output.expanduser()))


if __name__ == "__main__":
    main()
