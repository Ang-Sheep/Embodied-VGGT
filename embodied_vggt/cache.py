"""Validate decoded geometry before trajectory assembly."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from embodied_vggt.run_io import checkpoint_sha, image_records
from chunk_reconstruction.utils.pgo.backend_cache import BackendCache


def open_cache(args, files, root):
    from chunk_reconstruction.engine.config import load_config
    from chunk_reconstruction.engine.path import resolve_release_path
    from chunk_reconstruction.models.chunk_predictor import extract_dataset_cfg, extract_sampler_cfg

    cache = BackendCache(str(root), verify_hashes=True)
    manifest = cache.manifest
    try:
        cached_sequence = int(str(manifest["sequence"]))
    except (KeyError, ValueError) as exc:
        raise ValueError("Cache manifest needs an integer sequence ID") from exc
    if cached_sequence != int(args.sequence):
        raise ValueError(
            f"Cache belongs to sequence {cached_sequence}, but --sequence is {args.sequence}"
        )
    settings = {
        "block_size": args.chunk_size,
        "overlap_size": args.overlap_size,
        "loop_size": args.loop_size,
        "use_loop": not args.no_loop,
        "use_xyz_align": 0,
        "alignment": "sim3_wet",
        "image_count": len(files),
    }
    for key, expected in settings.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Cache {key} differs from requested setting {expected!r}")
    if manifest.get("precision", "fp32") != args.precision:
        raise ValueError("Cache precision differs from the requested inference precision")
    if manifest.get("refinement_profile") != "default":
        raise ValueError("Decoded cache is incompatible with the current inference configuration")
    if Path(manifest["input_path"]).resolve() != args.images:
        raise ValueError("Cache input directory differs from --images")
    if manifest.get("input_images") != image_records(files):
        raise ValueError("Cache image contents or frame order differ from input")
    if (
        not isinstance(manifest.get("preprocessing"), dict)
        or not manifest["preprocessing"]
    ):
        raise ValueError("Cache has no image preprocessing settings")
    config = load_config(resolve_release_path("configs/embodied.yaml"))
    if manifest["preprocessing"] != extract_dataset_cfg(config):
        raise ValueError("Cache preprocessing differs from the active configuration")
    if manifest.get("sampler_config") != extract_sampler_cfg(config):
        raise ValueError("Cache model settings differ from the active configuration")
    for path, key in (
        (args.checkpoint, "checkpoint_sha256"),
        (args.loop_checkpoint, "loop_checkpoint_sha256"),
    ):
        if key == "loop_checkpoint_sha256" and args.no_loop:
            continue
        digest = manifest.get(key)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Cache has no valid {key}")
        if path.is_file() and checkpoint_sha(path) != digest:
            raise ValueError(f"Checkpoint differs from cached inference: {path}")

    entries = cache.normal_entries
    if not entries or [int(e["index"]) for e in entries] != list(range(len(entries))):
        raise ValueError("Cache must start with consecutive non-loop chunks")
    if manifest.get("normal_blocks") != len(entries):
        raise ValueError("Cache normal-block count differs from manifest")
    graph = cache.load_graph()
    if args.no_loop and graph["loop_scales"].size:
        raise ValueError("--no-loop conflicts with cached loop graph")
    metadata = []
    for entry in entries:
        with np.load(cache.file_path(entry["file"]), allow_pickle=False) as payload:
            block = {
                key: payload[key]
                for key in (
                    "frame_ids",
                    "orig_frame_ids",
                    "local_c2w",
                    "intrinsics",
                    "overlap_size",
                    "image_shape",
                )
            }
        ids, original_ids = block["frame_ids"], block["orig_frame_ids"]
        n = len(ids)
        if (
            ids.shape != (n,)
            or original_ids.shape != (n,)
            or not np.issubdtype(ids.dtype, np.integer)
            or not np.issubdtype(original_ids.dtype, np.integer)
            or len(np.unique(ids)) != n
            or not np.array_equal(np.sort(ids), np.sort(original_ids))
            or np.any((ids < 0) | (ids >= len(files)))
        ):
            raise ValueError(f"Invalid frame IDs in {entry['file']}")
        poses, intrinsics = block["local_c2w"], block["intrinsics"]
        if (
            n == 0
            or poses.shape != (n, 4, 4)
            or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        ):
            raise ValueError(f"Invalid camera poses in {entry['file']}")
        if intrinsics.shape != (n, 3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError(f"Invalid camera intrinsics in {entry['file']}")
        if (
            block["overlap_size"].shape != ()
            or int(block["overlap_size"]) != args.overlap_size
        ):
            raise ValueError(f"Invalid overlap size in {entry['file']}")
        if block["image_shape"].shape != (2,) or np.any(block["image_shape"] <= 0):
            raise ValueError(f"Invalid image dimensions in {entry['file']}")
        metadata.append(block)
    return cache, graph, metadata
