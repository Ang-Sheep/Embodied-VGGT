"""Align decoded chunks and assemble the global reconstruction."""

from __future__ import annotations


import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from datetime import datetime, timezone

import numpy as np

from .pose_io import to_kitti_rigid
from embodied_vggt.run_io import sha, write_json


def postprocess(args, files, cache, state):
    """Validate decoded chunks, construct geometry edges, and assemble the trajectory."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        _postprocess(args, files, cache, state)


def _postprocess(args, files, cache, state):
    from chunk_reconstruction.utils.image_utils import preprocess_image_path
    from .cache import open_cache
    from .reconstruction import (
        load_block,
        assign_frame_owners,
        assemble_camera_poses,
        height_prior,
        fit_overlap_translation,
    )
    from .correspondences import select_overlap_correspondences
    from .visual_alignment import fit_overlap_similarity
    from .superpoint_alignment import estimate_ground_band, align_adjacent_chunks
    from .cross_loop import (
        optimize_loop_graph,
        rank_triplet_candidates,
        compose_adjacent_transforms,
    )
    from .loop_features import compute_triplet_features

    seq = args.sequence
    out = args.output
    decoded, graph, metadata = open_cache(args, files, cache)
    m = decoded.manifest
    entries = decoded.normal_entries
    graph_path = decoded.file_path(m["graph_file"])
    state["checkpoint_sha256"] = m["checkpoint_sha256"]
    state["loop_checkpoint_sha256"] = m.get("loop_checkpoint_sha256")
    state["preprocessing"] = m["preprocessing"]
    native = list(
        zip(
            graph["adjacent_scales"],
            graph["adjacent_rotations"],
            graph["adjacent_translations"],
        )
    )
    loops = [
        (int(i), int(j), (float(s), R, t))
        for i, j, s, R, t in zip(
            graph["loop_source_nodes"],
            graph["loop_target_nodes"],
            graph["loop_scales"],
            graph["loop_rotations"],
            graph["loop_translations"],
        )
    ]
    owners = assign_frame_owners(entries, metadata, len(files))
    write_json(
        out / "frame_ownership.json", {str(f): list(v) for f, v in owners.items()}
    )

    def read_rgb(_seq, fid, H, W):
        frame = preprocess_image_path(str(files[int(fid)]), m["preprocessing"], H, W)
        return frame.rgb.numpy().reshape(H, W, 3)

    n_pairs = len(entries) - 1
    workers = min(max(1, int(getattr(args, "alignment_workers", 4))), max(1, n_pairs))
    load_lock = Lock()

    @lru_cache(maxsize=workers + 1)
    def load_with_height(index):
        block = load_block(cache, entries[index])
        prior = height_prior(block)
        band = estimate_ground_band(block, prior) if prior["valid"] else None
        return block, prior, band

    def bundle(index):
        with load_lock:
            return load_with_height(index)

    def align_pair(j):
        left, hp, bt = bundle(j)
        right, hc, bs = bundle(j + 1)
        frames = select_overlap_correspondences(left, right, share_dense=True)
        if len(frames) < 3:
            raise ValueError(
                f"chunks {j} and {j + 1}: adjacent alignment requires at least "
                f"three shared frames, found {len(frames)}"
            )
        visual_s, R, visual_t = fit_overlap_similarity(frames)
        diag = {"edge": j, "source": j + 1, "target": j, "visual_scale": visual_s}
        if hp["valid"] and hc["valid"] and hc["H_chunk"] > 0:
            s = float(hp["H_chunk"]) / float(hc["H_chunk"])
            robust, _ = fit_overlap_translation(frames, s, R)
            if bt["valid"] and bs["valid"]:
                estimate = align_adjacent_chunks(
                    seq, j, left, right, hc, hp, bs, bt, frames, s, R, robust, read_rgb
                )
                t = np.asarray(estimate["translation"], dtype=np.float32)
                diag.update(
                    fallback=estimate["fallback"], reason=estimate["fallback_reason"]
                )
            else:
                s, R, t = native[j]
                diag.update(
                    fallback=True,
                    reason="GROUND_BAND_UNAVAILABLE_VISUAL_FALLBACK",
                )
        else:
            s, R, t = native[j]
            diag.update(fallback=True, reason="GROUND_HEIGHT_INVALID_VISUAL_FALLBACK")
        s = float(s)
        R = np.asarray(R, np.float32)
        t = np.asarray(t, np.float32)
        if s <= 0 or not np.isfinite(np.r_[s, R.ravel(), t]).all():
            raise ValueError("invalid ground-aware alignment transform")
        return (s, R, t), diag, hc

    edges, diags = [], []
    heights = [bundle(0)[1]]
    edge_dir = out / "adjacent"
    edge_dir.mkdir()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first in range(0, n_pairs, workers):
            indices = range(first, min(first + workers, n_pairs))
            for j, (edge, diag, hc) in zip(indices, pool.map(align_pair, indices)):
                s, R, t = edge
                edges.append(edge)
                diags.append(diag)
                heights.append(hc)
                np.savez_compressed(edge_dir / f"{j:04d}.npz", s=s, R=R, t=t)
                write_json(
                    out / "geometry_progress.json",
                    {"completed_edges": j + 1, "total_edges": n_pairs},
                )
                print(f"SUPERPOINT_ALIGNMENT {seq} {j + 1}/{n_pairs}", flush=True)
    load_with_height.cache_clear()
    write_json(out / "ground_heights.json", heights)
    write_json(out / "translation_diagnostics.json", diags)
    if loops:
        initial = compose_adjacent_transforms(edges)
        scores = compute_triplet_features(seq, cache, entries, initial, len(files))
        write_json(out / "triplet_features.json", scores)
        selection = rank_triplet_candidates(scores, len(entries))
        selection_source = "CURRENT_FEATURES_OS_XT"
    else:
        selection = {
            "M": max(len(entries) - 2, 0),
            "K_pool": 0,
            "candidate_decisions": {},
        }
        selection_source = "NO_LOOP_NO_SELECTION_REQUIRED"
    write_json(out / "loop_selection.json", selection)
    result = optimize_loop_graph(
        edges,
        loops,
        selection,
        lambda nodes: assemble_camera_poses(nodes, metadata, owners, len(files)),
    )
    poses = result.trajectory_c2w
    np.savez_compressed(out / "chunk_nodes.npz", nodes=result.nodes_c2w)
    np.savetxt(out / "prediction_c2w.txt", poses.reshape(-1, 16), fmt="%.17g")
    np.savetxt(out / "prediction_kitti.txt", to_kitti_rigid(poses), fmt="%.12g")
    write_json(out / "pgo_history.json", result.optimizer_history)
    state.update(
        status="INFERENCE_COMPLETE",
        ended_utc=datetime.now(timezone.utc).isoformat(),
        original_loops=len(loops),
        adjacent_edges=len(edges),
        selection_source=selection_source,
        loop_status=result.status,
        loop_diagnostics=result.diagnostics,
        cache_manifest_sha256=sha(cache / "manifest.json"),
        graph_sha256=sha(graph_path),
        output_hashes={
            f.name: sha(f)
            for f in [
                out / "prediction_c2w.txt",
                out / "prediction_kitti.txt",
                out / "chunk_nodes.npz",
            ]
        },
    )
    write_json(out / "run_manifest.json", state)
    print(
        json.dumps(
            {"status": state["status"], "trajectory": str(out / "prediction_kitti.txt")}
        ),
        flush=True,
    )
