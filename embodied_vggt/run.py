"""Reconstruct an RGB sequence with MAGC, ground-aware alignment, and cross-loop optimization."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from datetime import datetime, timezone

from embodied_vggt.run_io import sha, write_json, images_in
from embodied_vggt.frontend import build_frontend_command
from embodied_vggt.pipeline import postprocess
from embodied_vggt.magc.settings import MAGC_CONSTRAINT_WEIGHT


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--images",
        required=True,
        type=Path,
        help="One ordered image folder",
    )
    p.add_argument("--output", required=True, type=Path, help="New run directory")
    p.add_argument(
        "--sequence",
        required=True,
        help="Nonnegative integer sequence ID used for deterministic sampling",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=ROOT / "data/checkpoints/scal3r.pt"
    )
    p.add_argument(
        "--loop-checkpoint",
        type=Path,
        default=ROOT / "data/checkpoints/dino_salad.ckpt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--state-dir", type=Path, help="Fast scratch disk for mutable neural states")
    p.add_argument("--alignment-workers", type=int, default=4,
                   help="Concurrent CPU chunk-alignment tasks")
    p.add_argument(
        "--no-loop",
        action="store_true",
        help="Disable loop detection for datasets without loop closures",
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Reuse a completed decoded cache; does not run the neural model",
    )
    p.add_argument("--chunk-size", type=int, required=True, help="Frames per chunk")
    p.add_argument(
        "--overlap-size", type=int, required=True, help="Frames shared between chunks"
    )
    p.add_argument(
        "--loop-size", type=int, required=True, help="Loop-closure window size"
    )
    args = p.parse_args()
    args.magc_constraint_weight = MAGC_CONSTRAINT_WEIGHT
    from scal3r.engine.path import get_config_root

    if args.alignment_workers < 1:
        p.error("--alignment-workers must be at least 1")
    if args.chunk_size < 2 or not 0 <= args.overlap_size < args.chunk_size:
        p.error(
            "chunk size must be at least 2 and overlap must be nonnegative and smaller than chunk size"
        )
    if args.loop_size < 2:
        p.error("loop size must be at least 2")
    seq = args.sequence
    try:
        sequence_id = int(seq)
    except ValueError:
        p.error("--sequence must be a nonnegative integer")
    if sequence_id < 0:
        p.error("--sequence must be a nonnegative integer")
    args.output = args.output.expanduser().resolve()
    args.images = args.images.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.loop_checkpoint = args.loop_checkpoint.expanduser().resolve()
    if args.cache:
        args.cache = args.cache.expanduser().resolve()
    files = images_in(args.images)
    if len(files) < 2:
        raise ValueError("at least two input images are required")
    if len(files) > args.chunk_size and args.overlap_size < 3:
        p.error("multi-chunk reconstruction requires at least three shared frames")
    if args.cache is None:
        checkpoints = [args.checkpoint]
        if not args.no_loop:
            checkpoints.append(args.loop_checkpoint)
        for checkpoint in checkpoints:
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
    elif not (args.cache / "manifest.json").is_file():
        raise FileNotFoundError(args.cache / "manifest.json")
    args.output.mkdir(parents=True, exist_ok=False)
    from scal3r.utils.pgo.backend_cache import image_records

    inputs = image_records(files)
    write_json(args.output / "input_images.json", inputs)
    state = {
        "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "sequence": seq,
        "frames": len(files),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap_size,
        "loop_size": args.loop_size,
        "selection_method": "OS_XT_TRIPLET_RANKING",
        "method": "Embodied-VGGT",
        "alignment_workers": args.alignment_workers,
        "source_hashes": {
            f"{name}/{f.relative_to(directory)}": sha(f)
            for name, directory in [
                ("embodied_vggt", ROOT / "embodied_vggt"),
                ("scal3r", ROOT / "scal3r"),
                ("configs", Path(get_config_root())),
            ]
            for f in sorted(directory.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts
        },
    }
    write_json(args.output / "run_manifest.json", state)
    try:
        cache = args.cache.resolve() if args.cache else args.output / "decoded_cache"
        if args.cache is None:
            state["checkpoint_sha256"] = sha(args.checkpoint)
            if not args.no_loop:
                state["loop_checkpoint_sha256"] = sha(args.loop_checkpoint)
            command = build_frontend_command(args, cache)
            state["frontend_command"] = command
            write_json(args.output / "run_manifest.json", state)
            with (args.output / "frontend.log").open("w") as log:
                subprocess.run(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
                )
        postprocess(args, files, cache, state)
    except BaseException as e:
        state.update(
            status="FAILED",
            error=repr(e),
            ended_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(args.output / "run_manifest.json", state)
        raise


if __name__ == "__main__":
    main()
