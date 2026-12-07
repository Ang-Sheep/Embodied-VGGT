"""Reconstruct an RGB sequence with MAGC, ground-aware alignment, and cross-loop optimization."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from datetime import datetime, timezone

from embodied_vggt.run_io import checkpoint_sha, image_records, images_in, sha, write_json
from embodied_vggt.settings import PRODUCTS, load_settings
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
    p.add_argument("--config", type=Path, required=True, help="Reconstruction settings")
    p.add_argument("--no-loop", action="store_true", help="Disable loop detection")
    p.add_argument("--export", nargs="*", choices=PRODUCTS, help="Geometry outputs")
    args = p.parse_args()
    load_settings(p, args)
    args.sequence = "0"
    args.device = "cuda:0"
    args.checkpoint = ROOT / "data/checkpoints/scal3r.pt"
    args.loop_checkpoint = ROOT / "data/checkpoints/dino_salad.ckpt"
    args.magc_constraint_weight = MAGC_CONSTRAINT_WEIGHT
    from chunk_reconstruction.engine.path import get_config_root

    if args.chunk_size < 2 or not 0 <= args.overlap_size < args.chunk_size:
        p.error(
            "chunk size must be at least 2 and overlap must be nonnegative and smaller than chunk size"
        )
    if args.loop_size < 2:
        p.error("loop size must be at least 2")
    seq = args.sequence
    args.output = args.output.expanduser().resolve()
    args.images = args.images.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.loop_checkpoint = args.loop_checkpoint.expanduser().resolve()
    files = images_in(args.images)
    if len(files) < 2:
        raise ValueError("at least two input images are required")
    if len(files) > args.chunk_size and args.overlap_size < 3:
        p.error("multi-chunk reconstruction requires at least three shared frames")
    checkpoints = [args.checkpoint] if args.no_loop else [args.checkpoint, args.loop_checkpoint]
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)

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
        "precision": args.precision,
        "source_hashes": {
            f"{name}/{f.relative_to(directory)}": sha(f)
            for name, directory in [
                ("embodied_vggt", ROOT / "embodied_vggt"),
                ("chunk_reconstruction", ROOT / "chunk_reconstruction"),
                ("configs", Path(get_config_root())),
            ]
            for f in sorted(directory.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts
        },
    }
    write_json(args.output / "run_manifest.json", state)
    try:
        cache = args.output / "decoded_cache"
        state["checkpoint_sha256"] = checkpoint_sha(args.checkpoint)
        if not args.no_loop:
            state["loop_checkpoint_sha256"] = checkpoint_sha(args.loop_checkpoint)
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
    if args.export:
        from embodied_vggt.exports import export_reconstruction
        print(export_reconstruction(args.output, args.export))


if __name__ == "__main__":
    main()
