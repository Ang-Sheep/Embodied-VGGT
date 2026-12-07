"""Construct the neural frontend invocation."""

from __future__ import annotations

import sys


def build_frontend_command(args, cache):
    """Build the neural frontend command from internal runtime settings."""
    from chunk_reconstruction.engine.path import resolve_release_path

    command = [
        sys.executable,
        "-m",
        "chunk_reconstruction.pipelines.backend",
        "--config",
        resolve_release_path("configs/embodied.yaml"),
        "--input_dir",
        str(args.images),
        "--result_dir",
        str(args.output / "frontend_result"),
        "--runtime_dir",
        str(args.output / "runtime"),
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--loop_ckpt",
        str(args.loop_checkpoint.resolve()),
        "--backend-cache",
        str(cache),
        "--precision",
        args.precision,
        "--device",
        args.device,
        "--block_size",
        str(args.chunk_size),
        "--overlap_size",
        str(args.overlap_size),
        "--loop_size",
        str(args.loop_size),
        "--use_loop",
        "0" if args.no_loop else "1",
        "--save_dpt",
        "0",
        "--save_xyz",
        "0",
        "--sequence",
        str(args.sequence),
    ]
    state_dir = getattr(args, "state_dir", None)
    if args.magc_constraint_weight > 0 or state_dir is not None:
        command.extend(
            [
                "--streaming_state",
                "1",
                "--cpu_state_streaming",
                "1",
                "--offload_batches",
                "1",
                "--offload_outputs",
                "1",
                "--offload_dpt_state",
                "1",
                "--cleanup_offload",
                "1",
            ]
        )
    if state_dir is not None:
        command.extend(["--state-dir", str(state_dir.expanduser().resolve())])
    return command
