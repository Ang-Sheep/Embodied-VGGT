"""Neural frontend arguments and configuration display."""

import argparse

import torch

from chunk_reconstruction.utils.base_utils import DotDict as dotdict


def format_runtime_config(args) -> list[str]:
    return [
        f"block_size: {args.block_size}",
        f"overlap_size: {args.overlap_size}",
        f"use_loop: {bool(args.use_loop)}",
        f"preprocess_workers: {int(args.preprocess_workers)}",
        f"max_align_points_per_frame: {args.max_align_points_per_frame}",
        f"pgo_workers: {int(args.pgo_workers)}",
        f"save_dpt: {bool(args.save_dpt)}",
        f"save_xyz: {bool(args.save_xyz)}",
        f"streaming_state: {bool(args.streaming_state)}",
        f"cpu_state_streaming: {bool(args.cpu_state_streaming)}",
        f"result_dir: {args.result_dir}",
        f"runtime_dir: {args.runtime_dir}",
        f"offload_batches: {bool(args.offload_batches)}",
        f"offload_outputs: {bool(args.offload_outputs)}",
        f"offload_dpt_state: {bool(args.offload_dpt_state)}",
        f"backend_cache: {args.backend_cache or ''}",
        f"loop_file: {args.loop_file or ''}",
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Embodied-VGGT neural inference backend"
    )
    parser.add_argument("--precision", choices=("fp32", "tf32"), default="fp32")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/embodied.yaml",
        help="Config file containing model_cfg.sampler_cfg and dataset preprocessing settings",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Optional override for the sampler-only checkpoint (.pt)",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing the input image sequence",
    )
    parser.add_argument(
        "--frame_list",
        type=str,
        default="",
        help="Explicit ordered frame list; overrides directory globbing",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="",
        help="Directory to save final inference results. Defaults to data/result/custom/run.",
    )
    parser.add_argument(
        "--runtime_dir",
        type=str,
        default="",
        help="Directory to save runtime metadata and temporary artifacts. Defaults to <result_dir>/runtime.",
    )
    parser.add_argument(
        "--image_patterns",
        type=str,
        help="Override the default PNG, JPEG and BMP selection with comma-separated globs",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=-1,
        help="If positive, only use the first N sorted images from input_dir",
    )
    parser.add_argument(
        "--preprocess_workers",
        type=int,
        default=8,
        help="Number of worker threads used for image loading and preprocessing",
    )
    parser.add_argument(
        "--block_size", type=int, required=True, help="Number of frames in a block"
    )
    parser.add_argument(
        "--overlap_size",
        type=int,
        required=True,
        help="Number of overlapping frames between adjacent blocks",
    )
    parser.add_argument(
        "--loop_size",
        type=int,
        required=True,
        help="Window size for loop-closure block construction",
    )
    parser.add_argument(
        "--loop_ckpt",
        type=str,
        default="data/checkpoints/dino_salad.ckpt",
        help="SALAD checkpoint path; required for loop detection without a loop-pair file",
    )
    parser.add_argument(
        "--loop_file",
        type=str,
        default="",
        help="Optional loop-pair file to reuse instead of running loop detection",
    )
    parser.add_argument(
        "--use_xyz_align",
        type=int,
        default=0,
        help="Whether to align chunks using predicted xyz",
    )
    parser.add_argument(
        "--max_align_points_per_frame",
        type=int,
        default=None,
        help="Optional per-overlap-frame point cap for PGO alignment. None keeps all points.",
    )
    parser.add_argument(
        "--pgo_workers",
        type=int,
        default=32,
        help="Number of workers for adjacent-block PGO alignment. Use 0 for auto.",
    )
    parser.add_argument(
        "--test_use_amp",
        action="store_true",
        help="Whether to use AMP during inference",
    )
    parser.add_argument(
        "--save_dpt", type=int, default=1, help="Whether to save predicted depth maps"
    )
    parser.add_argument(
        "--save_xyz", type=int, default=1, help="Whether to save predicted point clouds"
    )
    parser.add_argument(
        "--downsample_xyz_ratio",
        type=float,
        default=0.15,
        help="Downsample ratio for saved point clouds",
    )
    parser.add_argument(
        "--confidence_xyz_threshold",
        type=float,
        default=0.75,
        help="Confidence threshold multiplier for saved point clouds",
    )
    parser.add_argument(
        "--use_loop",
        type=int,
        default=1,
        help="Whether to enable loop detection and loop blocks",
    )
    parser.add_argument(
        "--streaming_state",
        type=int,
        default=0,
        help="Whether to stream aggregator and decoder states through disk instead of keeping them in memory",
    )
    parser.add_argument(
        "--cpu_state_streaming",
        type=int,
        default=0,
        help="Keep runtime states as detached CPU tensors, avoiding per-layer disk serialization",
    )
    parser.add_argument(
        "--offload_batches",
        type=int,
        default=0,
        help="Whether to offload prepared blocks to disk between stages",
    )
    parser.add_argument(
        "--offload_outputs",
        type=int,
        default=0,
        help="Whether to offload decoded block outputs to disk",
    )
    parser.add_argument(
        "--offload_dpt_state",
        type=int,
        default=0,
        help="Whether to offload only decoder intermediate states to disk while keeping aggregator states in host RAM",
    )
    parser.add_argument(
        "--cleanup_offload",
        type=int,
        default=1,
        help="Whether to remove temporary offload files after finishing",
    )
    parser.add_argument("--state-dir", help="Directory for temporary aggregator and memory states")
    parser.add_argument(
        "--offload_dir",
        type=str,
        default="",
        help="Optional directory for temporary offload files; defaults under runtime_dir/offload",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device string for inference",
    )
    parser.add_argument(
        "--backend-cache",
        dest="backend_cache",
        type=str,
        default="",
        help="Optional new directory for a versioned decoded-block backend cache",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default="",
        help="Sequence label recorded in cache and edge diagnostics",
    )
    parser.add_argument(
        "--magc-seed",
        type=int,
        default=0,
        help="Deterministic physical-frame split seed for MAGC references",
    )
    parser.add_argument("--magc-beta-motion", type=float, default=0.5)
    parser.add_argument("--magc-beta-keep", type=float, default=1.0)
    parser.add_argument("--magc-huber-delta", type=float, default=0.05)
    parser.add_argument("--magc-initial-relative-step", type=float, default=1e-4)
    parser.add_argument("--magc-max-relative-step", type=float, default=1e-3)
    parser.add_argument("--magc-eta-max", type=float, default=1e5)
    parser.add_argument("--magc-gradient-floor", type=float, default=1e-8)
    parser.add_argument("--magc-backtracking-trials", type=int, default=2)
    parser.add_argument("--magc-backtracking-factor", type=float, default=0.5)
    parser.add_argument("--magc-guard-tolerance", type=float, default=2e-3)
    parser.add_argument("--magc-shape-keep-max", type=float, default=0.03)
    parser.add_argument("--magc-shape-repair-max", type=float, default=0.15)
    parser.add_argument("--magc-motion-keep-max", type=float, default=0.05)
    parser.add_argument("--magc-motion-repair-max", type=float, default=0.20)
    args = dotdict(vars(parser.parse_args()))
    from embodied_vggt.magc.settings import MAGC_CONSTRAINT_WEIGHT
    args.magc_constraint_weight = MAGC_CONSTRAINT_WEIGHT
    return args
