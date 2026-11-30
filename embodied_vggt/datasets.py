"""Dataset inputs for the public reconstruction pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from embodied_vggt.inputs.sequence import validate_frames, stage_sequence
from embodied_vggt.inputs.folders import folder_sequences
from embodied_vggt.inputs.nuscenes import nuscenes_sequences


DATASETS = ("kitti", "vkitti1", "vkitti2", "nuscenes", "waymo")


def inference_command(args, images, output, sampling_id):
    command = [
        sys.executable,
        "-m",
        "embodied_vggt.run",
        "--images",
        str(images),
        "--output",
        str(output),
        "--sequence",
        str(sampling_id),
        "--chunk-size",
        str(args.chunk_size),
        "--overlap-size",
        str(args.overlap_size),
        "--loop-size",
        str(args.loop_size),
        "--device",
        args.device,
        "--alignment-workers",
        str(args.alignment_workers),
    ]
    for option in ("checkpoint", "loop_checkpoint", "state_dir"):
        value = getattr(args, option, None)
        if value is not None:
            command.extend(["--" + option.replace("_", "-"), str(value)])
    if args.no_loop:
        command.append("--no-loop")
    return command


def make_parser(dataset):
    parser = argparse.ArgumentParser(
        prog=f"run_{dataset}.sh",
        description=f"Run Embodied-VGGT on {dataset} RGB sequences.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Dataset root")
    parser.add_argument("--sequences", nargs="+", help="Sequence names; default: all")
    parser.add_argument(
        "--list-sequences", action="store_true", help="List inputs without inference"
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for this dataset run"
    )
    parser.add_argument("--chunk-size", type=int, help="Maximum frames per chunk")
    parser.add_argument(
        "--overlap-size", type=int, help="Frames shared by adjacent chunks"
    )
    parser.add_argument("--loop-size", type=int, help="Loop endpoint neighborhood size")
    parser.add_argument(
        "--sequence-id", type=int, help="Override the sampling ID for one sequence"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--state-dir", type=Path, help="Fast scratch disk for mutable neural states")
    parser.add_argument("--alignment-workers", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--loop-checkpoint", type=Path)
    parser.add_argument("--no-loop", action="store_true")
    if dataset == "kitti":
        parser.add_argument(
            "--camera",
            choices=("image_0", "image_1", "image_2", "image_3"),
            default="image_2",
        )
    elif dataset == "vkitti2":
        parser.add_argument(
            "--camera", choices=("Camera_0", "Camera_1"), default="Camera_0"
        )
    elif dataset == "nuscenes":
        parser.add_argument(
            "--version",
            choices=("v1.0-mini", "v1.0-trainval", "v1.0-test"),
            default="v1.0-mini",
        )
        parser.add_argument(
            "--camera",
            choices=(
                "CAM_FRONT",
                "CAM_FRONT_LEFT",
                "CAM_FRONT_RIGHT",
                "CAM_BACK",
                "CAM_BACK_LEFT",
                "CAM_BACK_RIGHT",
            ),
            default="CAM_FRONT",
        )
    elif dataset == "waymo":
        parser.add_argument(
            "--image-subdir",
            default="images",
            help="RGB subdirectory within each exported segment",
        )
    return parser


def validate_run(args, sequences):
    required = (
        "output",
        "chunk_size",
        "overlap_size",
        "loop_size",
    )
    missing = [
        "--" + field.replace("_", "-")
        for field in required
        if getattr(args, field) is None
    ]
    if missing:
        raise ValueError("Required for inference: " + ", ".join(missing))
    if args.chunk_size < 2 or not 0 <= args.overlap_size < args.chunk_size:
        raise ValueError("Use chunk-size >= 2 and 0 <= overlap-size < chunk-size")
    if args.overlap_size < 3 and any(
        len(s.frames) > args.chunk_size for s in sequences
    ):
        raise ValueError(
            "Multi-chunk reconstruction requires at least three shared frames"
        )
    if args.loop_size < 2:
        raise ValueError("--loop-size must be at least 2")
    if args.alignment_workers < 1:
        raise ValueError("--alignment-workers must be at least 1")
    if args.sequence_id is not None and (args.sequence_id < 0 or len(sequences) != 1):
        raise ValueError(
            "--sequence-id requires exactly one sequence and a nonnegative integer"
        )
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    checkout = Path(__file__).resolve().parents[1]
    for option, filename in (
        ("checkpoint", "scal3r.pt"),
        ("loop_checkpoint", "dino_salad.ckpt"),
    ):
        if option == "loop_checkpoint" and args.no_loop:
            continue
        path = getattr(args, option) or checkout / "data/checkpoints" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in DATASETS:
        raise SystemExit(
            "Usage: python -m embodied_vggt.datasets {"
            + ",".join(DATASETS)
            + "} [options]"
        )
    dataset = sys.argv[1]
    parser = make_parser(dataset)
    args = parser.parse_args(sys.argv[2:])
    args.dataset = dataset
    try:
        for key in ("root", "output", "checkpoint", "loop_checkpoint"):
            value = getattr(args, key)
            if value is not None:
                setattr(args, key, value.expanduser().resolve())
        if not args.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {args.root}")
        sequences = (
            nuscenes_sequences(args)
            if dataset == "nuscenes"
            else folder_sequences(args)
        )
        if not sequences:
            if dataset == "waymo":
                raise ValueError(
                    "No exported Waymo RGB sequences found; expected "
                    "<root>/<segment>/<image-subdir>/. Raw TFRecords must be exported first."
                )
            raise ValueError(
                "No sequences found. Check the input layout in docs/DATASETS.md."
            )
        for sequence in sequences:
            validate_frames(sequence)
        if args.list_sequences:
            print("Sequence\tFrames\tSampling ID")
            for sequence in sequences:
                print(
                    f"{sequence.name}\t{len(sequence.frames)}\t{sequence.sampling_id}"
                )
            return
        validate_run(args, sequences)
        args.output.mkdir(parents=True)
        for index, sequence in enumerate(sequences, start=1):
            directory = args.output / sequence.name
            sampling_id = (
                sequence.sampling_id if args.sequence_id is None else args.sequence_id
            )
            images = stage_sequence(sequence, directory, sampling_id)
            command = inference_command(
                args, images, directory / "reconstruction", sampling_id
            )
            print(
                f"[{index}/{len(sequences)}] START {sequence.name} ({len(sequence.frames)} frames)",
                flush=True,
            )
            print(shlex.join(command), flush=True)
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as error:
                print(
                    f"FAILED {sequence.name}. See {directory / 'reconstruction'} "
                    "for run_manifest.json and frontend.log if present.",
                    file=sys.stderr,
                )
                raise SystemExit(
                    error.returncode if error.returncode > 0 else 1
                ) from error
            print(
                f"[{index}/{len(sequences)}] DONE {sequence.name}: {directory / 'reconstruction'}",
                flush=True,
            )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
