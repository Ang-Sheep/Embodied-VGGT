"""Reconstruct and evaluate an RGB sequence, or evaluate a saved trajectory."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from embodied_vggt.run_io import images_in
from .ate import evo_executable, score_scene
from .reference import load_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    saved = commands.add_parser("trajectory", help="Evaluate a saved trajectory")
    saved.add_argument("folder", type=Path, help="Reconstruction folder")
    saved.add_argument("gt", type=Path, help="Reference camera poses")
    rgb = commands.add_parser("rgb", help="Reconstruct RGB images and evaluate the trajectory")
    rgb.add_argument("images", type=Path)
    rgb.add_argument("gt", type=Path)
    rgb.add_argument("--config", required=True, type=Path)
    rgb.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        evaluator = evo_executable()
        reference = args.gt.expanduser().resolve()
        if args.command == "rgb":
            folder = args.output.expanduser().resolve()
            images = images_in(args.images.expanduser().resolve())
            gt = load_reference(reference, images)
            folder.mkdir(parents=True, exist_ok=False)
            reconstruction = folder / "reconstruction"
            subprocess.run([sys.executable, "-m", "embodied_vggt.run", "--images",
                            str(images[0].parent), "--output", str(reconstruction),
                            "--config", str(args.config.expanduser().resolve())], check=True)
        else:
            reconstruction = folder = args.folder.expanduser().resolve()
            records = json.loads((folder / "input_images.json").read_text())
            if any(row["physical_frame_id"] != i for i, row in enumerate(records)):
                raise ValueError("Unexpected frame order in input_images.json")
            images = [Path(row["file"]) for row in records]
            gt = load_reference(reference, images)
        prediction = reconstruction / "prediction_kitti.txt"
        if reference in {prediction.resolve(), (folder / "ate.zip").resolve(),
                         (reconstruction / "prediction_c2w.txt").resolve()}:
            raise ValueError("Supply independent reference camera poses")
        rmse = score_scene(evaluator, folder, gt, prediction)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Matched {len(gt)} frames  ATE {rmse:.6f} m")

