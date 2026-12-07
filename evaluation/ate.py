"""Shared inference settings and full-sequence translation ATE in meters."""

import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

def evo_executable():
    bin_dir = Path(__file__).resolve().parents[1] / ".venv" / "bin"
    check = subprocess.check_output(
        [bin_dir / "python", "-c", "from importlib.metadata import version; print(version('evo'))"],
        text=True,
    ).strip()
    if check != "1.38.0":
        raise ValueError("Install evo 1.38.0 with scripts/install.sh")
    return bin_dir / "evo_ape"


def score_scene(evaluator, directory, gt, prediction):
    poses = np.loadtxt(prediction, ndmin=2)
    if len(poses) != len(gt):
        raise ValueError(f"{prediction}: first unmatched row {min(len(poses), len(gt))} "
                         f"({len(poses)} predictions, {len(gt)} reference poses)")
    if poses.shape[1] != 12:
        raise ValueError(f"{prediction}: expected 12 KITTI columns, got {poses.shape[1]}")
    invalid = np.flatnonzero(~(np.isfinite(poses) & np.isfinite(gt)).all(axis=1))
    if invalid.size:
        raise ValueError(f"{directory.name}: non-finite pose at frame {invalid[0]}")

    metadata = prediction.with_name("run_manifest.json")
    if metadata.is_file():
        run = json.loads(metadata.read_text())
        if run["status"] != "INFERENCE_COMPLETE":
            raise ValueError(f"{metadata}: inference status is {run['status']}")
        expected_hash = run.get("output_hashes", {}).get(prediction.name)
        if expected_hash and hashlib.sha256(prediction.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"{prediction}: checksum differs from the completed run")

    with TemporaryDirectory(dir=directory) as tmp:
        reference = Path(tmp) / "ground_truth_kitti.txt"
        result = Path(tmp) / "ate.zip"
        np.savetxt(reference, gt, fmt="%.17g")
        command = [
            evaluator, "kitti", reference, prediction,
            "--align", "--correct_scale", "--pose_relation", "trans_part",
            "--save_results", result,
        ]
        subprocess.run(command, check=True)
        with ZipFile(result) as archive:
            rmse = float(json.loads(archive.read("stats.json"))["rmse"])
            with archive.open("error_array.npy") as errors:
                matched = np.load(errors, allow_pickle=False).shape
        if matched != (len(gt),) or not np.isfinite(rmse):
            raise ValueError(f"{directory.name}: invalid evo result for {len(gt)} frames")
        result.replace(directory / result.name)
    return rmse
