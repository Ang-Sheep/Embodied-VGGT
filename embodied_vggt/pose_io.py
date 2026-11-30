"""Format predicted camera poses."""

from __future__ import annotations
from pathlib import Path
import numpy as np


def to_kitti_rigid(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0:
        raise ValueError("expected a nonempty N x 4 x 4 C2W array")
    if not np.isfinite(poses).all():
        raise ValueError("nonfinite pose")
    if np.max(np.abs(poses[:, 3, :] - [0, 0, 0, 1])) > 1e-6:
        raise ValueError("invalid homogeneous row")
    rigid = poses.copy()
    for i in range(len(rigid)):
        # Scale remains in the camera-center path. Rotation must be in SO(3) for evo.
        U, singular_values, Vt = np.linalg.svd(rigid[i, :3, :3])
        if singular_values[-1] <= np.finfo(np.float64).eps * singular_values[0]:
            raise ValueError(f"singular camera transform at frame {i}")
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        rigid[i, :3, :3] = R
    return rigid[:, :3, :].reshape(-1, 12)


def convert_file(source: Path, target: Path):
    raw = np.loadtxt(source, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.shape[1] != 16:
        raise ValueError("expected 16 columns per prediction row")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(target, to_kitti_rigid(raw.reshape(-1, 4, 4)), fmt="%.12g")
