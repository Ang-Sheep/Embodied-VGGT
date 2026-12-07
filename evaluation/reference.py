"""Read metric camera-to-world poses in RGB frame order."""

import numpy as np
from scipy.spatial.transform import Rotation


def load_reference(path, images):
    poses = np.loadtxt(path, ndmin=2)
    if not np.isfinite(poses).all():
        raise ValueError(f"{path}: reference contains a non-finite value")
    if len(images) < 3:
        raise ValueError("Sim(3) ATE needs at least three RGB frames")
    if poses.shape[1] == 12:
        if len(poses) != len(images):
            raise ValueError(f"{path}: {len(poses)} reference poses for {len(images)} RGB frames")
        return poses
    if poses.shape[1] != 8 or len(poses) == 0:
        raise ValueError(f"{path}: expected 12 KITTI columns or 8 timestamped TUM columns")

    try:
        times = np.array([float(image.stem) for image in images])
    except ValueError as error:
        raise ValueError("Use timestamps in seconds as image names with TUM references") from error
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Image timestamps must be finite and strictly increasing")
    tolerance = 0.01
    gt_times = poses[:, 0]
    if np.any(np.diff(gt_times) <= 0):
        raise ValueError(f"{path}: GT timestamps must be strictly increasing")
    right = np.searchsorted(gt_times, times).clip(0, len(poses) - 1)
    left = (right - 1).clip(0)
    use_left = np.abs(times - gt_times[left]) <= np.abs(times - gt_times[right])
    indices = np.where(use_left, left, right)
    delta = np.abs(times - gt_times[indices])
    outside = np.flatnonzero(delta > tolerance)
    if outside.size:
        i = outside[0]
        raise ValueError(f"{images[i].name}: nearest GT is {delta[i]:.9g} s away "
                         f"(limit {tolerance:g} s)")
    reused = np.flatnonzero(np.diff(indices) == 0)
    if reused.size:
        i = reused[0]
        raise ValueError(f"{images[i].name} and {images[i + 1].name} match the same GT pose")

    matched = poses[indices]
    rotations = Rotation.from_quat(matched[:, 4:8]).as_matrix()
    matrices = np.concatenate((rotations, matched[:, 1:4, None]), axis=2)
    return matrices.reshape(-1, 12)
