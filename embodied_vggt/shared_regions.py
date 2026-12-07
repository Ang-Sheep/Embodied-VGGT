import numpy as np
from .geometric_superpoints import shared_superpoints


def camera_xyz(xyz, c2w):
    xyz = np.asarray(xyz, dtype=np.float64)
    T = np.asarray(c2w, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise RuntimeError("invalid local_c2w")
    # local_c2w is camera-to-chunk; inverse maps chunk Pointmap XYZ to camera.
    return ((xyz - T[:3, 3]) @ T[:3, :3]).astype(np.float32)


def frame_region_labels(frame, source_pose, target_pose, rgb):
    height, width = frame["shape"]
    source = camera_xyz(frame["src_all"], source_pose)
    target = camera_xyz(frame["tgt_all"], target_pose)
    common = (source.astype(np.float64) + target.astype(np.float64)).astype(np.float32) * 0.5
    pixels = frame["pixels"]
    mask = np.zeros(height * width, dtype=bool)
    mask[pixels] = True
    if len(pixels) == len(mask):
        raster = common
    else:
        raster = np.full((height * width, 3), np.nan, dtype=np.float32)
        raster[pixels] = common
    return shared_superpoints(rgb, raster.reshape(height, width, 3),
                              mask.reshape(height, width), height, width)
