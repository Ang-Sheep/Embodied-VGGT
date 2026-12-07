import torch

from chunk_reconstruction.utils.math_utils import normalize, torch_inverse_3x3


def get_rays_from_ij(
    i: torch.Tensor,
    j: torch.Tensor,
    K: torch.Tensor,
    R: torch.Tensor,
    T: torch.Tensor,
    is_inv_K: bool = False,
    use_z_depth: bool = False,
    correct_pix: bool = True,
    ret_coord: bool = False,
):
    # i: B, P or B, H, W or P or H, W
    # j: B, P or B, H, W or P or H, W
    # K: B, 3, 3
    # R: B, 3, 3
    # T: B, 3, 1
    nb_dim = len(K.shape[:-2])
    np_dim = len(i.shape[nb_dim:])
    if not is_inv_K:
        invK = torch_inverse_3x3(K.float()).type(K.dtype)
    else:
        invK = K
    ray_o = -R.mT @ T

    for _ in range(np_dim):
        invK = invK.unsqueeze(-3)
    invK = invK.expand(i.shape + (3, 3))
    for _ in range(np_dim):
        R = R.unsqueeze(-3)
    R = R.expand(i.shape + (3, 3))
    for _ in range(np_dim):
        T = T.unsqueeze(-3)
    T = T.expand(i.shape + (3, 1))
    for _ in range(np_dim):
        ray_o = ray_o.unsqueeze(-3)
    ray_o = ray_o.expand(i.shape + (3, 1))

    if correct_pix:
        i, j = i + 0.5, j + 0.5
    else:
        i, j = i.float(), j.float()

    xy1 = torch.stack([j, i, torch.ones_like(i)], dim=-1)[..., None]
    pixel_camera = invK @ xy1
    pixel_world = R.mT @ (pixel_camera - T)

    pixel_world = pixel_world[..., 0]
    ray_o = ray_o[..., 0]
    ray_d = pixel_world - ray_o
    if not use_z_depth:
        ray_d = normalize(ray_d)

    if not ret_coord:
        return ray_o, ray_d
    elif correct_pix:
        return ray_o, ray_d, (torch.stack([i, j], dim=-1) - 0.5).long()
    else:
        return ray_o, ray_d, torch.stack([i, j], dim=-1).long()


def _pixel_grid(H, W, dtype, device, correct_pix):
    rows, cols = torch.meshgrid(
        torch.arange(H, dtype=dtype, device=device),
        torch.arange(W, dtype=dtype, device=device),
        indexing="ij",
    )
    if correct_pix:
        rows, cols = rows + 0.5, cols + 0.5
    else:
        rows, cols = rows.float(), cols.float()
    pixels = torch.stack((cols, rows, torch.ones_like(rows)), dim=-1).reshape(H * W, 3)
    return rows, cols, pixels


def get_rays(
    H: int,
    W: int,
    K: torch.Tensor,
    R: torch.Tensor,
    T: torch.Tensor,
    is_inv_K: bool = False,
    z_depth: bool = False,
    correct_pix: bool = True,
    ret_coord: bool = False,
):
    rows, cols, pixels = _pixel_grid(H, W, R.dtype, R.device, correct_pix)
    inv_K = K if is_inv_K else torch_inverse_3x3(K.float()).to(K.dtype)
    camera_points = pixels @ inv_K.mT
    world_points = (camera_points - T.mT) @ R
    origin = (-R.mT @ T)[..., 0]
    directions = (world_points - origin.unsqueeze(-2)).unflatten(-2, (H, W))
    origins = origin[..., None, None, :].expand_as(directions)
    if not z_depth:
        directions = normalize(directions)
    if ret_coord:
        coords = torch.stack((rows, cols), dim=-1)
        if correct_pix:
            coords = coords - 0.5
        return origins, directions, coords.long().expand(directions.shape[:-1] + (2,))
    return origins, directions

def depth_to_world_points(depth, height, width, intrinsics, rotation, translation):
    """Back-project a chunk without retaining full-chunk ray buffers."""
    frames = len(depth)
    points = depth.new_empty((frames, height * width, 3), dtype=rotation.dtype)
    # Each frame has several temporary XYZ arrays. Bound the work per slice.
    frame_bytes = height * width * 3 * points.element_size()
    per_slice = max(1, (16 << 20) // frame_bytes)
    _, _, pixels = _pixel_grid(height, width, rotation.dtype, rotation.device, True)
    inverse = torch_inverse_3x3(intrinsics.float()).to(intrinsics.dtype)
    origin = (-rotation.mT @ translation).mT
    for start in range(0, frames, per_slice):
        section = slice(start, min(start + per_slice, frames))
        camera = pixels @ inverse[section].mT
        camera.sub_(translation[section].mT)
        xyz = points[section]
        torch.bmm(camera, rotation[section], out=xyz)
        xyz.sub_(origin[section]).mul_(depth[section]).add_(origin[section])
        del camera
    return points
