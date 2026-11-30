# Output Formats

For direct inference, results are saved under the chosen `--output` directory. For dataset launchers, they are stored in `<output>/<sequence>/reconstruction/`. Set `root` in the examples below to the directory containing `prediction_kitti.txt`.

| File | Contents |
| --- | --- |
| `prediction_kitti.txt` | One rigid camera-to-world pose per frame (12 numbers, row-major 3×4). |
| `prediction_c2w.txt` | One camera-to-world transform per frame (16 numbers, row-major 4×4); the 3×3 block can include scale. |
| `chunk_nodes.npz` | `nodes`: normal-chunk similarity transforms, shaped `(N, 4, 4)`. |
| `frame_ownership.json` | Maps each frame ID to its chunk index and row within that chunk. |
| `input_images.json` | Input frame order, source paths, and hashes. |
| `decoded_cache/` | Decoded geometry blocks and `manifest.json` describing their contents. |
| `run_manifest.json` | Run status and output metadata. |

Pose rows follow the input frame order (frame IDs start at 0). Camera axes are +X right, +Y down, +Z forward. Translation is the camera center. Reconstructed geometry has a predicted scale; comparison with metric ground truth may require alignment.

## Read camera poses

```python
from pathlib import Path
import numpy as np

root = Path("outputs/sequence")
poses = np.loadtxt(root / "prediction_kitti.txt", ndmin=2).reshape(-1, 3, 4)
centers = poses[:, :, 3]
rotations = poses[:, :, :3]
```

## Read a decoded point map

The following loads the owned frame's point map and transforms valid points into global coordinates:

```python
import json
from pathlib import Path
import numpy as np

root = Path("outputs/sequence")
cache = root / "decoded_cache"
frame_id = 0

owners = json.loads((root / "frame_ownership.json").read_text())
chunk_id, row = owners[str(frame_id)]
manifest = json.loads((cache / "manifest.json").read_text())
entry = next(b for b in manifest["blocks"] if b["index"] == chunk_id and not b["is_loop"])

with np.load(root / "chunk_nodes.npz") as data:
    node = data["nodes"][chunk_id]
with np.load(cache / entry["file"]) as block:
    assert int(block["frame_ids"][row]) == frame_id
    height, width = map(int, block["image_shape"])
    xyz = block["xyz"][row]
    mask = block["mask"][row].reshape(-1).astype(bool)

valid = mask & np.isfinite(xyz).all(axis=1)
world_xyz = xyz[valid] @ node[:3, :3].T + node[:3, 3]
```

The point map is already in chunk coordinates, so apply the chunk transform only once.

## Export a colored point cloud

Run this after the point-map example to save a PLY file for the selected frame:

```python
import open3d as o3d
from scal3r.utils.image_utils import preprocess_image_path

source = json.loads((root / "input_images.json").read_text())[frame_id]["file"]
frame = preprocess_image_path(source, manifest["preprocessing"], height, width)
rgb = frame.rgb.numpy().reshape(-1, 3)[valid]

cloud = o3d.geometry.PointCloud()
cloud.points = o3d.utility.Vector3dVector(world_xyz.astype(np.float64))
cloud.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
o3d.io.write_point_cloud(str(root / f"frame_{frame_id:06d}.ply"), cloud)
```

