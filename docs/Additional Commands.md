# Additional Commands

## Reconstruction options

Use either option or both:

- `--export` saves the selected outputs in `<OUTPUT_FOLDER>/exports/`.
- `--no-loop` disables loop detection.

```bash
embodied-vggt \
  --images ~/datasets/kitti/sequences/02/image_2 \
  --config configs/reconstruction.yaml \
  --output outputs/kitti/02-export \
  --export cloud chunks overview \
  --no-loop
```

The output folder contains the main reconstruction files and the selected geometry exports.

```text
outputs/
   └── kitti/
         └── 02-export/
                 ├── prediction_kitti.txt
                 ├── prediction_c2w.txt
                 ├── input_images.json
                 ├── run_manifest.json
                 ├── decoded_cache/
                 └── exports/
                        ├── reconstruction.ply
                        ├── overview.png
                        ├── export.json
                        └── chunks/
```

## Export a saved reconstruction

Export a colored point cloud and a scene overview:

```bash
embodied-export "<OUTPUT_FOLDER>" \
  --export cloud overview \
  --output "<EXPORT_FOLDER>"
```

Keep the original RGB images and `decoded_cache/` available.

```text
<OUTPUT_FOLDER>/
       ├── <TRAJECTORY_FILE>
       ├── prediction_c2w.txt
       ├── input_images.json
       ├── run_manifest.json
       ├── frame_ownership.json
       ├── chunk_nodes.npz
       └── decoded_cache/
                 ├── manifest.json
                 ├── graph.npz
                 ├── block_000.npz
                 └── …
```

Choose a new directory for `--output`. Relative paths start from the current working directory.

```text
<EXPORT_FOLDER>/
       ├── reconstruction.ply
       ├── overview.png
       └── export.json
```

Example: [KITTI Odometry (sequence 02)](../README.md#usage):

```bash
embodied-export outputs/kitti/02 \
  --export cloud overview \
  --output outputs/kitti/02/cloud_preview
```

```text
outputs/
   └── kitti/
         └── 02/
              ├── prediction_kitti.txt
              ├── prediction_c2w.txt
              ├── input_images.json
              ├── run_manifest.json
              ├── frame_ownership.json
              ├── chunk_nodes.npz
              ├── decoded_cache/
              │         ├── manifest.json
              │         ├── graph.npz
              │         ├── block_000.npz
              │         └── …
              └── cloud_preview/
                        ├── reconstruction.ply
                        ├── overview.png
                        └── export.json
```
