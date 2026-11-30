# Dataset Guide

Use the dataset launchers after [installation](INSTALLATION.md). This guide covers input layouts and dataset-specific options.

## Supported Datasets

| Dataset | Launcher | Input under `--root` |
| --- | --- | --- |
| KITTI Odometry | [`run_kitti.sh`](../scripts/run_kitti.sh) | `sequences/<id>/image_2/` or `<id>/image_2/` |
| Virtual KITTI 1 | [`run_vkitti1.sh`](../scripts/run_vkitti1.sh) | `vkitti_1.3.1_rgb/<scene>/<variant>/` |
| Virtual KITTI 2 | [`run_vkitti2.sh`](../scripts/run_vkitti2.sh) | `Scene*/<variant>/frames/rgb/Camera_0/` |
| nuScenes | [`run_nuscenes.sh`](../scripts/run_nuscenes.sh) | Version metadata, `samples/` and `sweeps/` |
| Waymo | [`run_waymo.sh`](../scripts/run_waymo.sh) | `<segment>/images/` with exported RGB frames |

Use `--camera` for KITTI (`image_0`–`image_3`), Virtual KITTI 2 (`Camera_0` or `Camera_1`), and nuScenes (supported camera channels). nuScenes accepts `--version` (`v1.0-mini`, `v1.0-trainval`, `v1.0-test`). Use `--image-subdir` for alternate Waymo image folders; raw TFRecords must be exported to images first.

## Running Sequences

List available sequences:

```bash
bash scripts/run_kitti.sh --root /path/to/kitti --list-sequences
```

Run a sequence:

```bash
bash scripts/run_kitti.sh --root /path/to/kitti \
  --sequences 00 --output outputs/kitti \
  --chunk-size 60 --overlap-size 30 --loop-size 60
```

Replace the launcher for another dataset. Pass several names after `--sequences`, or omit that option to run all discovered sequences. Choose a new output directory for each run.

## Output Layout

```text
<output>/<sequence>/
├── images/           Links to source frames
├── frames.json       Frame IDs, source paths and sampling ID
└── reconstruction/   Camera poses and decoded geometry
```

`prediction_kitti.txt` rows under `reconstruction/` match the `frame_id` order in `frames.json`. See [Output Formats](OUTPUTS.md) for trajectory and geometry files, or [Cache Reuse](INFERENCE.md#cache-reuse) to rerun alignment.
