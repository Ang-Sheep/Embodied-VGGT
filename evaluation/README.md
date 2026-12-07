# Evaluation Details

`embodied-eval` calls `evo_ape` from **evo 1.38.0** to measure absolute trajectory error (ATE) for each sequence.

1. Match each predicted camera pose to a ground-truth pose from the same camera.
2. Align the full predicted trajectory to ground truth with one rotation, translation and scale.
3. Measure the distance between camera positions for each matched frame. ATE is the root mean square of these distances, in meters.

You can use [evo](https://github.com/MichaelGrupp/evo) directly to evaluate and visualize trajectories from the pose files saved during reconstruction.

## Quick evaluation

Quick evaluation from `<RGB_IMAGE_FOLDER>` to reconstruct and compute Error:

```bash
embodied-eval rgb "<RGB_IMAGE_FOLDER>" "<GROUND_TRUTH_FILE>" \
  --config configs/reconstruction.yaml \
  --output "<NEW_OUTPUT_FOLDER>"
```

The command creates a new folder with these main outputs:

```text
<NEW_OUTPUT_FOLDER>/
         ├── reconstruction/
         └── ate.zip
```

- `reconstruction/` contains the predicted camera trajectory.
- `ate.zip` → `stats.json` → `rmse` gives the ATE in meters.
