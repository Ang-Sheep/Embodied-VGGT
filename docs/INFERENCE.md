# Inference Guide

Start with [Quick Start](../README.md#quick-start). The CLI can also be invoked with `python -m embodied_vggt.run`. For environment and weights, see the [Installation Guide](INSTALLATION.md).

## Parameters

| Argument | Usage |
| --- | --- |
| `--images` | Directory of ordered RGB images. The direct command sorts filenames lexicographically. |
| `--output` | New output directory; it must not exist before the run. |
| `--sequence` | Nonnegative integer sequence ID used for deterministic sampling. |
| `--chunk-size` | Frames per chunk (at least 2). |
| `--overlap-size` | Frames shared by adjacent chunks (less than chunk size). |
| `--loop-size` | Loop-closure window size (at least 2). |
| `--device` | Inference device (default: `cuda:0`). |
| `--checkpoint`, `--loop-checkpoint` | Override the two checkpoint paths. |
| `--no-loop` | Disable loop detection. |
| `--state-dir` | Directory for temporary neural states. |
| `--alignment-workers` | Parallel CPU alignment workers (default: 4). |
| `--cache` | Reuse a completed decoded cache without running the neural frontend again. |

Use at least two images. For sequences spanning multiple chunks, `--overlap-size` must be at least 3. To reduce host memory use, set `--alignment-workers 1`; for long sequences, a fast local `--state-dir` is useful. Follow inference progress in `frontend.log`.

See [Output Formats](OUTPUTS.md) for trajectories, reconstructed geometry, and result readers.

## Cache reuse

A completed `decoded_cache/` can be reused for CPU alignment and trajectory assembly. Use the **same input images and chunk settings** as the original run, with a new output directory:

```bash
embodied-vggt \
  --images /path/to/images \
  --output outputs/sequence_replay \
  --sequence 0 \
  --chunk-size 60 --overlap-size 30 --loop-size 60 \
  --cache outputs/sequence/decoded_cache --device cpu
```

For a run originally made with `--no-loop`, add the same flag here. Dataset runs use the `images/` folder next to `reconstruction/` and the `sampling_id` in `frames.json`; see the [dataset guide](DATASETS.md).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No images or wrong order | Use supported image extensions and zero-padded filenames for direct inference. |
| Output directory exists | Choose an unused output path. |
| Missing checkpoint or hash mismatch | Run `bash scripts/download_weights.sh` in the active environment, or supply verified files. |
| Interrupted inference | Check `frontend.log` and `run_manifest.json`. Start a new output directory for a fresh run. |
| Memory or disk exhaustion | Check free disk space and `--state-dir`; reduce `--alignment-workers` if CPU alignment uses too much RAM. |
| Insufficient overlap geometry | Check frame order and ensure adjacent chunks share at least three valid frames. |
