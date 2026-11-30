# Installation Guide

## Environment

The [installer](../scripts/install.sh) creates or reuses the `Embodied-VGGT` Conda environment (Python 3.10) and installs the project.

```bash
bash scripts/install.sh
```

PyTorch and torchvision use the CUDA 12.6 wheel index by default. Set `TORCH_WHEEL_INDEX` before running the installer to choose a different wheel source. With the required dependencies already installed, run `python -m pip install -e .` from the repository root.

## Checkpoints

Activate the environment and download the model weights:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Embodied-VGGT
bash scripts/download_weights.sh
```

The script stores weights in `data/checkpoints/` and verifies their [SHA-256 values](../configs/checkpoint_expected_sha256.json).

| File | Purpose | Publisher |
| --- | --- | --- |
| `scal3r.pt` | Camera and geometry prediction | [Source](https://huggingface.co/xbillowy/Scal3R) |
| `dino_salad.ckpt` | Visual loop detection | [Source](https://github.com/serizba/salad/releases/tag/v1.0.0) |

For offline use, place verified files in `data/checkpoints/` or pass their paths using `--checkpoint` and `--loop-checkpoint`. Upstream checkpoints retain their publishers' terms.

Continue with [Quick Start](../README.md#quick-start).
