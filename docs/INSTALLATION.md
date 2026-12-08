# Installation Guide

Clone Embodied-VGGT:

```bash
git clone https://github.com/Ang-Sheep/Embodied-VGGT.git
```

```bash
cd Embodied-VGGT
```

Run the automated installation script to create the Conda environment and install evo 1.38.0:

```bash
bash scripts/install.sh
```

The installer performs these steps by default.

1. Creates or reuses the `Embodied-VGGT` [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html) environment (Python 3.10).
2. Installs the CUDA 12.6 builds of PyTorch 2.13.0 and torchvision 0.28.0.
3. Installs Embodied-VGGT in editable mode along with its dependencies.
4. Installs [evo 1.38.0](https://pypi.org/project/evo/1.38.0/) in `.venv/` for [Trajectory evaluation](../README.md#evaluation).

## Checkpoints

Download the model weights to `Embodied-VGGT/data/checkpoints/`:

```bash
bash scripts/download_weights.sh
```

## Project structure

After installation and checkpoint download, these files and directories are available:

```text
Embodied-VGGT/
      │
      ├── embodied_vggt/
      ├── chunk_reconstruction/
      ├── configs/
      │   ├── reconstruction.yaml             # Reconstruction settings
      │   ├── embodied.yaml
      │   └── checkpoint_expected_sha256.json
      ├── evaluation/                         # Trajectory evaluation
      ├── scripts/
      │   ├── install.sh
      │   └── download_weights.sh
      ├── assets/                             # Demo media and trajectory figures
      │   ├── kitti-02.gif
      │   ├── kitti-02.mp4
      │   ├── scannetpp-4c5c60fa76.gif
      │   ├── kitti-00-02-08-trajectories.png
      │   └── kitti-00-02-08-trajectories.pdf
      ├── docs/
      │   ├── INSTALLATION.md
      │   ├── PARAMETERS.md
      │   ├── Additional Commands.md
      │   ├── ATTRIBUTION.md
      │   └── licenses/
      ├── data/
      │   └── checkpoints/                    # Downloaded model weights
      ├── .venv/                              # Created by the installer for evo
      ├── README.md
      ├── LICENSE
      ├── CITATION.cff
      ├── environment.yml
      ├── pyproject.toml
      ├── requirements-eval.txt
      ├── MANIFEST.in
      ├── SHA256SUMS.txt
      ├── .gitattributes                      # Git LFS configuration for GIF demos
      └── .gitignore
```

Then follow [Usage](../README.md#usage) to reconstruct a scene from your RGB images.
