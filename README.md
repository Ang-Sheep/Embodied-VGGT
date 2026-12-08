<h1 align="center">Embodied-VGGT</h1>
<p align="center"><strong>Embodied-VGGT: Preserving Reliable Local Geometry for Long-Sequence Reconstruction</strong></p>
<p align="center">Yiheng Han, Ziang Chen, Zhuyong Fu, Yiqing Yin, Nan Ma<sup>*</sup></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.33964">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=flat&amp;logo=arxiv&amp;logoColor=b31b1b" alt="arXiv Paper" height="22">
  </a>
</p>

<p align="center">
  <a href="assets/kitti-02.mp4">
    <img src="assets/kitti-02.gif" width="100%" alt="A continuous elevated view of a camera travelling along a reconstructed residential street in KITTI Odometry sequence 02">
  </a>
  <br>
  <strong><em>Embodied-VGGT reconstructs an outdoor driving scene from KITTI Odometry sequence 02.</em></strong>
</p>

<p align="center">
  <a href="assets/scannetpp-4c5c60fa76.gif">
    <img src="assets/scannetpp-4c5c60fa76.gif" width="100%" alt="A rotating view of a reconstructed indoor laboratory in ScanNet++ scene 4c5c60fa76">
  </a>
  <br>
  <strong><em>Embodied-VGGT reconstructs an indoor scene from ScanNet++ sequence 4c5c60fa76.</em></strong>
</p>

## 📚 Table of Contents

- 💻 [Installation](#installation)
- 🚀 [Usage](#usage)
- 📁 [Outputs](#outputs)
- 📊 [Evaluation](#evaluation)
- 🤝 [Acknowledgements](#acknowledgements)
- 📄 [Citation](#citation)

## Installation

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

Download the model weights to `Embodied-VGGT/data/checkpoints/`:

```bash
bash scripts/download_weights.sh
```

For more details on installation and project structure, see the [Installation Guide](docs/INSTALLATION.md).

## Usage

In a new terminal, enter the repository:

```bash
cd Embodied-VGGT
```

Activate the Conda environment:

<pre><code>source "$(conda info --base)/etc/profile.d/conda.sh"  <em># Skip if conda activate already works.</em>
conda activate Embodied-VGGT</code></pre>

Choose a new output folder and reconstruct the scene using [`configs/reconstruction.yaml`](configs/reconstruction.yaml):

```bash
embodied-vggt \
  --images "<RGB_IMAGE_FOLDER>" \
  --config configs/reconstruction.yaml \
  --output "<OUTPUT_FOLDER>"
```

If you save the reconstruction inside the repository, the main output files are:

```text
Embodied-VGGT/
      └── <OUTPUT_FOLDER>/
                 ├── <TRAJECTORY_FILE>
                 ├── prediction_c2w.txt
                 ├── input_images.json
                 ├── run_manifest.json
                 └── decoded_cache/
```

Example: KITTI Odometry (sequence 02, `image_2`):

```bash
embodied-vggt \
  --images ~/datasets/kitti/sequences/02/image_2 \
  --config configs/reconstruction.yaml \
  --output outputs/kitti/02
```

For more details on `reconstruction.yaml`, see [Reconstruction Parameters](docs/PARAMETERS.md).

For more details on exports, see [Additional Commands](docs/Additional%20Commands.md).

## Outputs

Main results with `--export cloud chunks overview`:

```text
<OUTPUT_FOLDER>/
       ├── <TRAJECTORY_FILE>
       ├── prediction_c2w.txt
       ├── input_images.json
       └── exports/
              ├── reconstruction.ply
              ├── overview.png
              └── chunks/
                    ├── chunk_000.ply
                    └── …
```

Output files:

- `<TRAJECTORY_FILE>`: `prediction_kitti.txt`, the global camera trajectory for [Trajectory evaluation](#evaluation). Each row holds one frame’s 3×4 pose.
- `prediction_c2w.txt`: original 4×4 camera-to-world matrices, one row per frame.
- `input_images.json`: image paths in trajectory order.

In `exports/`:

- `reconstruction.ply`: colored point cloud of the whole scene.
- `overview.png`: scene preview with the camera path.
- `chunks/`: one colored point cloud per chunk.

## Evaluation

Compute Error from the saved trajectory:

```bash
embodied-eval trajectory "<OUTPUT_FOLDER>" "<GROUND_TRUTH_FILE>"
```

Example: KITTI Odometry (sequence 02, `image_2`):

```bash
embodied-eval trajectory outputs/kitti/02 ~/datasets/kitti/poses/02-image_2.txt
```

```text
outputs/
   └── kitti/
         └── 02/
              └── ate.zip
```

`ate.zip` → `stats.json` → `rmse` gives the ATE in meters.

For more details on trajectory evaluation, see [Evaluation Details](evaluation/README.md).

<p align="center">
  <a href="assets/kitti-00-02-08-trajectories.pdf">
    <img src="assets/kitti-00-02-08-trajectories.png" width="100%" alt="Ground-truth, Scal3R, and Embodied-VGGT camera trajectories for KITTI Odometry sequences 00, 02, and 08">
  </a>
  <br>
  <strong><em>Camera trajectory comparison: Embodied-VGGT vs Scal3R on KITTI Odometry sequences 00, 02, and 08.</em></strong>
</p>

## Acknowledgements

We thank the authors of [VGGT](https://github.com/facebookresearch/vggt), [Scal3R](https://github.com/zju3dv/Scal3R), [SALAD](https://github.com/serizba/salad), [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long), and [evo](https://github.com/MichaelGrupp/evo) for their open-source contributions.

This project is also supported by the State Key Laboratory of Human-Machine Hybrid Augmented Intelligence, Xi'an Jiaotong University (No. HMHAI-KF202502).

## Citation

If you use Embodied-VGGT in your research, please cite:

```bibtex
@article{chen2026embodiedvggt,
  title={Embodied-VGGT: Preserving Reliable Local Geometry for Long-Sequence Reconstruction},
  author={Han, Yiheng and Chen, Ziang and Fu, Zhuyong and Yin, Yiqing and Ma, Nan},
  journal={arXiv preprint arXiv:2611.33964},
  year={2026}
}
```
