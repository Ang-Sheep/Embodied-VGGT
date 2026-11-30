<h1 align="center">Embodied-VGGT</h1>
<p align="center"><strong>Preserving Reliable Local Geometry for Long-Sequence Reconstruction</strong></p>
<p align="center">Yiheng Han, Ziang Chen, Zhuyong Fu, Yiqing Yin, Nan Ma<sup>*</sup></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.33964">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=flat&amp;logo=arxiv&amp;logoColor=b31b1b" alt="arXiv Paper" height="22">
  </a>
</p>

## Installation

Clone the repository and install the Conda environment:

```bash
git clone https://github.com/Ang-Sheep/Embodied-VGGT.git
cd Embodied-VGGT
bash scripts/install.sh
```

Activate the environment and download the required checkpoints:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate Embodied-VGGT
bash scripts/download_weights.sh
```

The model weights required to run Embodied-VGGT are downloaded to `data/checkpoints/` and verified by SHA-256. For CUDA and checkpoint setup, see the [Installation Guide](docs/INSTALLATION.md).

## Quick Start

Run Embodied-VGGT on a folder of ordered RGB images:

```bash
embodied-vggt \
  --images /path/to/images \
  --output outputs/sequence \
  --sequence 0 \
  --chunk-size 60 --overlap-size 30 --loop-size 60
```

Images must be in temporal order when sorted by filename (e.g., `000001.jpg`, `000002.jpg`). Use at least two images and a **new** output directory. For multi-chunk reconstruction, the overlap must contain at least three frames.

The three size arguments specify frames per chunk, shared frames between chunks, and the loop-closure window. Other useful options:

- `--device cuda:1`: use a different GPU (default: `cuda:0`).
- `--no-loop`: disable loop detection.
- `--state-dir /path/to/disk`: store temporary neural states on a selected disk.
- `--alignment-workers 1`: reduce parallel CPU alignment.

See the [Inference Guide](docs/INFERENCE.md#parameters) for all options and cache reuse.

## Dataset Inference

The repository includes launchers for the following datasets:

| Dataset | Script |
| --- | --- |
| KITTI Odometry | [`run_kitti.sh`](scripts/run_kitti.sh) |
| Virtual KITTI 1 | [`run_vkitti1.sh`](scripts/run_vkitti1.sh) |
| Virtual KITTI 2 | [`run_vkitti2.sh`](scripts/run_vkitti2.sh) |
| nuScenes | [`run_nuscenes.sh`](scripts/run_nuscenes.sh) |
| Waymo | [`run_waymo.sh`](scripts/run_waymo.sh) |

For example, run KITTI sequence `00`:

```bash
bash scripts/run_kitti.sh --root /path/to/kitti \
  --output outputs/kitti --sequences 00 \
  --chunk-size 60 --overlap-size 30 --loop-size 60
```

See the [Dataset Guide](docs/DATASETS.md#supported-datasets) for input layouts, camera options and batch inference.

## Outputs

The output directory contains estimated camera poses, chunk transforms, and reconstructed geometry:

```text
outputs/sequence/
├── prediction_kitti.txt   # Camera poses (3×4 per frame)
├── prediction_c2w.txt     # Camera-to-world transforms (4×4)
├── chunk_nodes.npz        # Chunk similarity transforms
├── frame_ownership.json   # Frame-to-chunk mapping
└── decoded_cache/         # Reconstructed geometry and chunk data
```

For dataset launchers, these results are saved under `<output>/<sequence>/reconstruction/`. See [Output Formats](docs/OUTPUTS.md) for the file layout and result readers.

## Acknowledgements

We thank the authors of [Scal3R](https://github.com/zju3dv/Scal3R), [VGGT](https://github.com/facebookresearch/vggt), [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long), [SALAD](https://github.com/serizba/salad), and [LaCT](https://github.com/a1600012888/LaCT) for their open-source contributions.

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

## License

Original Embodied-VGGT contributions are released under [PRL v1.0](docs/licenses/Embodied-VGGT-PRL.txt). Third-party components retain their respective terms; see [LICENSE](LICENSE) and [third-party notices](docs/ATTRIBUTION.md).
