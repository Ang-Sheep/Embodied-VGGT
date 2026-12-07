# Third-Party Notices

Original Embodied-VGGT contributions use the [Project Registration License v1.0](licenses/Embodied-VGGT-PRL.txt) and its [registration form](https://docs.google.com/forms/d/e/1FAIpQLSdq7S3Vd0AZgw0xoc33Igl0-pr5Sc1chUvX8eYPsj4Lf-4qWg/viewform). Included third-party components retain their original copyright and license terms.

| Included source | Upstream | License / notice |
| --- | --- | --- |
| Scal3R-derived frontend, chunk pipeline and utilities in `chunk_reconstruction/` | [Scal3R](https://github.com/zju3dv/Scal3R) | [Scal3R PRL](licenses/Scal3R.txt) |
| VGGT aggregator and prediction heads under `chunk_reconstruction/utils/vggt/` | [VGGT](https://github.com/facebookresearch/vggt) | [VGGT license](licenses/VGGT.txt) |
| `attention.py`, `block.py`, `drop_path.py`, `layer_scale.py`, `mlp.py`, `patch_embed.py`, `rope.py`, `swiglu_ffn.py`, `vision_transformer.py` under `chunk_reconstruction/utils/vggt/layers/` | [VGGT/DINOv2-derived layers](https://github.com/facebookresearch/vggt) | [Apache 2.0](licenses/Apache-2.0.txt) and file headers |
| SALAD aggregator, backbone wrapper and helper under `chunk_reconstruction/utils/loop/models/` | [SALAD](https://github.com/serizba/salad) | [GPL v3](licenses/SALAD.txt) |
| `log_otp_solver` and `get_matching_probs` in the SALAD aggregator | [OpenGlue](https://github.com/ucuapps/OpenGlue) | [MIT](licenses/OpenGlue.txt) |
| `chunk_reconstruction/utils/loop/optimizer.py` and `chunk_reconstruction/utils/loop/fastloop/solve_python.py` | [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long) | [VGGT license](licenses/VGGT.txt) |
| Relevant fast-weight routines in `chunk_reconstruction/utils/ttt_utils.py` | [Scal3R](https://github.com/zju3dv/Scal3R), [LaCT](https://github.com/a1600012888/LaCT), [Moonlight](https://github.com/MoonshotAI/Moonlight), [Muon](https://github.com/KellerJordan/Muon) | [Scal3R PRL](licenses/Scal3R.txt), [LaCT MIT](licenses/LaCT.txt), [Moonlight MIT](licenses/Moonlight.txt), [Muon MIT](licenses/Muon.txt) for their respective portions |
| `modulate` helper cited in `chunk_reconstruction/utils/vggt/heads/camera_head.py` | [DiT](https://github.com/facebookresearch/DiT) | [CC BY-NC 4.0](licenses/DiT.txt) notice for the cited source |

Source file headers and copyright notices remain in place. The table identifies applicable portions of mixed-source files rather than assigning a single license to entire directories.

The reconstruction and loop-retrieval weights are published by [Scal3R](https://huggingface.co/xbillowy/Scal3R) and [SALAD](https://github.com/serizba/salad/releases/tag/v1.0.0), respectively. Upstream license texts remain in [`docs/licenses/`](licenses/) and are included with source distributions.
