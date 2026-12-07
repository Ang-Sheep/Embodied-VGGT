#!/usr/bin/env bash
set -euo pipefail
embodied_release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required" >&2
  exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -Fxq 'Embodied-VGGT'; then
  conda env create -f "$embodied_release_root/environment.yml"
fi
conda env config vars set -n Embodied-VGGT PYTHONNOUSERSITE=1
conda activate Embodied-VGGT
python -m pip install --upgrade pip setuptools wheel
# Override TORCH_WHEEL_INDEX if a different CUDA or CPU wheel is required.
embodied_torch_index="${TORCH_WHEEL_INDEX:-https://download.pytorch.org/whl/cu126}"
python -m pip install --index-url "$embodied_torch_index" 'torch==2.13.0' 'torchvision==0.28.0'
python -m pip install -e "$embodied_release_root"
score_env="$embodied_release_root/.venv"
if [[ ! -x "$score_env/bin/python" ]]; then
  python -m venv "$score_env"
fi
"$score_env/bin/python" -m pip install -r "$embodied_release_root/requirements-eval.txt"
python -m embodied_vggt.run --help
