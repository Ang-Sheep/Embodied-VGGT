#!/usr/bin/env bash
set -euo pipefail
embodied_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$embodied_root${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m embodied_vggt.datasets nuscenes "$@"
