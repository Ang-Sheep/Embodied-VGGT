#!/usr/bin/env bash
set -euo pipefail
embodied_release_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$embodied_release_root/data/checkpoints"
download_python="$embodied_release_root/.venv/bin/python"
if [[ ! -x "$download_python" ]]; then
  download_python=python
fi
"$download_python" - "$embodied_release_root" <<'PY'
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

root = Path(sys.argv[1])
expected = json.loads((root / "configs/checkpoint_expected_sha256.json").read_text())
destination = root / "data/checkpoints"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


for name in ("scal3r.pt", "dino_salad.ckpt"):
    path = destination / name
    checksum = expected[name]
    if path.is_file() and sha256(path) == checksum:
        print(f"Verified existing {name}", flush=True)
        continue
    with TemporaryDirectory(prefix=".download-", dir=destination) as staging:
        candidate = Path(staging) / name
        if name == "scal3r.pt":
            command = [
                "hf", "download", "xbillowy/Scal3R", name,
                "--repo-type", "model", "--local-dir", staging,
            ]
        else:
            command = [
                "curl", "--fail", "--location", "--retry", "3",
                "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt",
                "--output", str(candidate),
            ]
        if shutil.which(command[0]) is None and shutil.which("conda"):
            command = ["conda", "run", "--no-capture-output", "-n", "Embodied-VGGT", *command]
        subprocess.run(command, check=True)
        if sha256(candidate) != checksum:
            raise SystemExit(f"Checkpoint SHA256 mismatch: {name}")
        candidate.replace(path)
    print(f"Verified {name}", flush=True)
PY
