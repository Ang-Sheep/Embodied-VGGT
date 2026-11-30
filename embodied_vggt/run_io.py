"""Read ordered inputs and write reconstruction metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        first = handle.read(256 << 10)
        digest.update(first)
        if len(first) == 256 << 10:
            buffer = memoryview(bytearray(1 << 20))
            while size := handle.readinto(buffer):
                digest.update(buffer[:size])
    return digest.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(
            obj,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
        )
        + "\n"
    )
    temp.replace(path)


def images_in(path):
    from scal3r.utils.image_utils import collect_image_paths

    return [Path(p) for p in collect_image_paths(str(path), "*.png,*.jpg,*.jpeg,*.bmp")]
