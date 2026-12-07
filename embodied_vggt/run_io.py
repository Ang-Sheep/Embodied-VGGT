"""Read ordered inputs and write reconstruction metadata."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from functools import lru_cache
from glob import escape, glob

import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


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


@lru_cache(maxsize=4)
def _checkpoint_digest(path, signature):
    return sha(path)


def checkpoint_sha(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return _checkpoint_digest(path, signature)


def image_records(paths):
    return [{"physical_frame_id": i, "file": str(Path(p).absolute()), "sha256": sha(p)}
            for i, p in enumerate(paths)]


def image_order(path):
    stem = path.stem
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", stem):
        return 0, Decimal(stem), path.name
    parts = re.split(r"([0-9]+)", stem.casefold())
    return 1, tuple(int(part) if i % 2 else part for i, part in enumerate(parts)), path.name


def images_in(path):
    files = sorted(
        (p for p in Path(path).iterdir()
         if not p.name.startswith(".") and p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()),
        key=image_order,
    )
    if not files:
        raise FileNotFoundError(f"No RGB images found in {path}")
    return files


def collect_image_paths(input_dir, image_patterns):
    if image_patterns is None:
        return [str(p) for p in images_in(input_dir)]
    directory = escape(str(input_dir))
    matched = set()
    for pattern in image_patterns.split(","):
        if pattern.strip():
            matched.update(glob(f"{directory}/{pattern.strip()}"))
    if not matched:
        raise FileNotFoundError(f"No images found in {input_dir} with patterns: {image_patterns}")
    return sorted(matched, key=lambda name: image_order(Path(name)))
