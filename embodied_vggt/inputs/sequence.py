"""Sequence records, ordered images, and input staging."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Frame:
    path: Path
    timestamp_us: int | None = None


@dataclass(frozen=True)
class Sequence:
    name: str
    frames: tuple[Frame, ...]

    @property
    def sampling_id(self) -> int:
        scene = self.name.split("/")[0]
        match = re.fullmatch(r"(?:Scene|scene-)?(\d+)", scene)
        if match:
            return int(match.group(1))
        return int.from_bytes(hashlib.sha256(self.name.encode()).digest()[:4], "big")


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]


def folders(root, pattern="*"):
    return sorted(
        (p for p in root.glob(pattern) if p.is_dir()), key=lambda p: natural_key(p.name)
    )


def image_frames(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    files = sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda p: natural_key(p.name),
    )
    return tuple(Frame(p.resolve()) for p in files)


def select_names(names, requested):
    names = sorted(names, key=natural_key)
    for name in names:
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid sequence name: {name!r}")
    if requested is None:
        return names
    if len(requested) != len(set(requested)):
        raise ValueError("Sequence names must be unique")
    missing = set(requested) - set(names)
    if missing:
        raise ValueError(
            f"Unknown sequences: {', '.join(sorted(missing))}; "
            "use --list-sequences to see available names"
        )
    return requested


def validate_frames(sequence):
    if len(sequence.frames) < 2:
        raise ValueError(f"{sequence.name}: at least two RGB frames are required")
    seen = set()
    for frame in sequence.frames:
        path = frame.path
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{sequence.name}: missing or empty image: {path}")
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"{sequence.name}: unsupported image extension: {path}")
        if path in seen:
            raise ValueError(f"{sequence.name}: repeated image path: {path}")
        seen.add(path)


def stage_sequence(sequence, directory, sampling_id):
    images = directory / "images"
    images.mkdir(parents=True)
    mapping = []
    for index, frame in enumerate(sequence.frames):
        name = f"{index:08d}{frame.path.suffix.lower()}"
        (images / name).symlink_to(frame.path)
        item = {"frame_id": index, "image": name, "source": str(frame.path)}
        if frame.timestamp_us is not None:
            item["timestamp_us"] = frame.timestamp_us
        mapping.append(item)
    record = {"sequence": sequence.name, "sampling_id": sampling_id, "frames": mapping}
    (directory / "frames.json").write_text(json.dumps(record, indent=2) + "\n")
    return images
