"""Discover KITTI, Virtual KITTI, and exported Waymo sequences."""

from __future__ import annotations

from pathlib import Path

from embodied_vggt.inputs.sequence import Sequence, folders, image_frames, select_names


def folder_sequences(args):
    root = args.root
    paths = {}
    if args.dataset == "kitti":
        root = root / "sequences" if (root / "sequences").is_dir() else root
        paths = {p.name: p / args.camera for p in folders(root) if p.name.isdigit()}
    elif args.dataset == "vkitti1":
        if (root / "vkitti_1.3.1_rgb").is_dir():
            root = root / "vkitti_1.3.1_rgb"
        for scene in folders(root):
            if scene.name.isdigit():
                for variant in folders(scene):
                    paths[f"{scene.name}/{variant.name}"] = variant
    elif args.dataset == "vkitti2":
        for scene in folders(root, "Scene*"):
            for variant in folders(scene):
                paths[f"{scene.name}/{variant.name}"] = (
                    variant / "frames" / "rgb" / args.camera
                )
    else:
        subdir = Path(args.image_subdir)
        if subdir.is_absolute() or ".." in subdir.parts:
            raise ValueError(
                "--image-subdir must be a relative path inside each segment"
            )
        paths = {p.name: p / subdir for p in folders(root) if (p / subdir).is_dir()}
    return [
        Sequence(name, image_frames(paths[name]))
        for name in select_names(paths, args.sequences)
    ]
