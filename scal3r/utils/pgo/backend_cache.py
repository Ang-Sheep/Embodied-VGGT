"""Decoded chunk geometry and alignment graph cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

import numpy as np

from embodied_vggt.run_io import sha as _sha256


BACKEND_CACHE_VERSION = 3


def image_records(paths) -> list[dict[str, Any]]:
    return [
        {
            "physical_frame_id": i,
            "file": str(Path(path).resolve()),
            "sha256": _sha256(Path(path)),
        }
        for i, path in enumerate(paths)
    ]


class BackendCacheWriter:
    def __init__(self, root: str, metadata: dict[str, Any]):
        self.root = Path(root).expanduser().resolve()
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty backend cache: {self.root}"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest: dict[str, Any] = {
            "cache_version": BACKEND_CACHE_VERSION,
            "cache_root": str(self.root),
            "blocks": [],
            **metadata,
        }

    def save_block(
        self,
        block_index: int,
        *,
        xyz: np.ndarray,
        dpt: np.ndarray,
        confidence: np.ndarray,
        mask: np.ndarray,
        frame_ids: np.ndarray,
        orig_frame_ids: np.ndarray,
        local_c2w: np.ndarray,
        intrinsics: np.ndarray,
        overlap_size: int,
        image_shape: tuple[int, int],
        is_loop: bool,
        relation: Any = None,
    ) -> None:
        filename = f"block_{block_index:03d}.npz"
        path = self.root / filename
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite backend cache block: {path}")

        arrays = {
            "xyz": np.ascontiguousarray(xyz),
            "dpt": np.ascontiguousarray(dpt),
            "confidence": np.ascontiguousarray(confidence),
            "mask": np.ascontiguousarray(mask),
            "frame_ids": np.asarray(frame_ids, dtype=np.int64),
            "orig_frame_ids": np.asarray(orig_frame_ids, dtype=np.int64),
            "local_c2w": np.ascontiguousarray(local_c2w),
            "intrinsics": np.ascontiguousarray(intrinsics),
            "overlap_size": np.asarray(int(overlap_size), dtype=np.int64),
            "image_shape": np.asarray(image_shape, dtype=np.int64),
            "is_loop": np.asarray(bool(is_loop), dtype=np.bool_),
        }
        np.savez(path, **arrays)
        self.manifest["blocks"].append(
            {
                "index": int(block_index),
                "file": filename,
                "is_loop": bool(is_loop),
                "relation": relation,
                "frames": int(len(frame_ids)),
                "shapes": {key: list(value.shape) for key, value in arrays.items()},
                "dtypes": {key: str(value.dtype) for key, value in arrays.items()},
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
        )

    def save_graph(self, adjacent_track, loop_track, global_track) -> None:
        """Save the computed Sim(3) edges and chunk transforms."""
        path = self.root / "graph.npz"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite backend graph cache: {path}")

        def unpack(track):
            if not track:
                return (
                    np.empty((0,), dtype=np.float32),
                    np.empty((0, 3, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.float32),
                )
            scales, rotations, translations = zip(*track)
            return np.asarray(scales), np.asarray(rotations), np.asarray(translations)

        adj_s, adj_R, adj_t = unpack(adjacent_track)
        if loop_track:
            loop_i, loop_j, loop_values = zip(*loop_track)
            loop_s, loop_R, loop_t = unpack(loop_values)
            loop_i = np.asarray(loop_i, dtype=np.int64)
            loop_j = np.asarray(loop_j, dtype=np.int64)
        else:
            loop_i = np.empty((0,), dtype=np.int64)
            loop_j = np.empty((0,), dtype=np.int64)
            loop_s, loop_R, loop_t = unpack([])

        global_track = np.asarray(global_track)
        np.savez_compressed(
            path,
            adjacent_scales=adj_s,
            adjacent_rotations=adj_R,
            adjacent_translations=adj_t,
            loop_source_nodes=loop_i,
            loop_target_nodes=loop_j,
            loop_scales=loop_s,
            loop_rotations=loop_R,
            loop_translations=loop_t,
            backend_global_c2w=global_track,
        )
        self.manifest["graph_file"] = path.name
        self.manifest["graph_sha256"] = _sha256(path)
        self.manifest["graph_contract"] = (
            "exact in-memory backend edges and post-PGO chunk C2W"
        )

    def finalize(self, **metadata: Any) -> Path:
        self.manifest.update(metadata)
        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite cache manifest: {manifest_path}"
            )
        manifest_path.write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest_path


class BackendCache:
    def __init__(self, root: str, verify_hashes: bool = False):
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Backend cache manifest not found: {manifest_path}"
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = int(self.manifest.get("cache_version", -1))
        if version != BACKEND_CACHE_VERSION:
            raise ValueError(
                f"Unsupported backend cache version {version}; expected {BACKEND_CACHE_VERSION}"
            )
        self.blocks = sorted(self.manifest["blocks"], key=lambda item: item["index"])
        if not self.blocks or [int(e["index"]) for e in self.blocks] != list(
            range(len(self.blocks))
        ):
            raise ValueError(
                "Backend cache block indices must be consecutive from zero"
            )
        if verify_hashes:
            def verify(entry):
                path = self.file_path(entry["file"])
                if _sha256(path) != entry["sha256"]:
                    raise ValueError(f"Backend cache checksum mismatch: {path}")

            with ThreadPoolExecutor(max_workers=min(4, len(self.blocks))) as pool:
                for _ in pool.map(verify, self.blocks):
                    pass

    def file_path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Invalid backend cache file: {name}")
        return path

    def load_graph(self) -> dict[str, np.ndarray]:
        path = self.file_path(self.manifest["graph_file"])
        if _sha256(path) != self.manifest["graph_sha256"]:
            raise ValueError("Backend cache graph checksum mismatch")
        with np.load(path, allow_pickle=False) as payload:
            graph = {key: payload[key] for key in payload.files}
        n_nodes = len(self.normal_entries)
        for prefix, count in (
            ("adjacent", n_nodes - 1),
            ("loop", len(graph["loop_scales"])),
        ):
            for field, tail in (
                ("scales", ()),
                ("rotations", (3, 3)),
                ("translations", (3,)),
            ):
                array = graph[f"{prefix}_{field}"]
                if array.shape != (count, *tail) or not np.isfinite(array).all():
                    raise ValueError(f"Invalid cached {prefix} {field}")
            if np.any(graph[f"{prefix}_scales"] <= 0):
                raise ValueError(f"Nonpositive cached {prefix} scale")
        for field in ("loop_source_nodes", "loop_target_nodes"):
            nodes = graph[field]
            if (
                nodes.shape != graph["loop_scales"].shape
                or not np.issubdtype(nodes.dtype, np.integer)
                or np.any((nodes < 0) | (nodes >= n_nodes))
            ):
                raise ValueError(f"Invalid cached {field}")
        if np.any(graph["loop_source_nodes"] == graph["loop_target_nodes"]):
            raise ValueError("Cached loop edge connects a node to itself")
        return graph

    def load_block(self, block_index: int) -> dict[str, np.ndarray]:
        entry = next(
            (item for item in self.blocks if int(item["index"]) == int(block_index)),
            None,
        )
        if entry is None:
            raise KeyError(f"Backend cache has no block {block_index}")
        path = self.file_path(entry["file"])
        with np.load(path, allow_pickle=False) as payload:
            return {key: payload[key] for key in payload.files}

    @property
    def normal_entries(self) -> list[dict[str, Any]]:
        return [entry for entry in self.blocks if not entry["is_loop"]]

