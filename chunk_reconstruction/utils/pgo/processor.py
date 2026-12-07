import os
import numpy as np
from typing import Union, List

from chunk_reconstruction.utils.pgo.submap import Submap
from chunk_reconstruction.utils.pgo.aligner import PointCloudAligner
from chunk_reconstruction.utils.pgo.submap_collection import SubmapCollection


class MapProcessor:
    """Align submaps and compose their global poses."""

    def __init__(
        self,
        align_mode: str = "sim3_wet",
        conf_percent: float | None = None,
        min_dpt_thres: float | None = None,
        max_dpt_thres: float | None = None,
        max_align_points_per_frame: int | None = None,
    ):
        self.n_submaps = 0
        self.submap_collection = SubmapCollection()

        self.align_mode = align_mode
        self.conf_percent = conf_percent
        self.min_dpt_thres = min_dpt_thres
        self.max_dpt_thres = max_dpt_thres
        self.max_align_points_per_frame = max_align_points_per_frame

    def align_submaps(
        self,
        prev_submap: Submap,
        curr_submap: Submap,
        update: bool = True,
        edge_type: str = "adjacent",
    ):
        if edge_type not in {"adjacent", "loop"}:
            raise ValueError(f"Invalid edge type: {edge_type}")
        prev_xyz, curr_xyz, prev_cnf, curr_cnf = prev_submap.find_overlap(curr_submap)

        if prev_xyz is None or curr_xyz is None:
            raise ValueError(
                f"No valid overlap between submaps {prev_submap.submap_id} "
                f"and {curr_submap.submap_id}"
            )

        aligner = PointCloudAligner(prev_xyz, curr_xyz, prev_cnf, curr_cnf)
        if self.align_mode == "se3":
            T_curr_to_prev, s, R, t = aligner.align_se3()  # (4, 4)
        elif self.align_mode == "sim3":
            T_curr_to_prev, s, R, t = aligner.align_sim3()  # (4, 4)
        elif self.align_mode == "sim3_wet":
            T_curr_to_prev, s, R, t = aligner.robust_weighted_align_sim3()  # (4, 4)
        else:
            raise ValueError(f"Invalid align mode: {self.align_mode}")

        del prev_xyz, curr_xyz, prev_cnf, curr_cnf, aligner

        if update:
            curr_submap.global_pose = prev_submap.global_pose @ T_curr_to_prev

        return s, R, t

    def add_submap(
        self,
        xyz: np.ndarray,
        dpt: np.ndarray,
        cnf: np.ndarray,
        msk: Union[np.ndarray, List[str]],
        file_name: List[Union[str, int]],
        save_path: str = None,
        conf_percent: float | None = None,
        min_dpt_thres: float | None = None,
        max_dpt_thres: float | None = None,
        max_align_points_per_frame: int | None = None,
        c2w: np.ndarray | None = None,
        image_shape: tuple[int, int] | None = None,
        update: bool = True,
        compute_alignment: bool = True,
        edge_type: str = "adjacent",
    ):
        """Register a submap."""
        conf_percent = self.conf_percent if conf_percent is None else conf_percent
        min_dpt_thres = self.min_dpt_thres if min_dpt_thres is None else min_dpt_thres
        max_dpt_thres = self.max_dpt_thres if max_dpt_thres is None else max_dpt_thres
        max_align_points_per_frame = (
            self.max_align_points_per_frame
            if max_align_points_per_frame is None
            else max_align_points_per_frame
        )

        curr_submap = Submap(
            self.n_submaps,
            xyz,
            dpt,
            cnf,
            msk,
            file_name,
            save_path,
            conf_percent,
            min_dpt_thres,
            max_dpt_thres,
            max_align_points_per_frame,
            c2w,
            image_shape,
        )
        self.submap_collection.add_submap(curr_submap)

        s, R, t = None, None, None
        if compute_alignment and self.n_submaps > 0:
            prev_submap = self.submap_collection.get_submap(self.n_submaps - 1)
            s, R, t = self.align_submaps(
                prev_submap,
                curr_submap,
                update,
                edge_type=edge_type,
            )

        self.n_submaps += 1

        return s, R, t

    def _align_pair(self, pair_index: int):
        """Compute pairwise alignment between consecutive submaps (thread-safe)."""
        prev = self.submap_collection.get_submap(pair_index)
        curr = self.submap_collection.get_submap(pair_index + 1)

        prev_xyz, curr_xyz, prev_cnf, curr_cnf = prev.find_overlap(curr)
        if prev_xyz is None or curr_xyz is None:
            raise ValueError(
                f"No valid overlap between submaps {pair_index} and {pair_index + 1}"
            )

        aligner = PointCloudAligner(prev_xyz, curr_xyz, prev_cnf, curr_cnf)
        if self.align_mode == "se3":
            T, s, R, t = aligner.align_se3()
        elif self.align_mode == "sim3":
            T, s, R, t = aligner.align_sim3()
        elif self.align_mode == "sim3_wet":
            T, s, R, t = aligner.robust_weighted_align_sim3()
        else:
            raise ValueError(f"Invalid align mode: {self.align_mode}")
        del prev_xyz, curr_xyz, prev_cnf, curr_cnf, aligner
        return pair_index, T, s, R, t

    def align_submaps_parallel(self, max_workers: int | None = None):
        """Align adjacent submaps and assemble their poses."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n = self.n_submaps
        if n <= 1:
            return []

        n_pairs = n - 1
        if max_workers is None:
            max_workers = min(n_pairs, os.cpu_count() or 4)

        results = [None] * n_pairs
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._align_pair, i): i for i in range(n_pairs)}
            for future in as_completed(futures):
                idx, T, s, R, t = future.result()
                results[idx] = (T, s, R, t)

        # Accumulate global poses in sequence order.
        norm_track = []
        for i, (T, s, R, t) in enumerate(results):
            prev = self.submap_collection.get_submap(i)
            curr = self.submap_collection.get_submap(i + 1)
            curr.global_pose = prev.global_pose @ T
            norm_track.append((s, R, t))

        return norm_track

    def save_pointclouds(self, save_path: str):
        os.makedirs(save_path, exist_ok=True)
        self.submap_collection.save_pointclouds(save_path)
