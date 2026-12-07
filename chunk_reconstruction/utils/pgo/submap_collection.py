import os

from chunk_reconstruction.utils.data_utils import export_pts


class SubmapCollection:
    """Store reconstructed submaps and export their transformed points."""

    def __init__(self):
        self.submaps = {}

    def add_submap(self, submap):
        self.submaps[submap.submap_id] = submap

    def get_submap(self, submap_id):
        return self.submaps[submap_id]

    def save_ply(self, points, output_path):
        export_pts(points[:, :3], filename=output_path)

    def save_pointclouds(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        for key, submap in self.submaps.items():
            global_cloudpoints = submap.get_global_xyz()
            self.save_ply(global_cloudpoints, f"{output_path}/{key}.ply")

