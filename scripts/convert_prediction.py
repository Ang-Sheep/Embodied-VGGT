#!/usr/bin/env python3
"""Convert Embodied-VGGT 16-column C2W output to rigid 12-column KITTI format."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embodied_vggt.pose_io import convert_file

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("target", type=Path)
a = p.parse_args()
convert_file(a.source, a.target)
