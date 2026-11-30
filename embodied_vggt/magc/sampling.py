from __future__ import annotations

import hashlib


def reference_partition(physical_frame_id: int, seed: int = 0) -> str:
    payload = f"magc-split-v1:{seed}:{int(physical_frame_id)}".encode("ascii")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 100
    if value < 40:
        return "fit"
    if value < 60:
        return "guard"
    return "unused"
