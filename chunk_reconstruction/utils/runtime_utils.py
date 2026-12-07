import gc
import time

import numpy as np
import torch


_last_collection = 0.0

def scalarize(value):
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.item()
        return value.reshape(-1)[0].item()
    if isinstance(value, np.ndarray):
        return value.reshape(-1)[0].item()
    return value


def release_memory(device: str | None = None, *, force: bool = False):
    global _last_collection
    now = time.monotonic()
    if force or now - _last_collection >= 30.0:
        gc.collect()
        _last_collection = now
    if device and str(device).startswith("cuda") and torch.cuda.is_available():
        reserved = torch.cuda.memory_reserved(device)
        total = torch.cuda.get_device_properties(device).total_memory
        if force or reserved > 0.85 * total:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
