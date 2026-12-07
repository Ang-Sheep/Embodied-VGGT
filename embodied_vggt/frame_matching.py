import numpy as np


class FrameCorrespondenceError(ValueError):
    pass


def match_frame_rows(left, right):
    """Return row-index pairs by IDs while respecting row-aligned frame_ids.
    The canonical cache xyz rows align with frame_ids (the sampled/reordered order).
    orig_frame_ids is original chunk order and must never be used as a direct row map.
    """
    lid = np.asarray(left["frame_ids"], dtype=np.int64)
    rid = np.asarray(right["frame_ids"], dtype=np.int64)
    lo = np.asarray(left["orig_frame_ids"], dtype=np.int64)
    ro = np.asarray(right["orig_frame_ids"], dtype=np.int64)
    if len(set(lid.tolist())) != len(lid) or len(set(rid.tolist())) != len(rid):
        raise FrameCorrespondenceError("duplicate frame id")
    if set(lid.tolist()) != set(lo.tolist()) or set(rid.tolist()) != set(ro.tolist()):
        raise FrameCorrespondenceError("frame ID sets differ from orig IDs")
    lm = {int(x): i for i, x in enumerate(lid)}
    rm = {int(x): i for i, x in enumerate(rid)}
    shared = sorted(lm.keys() & rm.keys())
    # IDs are dataset sequence indexes. Each selected row resolves to that same global identity.
    return [(fid, lm[fid], rm[fid]) for fid in shared]
