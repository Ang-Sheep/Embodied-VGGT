import numpy as np
from chunk_reconstruction.utils.pgo.aligner import PointCloudAligner


def fit_sim3(src, tgt, cs, ct):
    """Align source overlap points to target points with confidence weights."""
    al = PointCloudAligner(
        tgt.astype(np.float32, copy=False),
        src.astype(np.float32, copy=False),
        ct.astype(np.float32, copy=False),
        cs.astype(np.float32, copy=False),
    )
    T, s, R, t = al.robust_weighted_align_sim3(
        conf_thres=0.1, delta=0.1, max_iters=5, exit_thres=1e-9
    )
    return float(s), np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)


def fit_overlap_similarity(frames):
    """Fit one Sim(3) transform from the selected overlap frames."""
    return fit_sim3(
        np.concatenate([x["selected_source"] for x in frames]),
        np.concatenate([x["selected_target"] for x in frames]),
        np.concatenate([x["selected_source_confidence"] for x in frames]),
        np.concatenate([x["selected_target_confidence"] for x in frames]),
    )
