"""Evaluate fixed-reference losses and share the base replay across partitions."""

from __future__ import annotations

from collections import defaultdict

import torch

from chunk_reconstruction.utils.offload_utils import materialize_payload
from .geometry_loss import _global_counts, _total_from_sums, observation_differences, side_loss_sums
from .memory_replay import replay_last_feature, replay_with_weights
from .sampling import reference_partition


def _selected_frame_ids(pair, split):
    ids = {ref.frame_id for ref in pair.shape if reference_partition(ref.frame_id, pair.seed) == split}
    for ref in pair.motion:
        if reference_partition(ref.frame_u, pair.seed) == split:
            ids.update((ref.frame_u, ref.frame_v))
    return ids


class _Partition:
    def __init__(self, bank, split, weights, differentiate):
        self.split = split
        self.counts = _global_counts(bank, split)
        self.by_block = defaultdict(list)
        for edge, pair in bank.pairs.items():
            ids = _selected_frame_ids(pair, split)
            if ids:
                self.by_block[pair.block_i].append((edge, pair, "i", ids))
                self.by_block[pair.block_j].append((edge, pair, "j", ids))

        self.totals = {key: weights[0].new_zeros((), dtype=torch.float32) for key in self.counts}
        self.gradients = tuple(torch.zeros_like(w) for w in weights) if differentiate else ()
        self.pending = {}
        self.diff_sums = {"shape_abs": 0.0, "motion_abs": 0.0}
        self.diff_counts = dict.fromkeys(self.diff_sums, 0)
        self.active_pairs = 0

    def add_block(self, overlaps, prediction, image_shape, weights, beta_motion, beta_keep, huber_delta):
        block_sums = {key: torch.zeros_like(value) for key, value in self.totals.items()}
        supported = False
        for edge, pair, side, _ in overlaps:
            sums, hits, observed = side_loss_sums(
                prediction, pair, side, self.split, image_shape, huber_delta
            )
            active = any(hits.values()) and any(term.requires_grad for term in sums.values())
            supported |= active
            if side == "i" and (not self.gradients or active):
                self.active_pairs += 1
            for key, term in sums.items():
                block_sums[key] = block_sums[key] + term
            observed = {key: [v.detach() for v in values] for key, values in observed.items()}
            if edge in self.pending:
                residuals = observation_differences(self.pending.pop(edge), observed)
                for key, values in residuals.items():
                    if values:
                        for value in torch.stack(values).cpu().tolist():
                            self.diff_sums[key] += value
                        self.diff_counts[key] += len(values)
            else:
                self.pending[edge] = observed

        if self.gradients and supported:
            loss, _ = _total_from_sums(block_sums, self.counts, beta_motion, beta_keep, return_log=False)
            for total, grad in zip(self.gradients, torch.autograd.grad(loss, weights)):
                total.add_(grad.detach())
        for key, value in block_sums.items():
            self.totals[key].add_(value.detach())

    def report(self, beta_motion, beta_keep):
        loss, terms = _total_from_sums(self.totals, self.counts, beta_motion, beta_keep)
        log = {
            "split": self.split, "active_pairs": self.active_pairs, "effective_counts": self.counts,
            "loss": terms, "loss_total": float(loss),
            "shape_cross_block_abs_mean": self.diff_sums["shape_abs"] / max(1, self.diff_counts["shape_abs"]),
            "motion_cross_block_norm_mean": self.diff_sums["motion_abs"] / max(1, self.diff_counts["motion_abs"]),
        }
        if self.gradients:
            norms = [float(torch.linalg.vector_norm(g)) for g in self.gradients]
            log.update(gradient_norms=norms, gradient_norm=sum(n*n for n in norms)**0.5)
        return log


def _evaluate(model, collector, batches, weights20, weights23, partitions, beta_motion, beta_keep, huber_delta, on_block=None):
    for index in sorted(set().union(*(part.by_block for part in partitions))):
        batch = materialize_payload(batches[index])
        image_shape = int(batch.meta.H[0]), int(batch.meta.W[0])
        need_gradient = any(part.gradients and index in part.by_block for part in partitions)
        with torch.set_grad_enabled(need_gradient):
            feature = replay_last_feature(model, collector, index, weights20, weights23)
        active = [part for part in partitions if index in part.by_block]
        for part in active:
            overlaps = part.by_block[index]
            ids = sorted(set().union(*(frames for _, _, _, frames in overlaps)))
            with torch.set_grad_enabled(bool(part.gradients)):
                pred = replay_with_weights(
                    model, collector, batch, block_index=index, w20=weights20, w23=weights23,
                    last_feature=feature if part.gradients else feature.detach(), selected_frame_ids=ids,
                )
                if part is active[-1] and on_block is None:
                    del feature
                part.add_block(overlaps, pred, image_shape, weights20, beta_motion, beta_keep, huber_delta)
            del pred
        if on_block is not None:
            on_block(index, batch, feature, weights20, weights23)
            del feature
        del batch


def base_geometry_losses(model, collector, batches, bank, weights20, weights23, *,
                         beta_motion=0.5, beta_keep=1.0, huber_delta=0.05):
    fit = _Partition(bank, "fit", weights20, True)
    guard = _Partition(bank, "guard", weights20, False)
    _evaluate(model, collector, batches, weights20, weights23, (guard, fit), beta_motion, beta_keep, huber_delta)
    return fit.gradients, fit.report(beta_motion, beta_keep), guard.report(beta_motion, beta_keep)


def accumulated_geometry_gradient(model, collector, batches, bank, weights20, weights23, *,
                                  split="fit", beta_motion=0.5, beta_keep=1.0, huber_delta=0.05):
    part = _Partition(bank, split, weights20, True)
    _evaluate(model, collector, batches, weights20, weights23, (part,), beta_motion, beta_keep, huber_delta)
    return part.gradients, part.report(beta_motion, beta_keep)


@torch.no_grad()
def compute_partition_loss(model, collector, batches, bank, weights20, weights23, *,
                           split, beta_motion=0.5, beta_keep=1.0, huber_delta=0.05, on_block=None):
    part = _Partition(bank, split, weights20, False)
    _evaluate(model, collector, batches, weights20, weights23, (part,), beta_motion, beta_keep, huber_delta, on_block)
    return part.report(beta_motion, beta_keep)
