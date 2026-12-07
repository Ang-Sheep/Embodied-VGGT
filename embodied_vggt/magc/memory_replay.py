from __future__ import annotations


from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint
from chunk_reconstruction.utils.base_utils import DotDict as dotdict


def _to_device(value: Any, device: str):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    return value


@dataclass
class ReplayPrediction:
    block_index: int
    frame_ids: list[int]
    selected_frame_ids: list[int]
    cam_map: torch.Tensor  # [1, S, 9 or more]
    dpt_map: torch.Tensor  # [1, S_selected, H, W, 1]
    dpt_confidence: torch.Tensor  # [1, S_selected, H, W, 1]
    xyz_map: torch.Tensor | None
    xyz_confidence: torch.Tensor | None
    cam_param_type: str
    inverse_camera: bool


def _apply_fast_weights(
    model,
    state: dict[str, Any],
    *,
    layer_index: int,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output: dict[int, torch.Tensor] | None = None,
):
    agg = model.agg_regator
    device = next(model.parameters()).device
    tokens = state["tokens"].to(device)
    pos = state["pos"].to(device) if state["pos"] is not None else None
    B, S, P, C = int(state["B"]), int(state["S"]), int(state["P"]), int(state["C"])
    if tokens.shape != (B, S * P, C):
        tokens = tokens.reshape(B, S * P, C)
    if pos is not None and pos.shape != (B, S * P, 2):
        pos = pos.reshape(B, S * P, 2)

    apply_order = [
        order._replace(use_cached=False)._replace(cache_last=False)
        for order in model.ttt_order[-1:]
    ]
    block = agg.global_blocks[layer_index]
    delta = block.ttt(
        tokens,
        pos,
        apply_order,
        dotdict(
            last_weights_test=[]
        ),  # private scratch cache, never the model's live cache
        tuple(),
        0,
        agg.block_token,
        w0_cache=weights[0],
        w1_cache=weights[1],
        w2_cache=weights[2],
        batch_size=B,
        S=S,
        P=P,
        C=C,
        patch_start_idx=agg.patch_start_idx,
    )
    tokens = tokens + delta

    if output is not None and layer_index in agg.intermediate_layer_idx:
        previous = output[layer_index].to(device)
        frame_tokens = previous[..., :C]
        global_tokens = tokens.view(B, S, P, C)
        output[layer_index] = torch.cat([frame_tokens, global_tokens], dim=-1)

    return {
        "tokens": tokens,
        "pos": pos,
        "B": B,
        "S": S,
        "P": P,
        "C": C,
    }


def _run_replay_layer(tokens, pos, feature, w0, w1, w2, model, index, B, S, P, C):
    state = dict(tokens=tokens, pos=pos, B=B, S=S, P=P, C=C)
    if w0 is None:
        output = {} if index == 23 else None
        state = model.agg_regator.forward_layer(
            index=index, output=output, keep_on_device=True,
            keep_output_on_device=True, frame_output_only=output is not None, **state
        )
    else:
        output = {index: feature} if feature is not None else None
        state = _apply_fast_weights(
            model, state, layer_index=index, weights=(w0, w1, w2), output=output
        )
    return state["tokens"], state["pos"], output[index] if output else None


def _replay_layer(model, state, index, weights=None, output=None):
    inputs = (state["tokens"], state["pos"], output[index] if output else None,
              *(weights if weights is not None else (None, None, None)),
              model, index, state["B"], state["S"], state["P"], state["C"])
    if torch.is_grad_enabled():
        tokens, pos, feature = checkpoint(_run_replay_layer, *inputs, use_reentrant=False)
    else:
        tokens, pos, feature = _run_replay_layer(*inputs)
    return {**state, "tokens": tokens, "pos": pos}, {index: feature} if feature is not None else None


def replay_last_feature(model, collector, block_index, w20, w23):
    device = next(model.parameters()).device
    state = _to_device(collector.materialize_layer20_pre_ttt(block_index), str(device))
    if state is None:
        raise RuntimeError(
            f"No layer-20 pre-TTT state captured for block {block_index}"
        )
    state, _ = _replay_layer(model, state, 20, weights=w20)
    for layer_index in (21, 22, 23):
        state = _to_device(state, str(device))
        state, output = _replay_layer(model, state, layer_index)
        if layer_index == 23:
            state, output = _replay_layer(model, state, 23, weights=w23, output=output)

    return output[23]


def replay_with_weights(
    model,
    collector,
    batch,
    *,
    block_index: int,
    w20: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    w23: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    selected_frame_ids: list[int],
    decode_xyz: bool = False,
    last_feature=None,
) -> ReplayPrediction:
    """Decode a chunk using the supplied runtime weights."""
    device = next(model.parameters()).device
    if last_feature is None:
        last_feature = replay_last_feature(model, collector, block_index, w20, w23)
    all_frame_ids = [int(value) for value in batch.src_inds[0].tolist()]
    missing = sorted(set(int(x) for x in selected_frame_ids) - set(all_frame_ids))
    if missing:
        raise ValueError(
            f"Requested frames {missing} are absent from block {block_index}"
        )
    selected_positions = [
        all_frame_ids.index(int(frame_id)) for frame_id in selected_frame_ids
    ]
    feature_state = collector.materialize_dpt_before_20(block_index)
    if set(feature_state) != {4, 11, 17}:
        raise RuntimeError(f"Block {block_index} lacks DPT base features 4/11/17")
    H, W = int(batch.meta.H[0].item()), int(batch.meta.W[0].item())
    cam_maps = model.cam_decoder({-1: last_feature}, final_only=True)
    cam_map = cam_maps[-1]

    count = len(selected_positions)
    first = selected_positions[0] if count else 0
    contiguous = selected_positions == list(range(first, first + count))
    positions = None if contiguous else torch.tensor(selected_positions, dtype=torch.long)

    def select(feature):
        if contiguous:
            selected = feature.narrow(1, first, count)
        else:
            selected = feature.index_select(1, positions.to(feature.device))
        return selected if feature.ndim == 5 else selected.to(device)

    selected_last = select(last_feature)
    selected_features = {23: selected_last, -1: selected_last}
    selected_features.update({key: select(value) for key, value in feature_state.items()})
    shape = batch.meta.rgb_shape if "rgb_shape" in batch.meta else batch.meta.rgb.shape
    image_shape = (shape[0], count, shape[-1], H, W)
    dpt_map, dpt_conf = model.dpt_decoder(
        selected_features,
        images=image_shape,
        patch_start_idx=model.agg_regator.patch_start_idx,
    )
    dpt_map = dpt_map[..., :H, :W, :]
    dpt_conf = dpt_conf[..., :H, :W, :]
    xyz_map, xyz_conf = (None, None)
    if decode_xyz:
        xyz_map, xyz_conf = model.xyz_decoder(
            selected_features,
            images=image_shape,
            patch_start_idx=model.agg_regator.patch_start_idx,
        )
        xyz_map = xyz_map[..., :H, :W, :]
        xyz_conf = xyz_conf[..., :H, :W, :]
    return ReplayPrediction(
        block_index=block_index,
        frame_ids=all_frame_ids,
        selected_frame_ids=[int(x) for x in selected_frame_ids],
        cam_map=cam_map,
        dpt_map=dpt_map,
        dpt_confidence=dpt_conf,
        xyz_map=xyz_map,
        xyz_confidence=xyz_conf,
        cam_param_type=batch.meta.cam_param_type[0],
        inverse_camera=not bool(batch.meta.use_world_coord[0].item()),
    )
