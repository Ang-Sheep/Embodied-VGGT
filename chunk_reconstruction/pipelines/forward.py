"""Execute the neural layers, native memory adaptation, and decoders."""


import torch
from einops import rearrange

from chunk_reconstruction.utils.data_utils import to_cuda
from chunk_reconstruction.utils.base_utils import DotDict as dotdict
from chunk_reconstruction.utils.console_utils import tqdm
from chunk_reconstruction.utils.runtime_utils import release_memory
from chunk_reconstruction.utils.offload_utils import (
    clear_dpt_state,
    materialize_payload,
    keep_batch_geometry,
    materialize_tensor_dict,
    offload_output_block,
    persist_dpt_state,
    remove_payload,
    should_release_runtime_state,
    store_agg_state,
)
from embodied_vggt.magc.memory_state import NativeStateCollector
from embodied_vggt.magc.refinement import _apply_magc_refinement


def collect_intermediate_layers(model, start_index: int) -> list[int]:
    return [
        start_index + offset
        for offset in range(model.agg_regator.aa_block_size)
        if start_index + offset in model.agg_regator.intermediate_layer_idx
    ]


def layer_stages(aggregator):
    last = aggregator.aa_block_num - 1
    boundaries = {last}
    if aggregator.frame_use_ttt or aggregator.global_use_ttt:
        boundaries.update(aggregator.ttt_layer_idx)
    start = 0
    for end in sorted(boundaries):
        if start <= end <= last:
            yield range(start, end + 1)
            start = end + 1


def _accumulate_ttt(aggregator, layer, state, order, totals):
    with torch.amp.autocast("cuda", enabled=False):
        gradients = aggregator.ttt_gradient(index=layer, ttt_order=order, **state)
        if totals is None:
            return gradients
        for total, gradient in zip(totals, gradients):
            total.add_(gradient)
        return totals


def _apply_ttt(aggregator, layer, state, order, weights, features):
    with torch.amp.autocast("cuda", enabled=False):
        return aggregator.ttt_apply(
            index=layer, ttt_order=order, w0=weights[0], w1=weights[1],
            w2=weights[2], output=features, keep_on_device=True, **state,
        )


def _encode_block(aggregator, images, frame_ids, previous, device):
    missing = [i for i, fid in enumerate(frame_ids) if fid not in previous]
    if len(missing) == len(frame_ids):
        patches = aggregator.encode_patches(images.to(device))
    else:
        by_frame = dict(previous)
        if missing:
            unseen = images[:, missing].to(device)
            encoded = aggregator.encode_patches(unseen)
            by_frame.update((frame_ids[i], row) for i, row in zip(missing, encoded.unbind(0)))
        patches = torch.stack([by_frame[fid] for fid in frame_ids])
    state = aggregator.prepare(images, patch_tokens=patches, keep_on_device=True)
    return state, dict(zip(frame_ids, patches.unbind(0)))


def forward(
    model,
    batches,
    args,
    collector: NativeStateCollector | None = None,
):
    output = [None for _ in range(len(batches))]

    batch0 = materialize_payload(batches[0])
    B, S = batch0.meta.rgb.shape[:2]
    H, W = batch0.meta.H[0].item(), batch0.meta.W[0].item()
    N = len(batches)
    del batch0
    assert B == 1, (
        f"[ERROR] this implementation only supports B=1 for sequential inference, got B={B}."
    )

    agg_state_refs = [None for _ in range(len(batches))]
    dpt_state_refs = [dict() for _ in range(len(batches))]
    if collector is not None:
        collector.allocate(N)
    dpt_layer_set = set(model.agg_regator.intermediate_layer_idx)

    aggregator = model.agg_regator
    grad_order = [model.ttt_order[0]._replace(use_cached=False, cache_last=False)] if model.ttt_order else []
    apply_order = [model.ttt_order[-1]._replace(use_cached=False, cache_last=False)] if model.ttt_order else []
    ttt_layers = set(aggregator.ttt_layer_idx) if aggregator.frame_use_ttt or aggregator.global_use_ttt else set()
    project_depth = (collector is not None and torch.device(args.device).type == "cuda"
                     and args.offload_dpt_state and args.backend_cache
                     and not (args.use_xyz_align or args.save_xyz or args.test_use_amp))
    frozen_layers = set(model.dpt_decoder.intermediate_layer_idx[:-1])
    final_layer = aggregator.aa_block_num - 1
    replay_final_attention = (
        project_depth and aggregator.aa_block_size == 1
        and tuple(aggregator.aa_order) == ("frame", "global")
        and final_layer in ttt_layers and final_layer in dpt_layer_set
    )

    def save_features(b, features, pending_ttt=False):
        if project_depth and not pending_ttt:
            for layer in features.keys() & frozen_layers:
                features[layer] = model.dpt_decoder.project_frozen_frames(
                    features[layer], layer, aggregator.patch_start_idx, H, W
                )
        features = {layer: value.cpu() for layer, value in features.items()}
        persist_dpt_state(features, dpt_state_refs[b], args, b)

    def apply_previous(b, state, layer, weights, features=None):
        if features is None and layer in dpt_layer_set:
            raw = materialize_payload(dpt_state_refs[b][layer])
            features = {layer: raw.to(args.device)}
        state = _apply_ttt(aggregator, layer, state, apply_order, weights, features)
        return state, features

    previous_layer, weights = None, None
    previous_patches = {}
    pbar = tqdm(total=aggregator.aa_block_num, desc="Forward aggregator")
    for stage in layer_stages(aggregator):
        boundary = stage.stop - 1
        totals = None
        for b, batch_ref in enumerate(batches):
            if stage.start == 0:
                batch = materialize_payload(batch_ref)
                rgb = rearrange(batch.meta.rgb, "b n (h w) c -> b n c h w", h=H, w=W)
                if collector is None:
                    state = aggregator.prepare(rgb.to(args.device), keep_on_device=True)
                else:
                    state, previous_patches = _encode_block(
                        aggregator, rgb, batch.src_inds[0].tolist(), previous_patches, args.device
                    )
                if args.offload_batches and args.cleanup_offload and not args.save_xyz:
                    batches[b] = keep_batch_geometry(batch, batch_ref)
                del batch, rgb
            else:
                state = to_cuda(materialize_payload(agg_state_refs[b], mmap=project_depth), args.device)
            if previous_layer is not None:
                state, features = apply_previous(b, state, previous_layer, weights)
                if features is not None:
                    save_features(b, features)
                del features
            for layer in stage:
                features = {} if collect_intermediate_layers(model, layer) else None
                pending_ttt = layer == boundary and boundary in ttt_layers
                state = aggregator.forward_layer(
                    index=layer, output=features, keep_on_device=True,
                    keep_output_on_device=project_depth, frame_output_only=pending_ttt,
                    **state,
                )
                if collector is not None and layer == 20:
                    collector.capture_pre_ttt(layer, b, state, dpt_state_refs[b])
                if features is not None:
                    save_features(b, features, pending_ttt)
                del features
            if boundary in ttt_layers:
                totals = _accumulate_ttt(aggregator, boundary, state, grad_order, totals)
            if (boundary == 20 and collector is not None and state["tokens"].is_cuda
                    and boundary < aggregator.aa_block_num - 1):
                # The next stage and MAGC read the same immutable pre-update state.
                remove_payload(agg_state_refs[b])
                agg_state_refs[b] = collector.layer20_pre_ttt[b]
            elif replay_final_attention and boundary == final_layer and b:
                # The saved frame-attention result also supplies the final global block.
                agg_state_refs[b] = None
            elif boundary in ttt_layers or boundary < aggregator.aa_block_num - 1:
                agg_state_refs[b] = store_agg_state(state, args, b)
            del state
            if should_release_runtime_state(args):
                release_memory(args.device)
        previous_patches.clear()
        previous_layer, weights = None, None
        if totals is not None:
            first_tokens = materialize_payload(agg_state_refs[0], mmap=True)["tokens"]
            with torch.amp.autocast("cuda", enabled=False):
                weights = aggregator.ttt_update(
                    index=boundary, tokens=first_tokens, ttt_order=grad_order,
                    w0_grad=totals[0], w1_grad=totals[1], w2_grad=totals[2],
                )
            if collector is not None:
                collector.capture_shared_weights(boundary, weights)
            previous_layer = boundary
            del first_tokens, totals
        pbar.update(len(stage))
    pbar.close()

    with torch.amp.autocast("cuda", enabled=False):
        pbar = tqdm(total=N, desc="Forward decoder")
        for b, batch_ref in enumerate(batches):
            batch = materialize_payload(batch_ref)
            current_features = dict(dpt_state_refs[b])
            if previous_layer is not None:
                features = None
                if agg_state_refs[b] is None:
                    frame = materialize_payload(dpt_state_refs[b][final_layer], mmap=True).to(args.device)
                    origin = collector.materialize_layer20_pre_ttt(b)
                    state = {key: origin[key] for key in ("B", "S", "P", "C")}
                    pos = origin["pos"]
                    state["pos"] = pos.to(args.device) if pos is not None else None
                    state["tokens"] = aggregator._process_global_attention(
                        frame, global_idx=final_layer, enable_ttt=False, **state
                    )[0]
                    features = {final_layer: frame}
                    del origin, pos, frame
                else:
                    state = to_cuda(materialize_payload(agg_state_refs[b], mmap=project_depth), args.device)
                state, features = apply_previous(b, state, previous_layer, weights, features)
                if features is not None:
                    current_features.update(features)
                del state, features
            last_state = agg_state_refs[b]
            replay_state = collector.layer20_pre_ttt[b] if collector is not None else None
            if last_state is not replay_state:
                remove_payload(last_state)
            agg_state_refs[b] = None
            del last_state, replay_state
            rgb_feats = materialize_tensor_dict(current_features)
            del current_features
            if project_depth:
                last = aggregator.depth - 1
                rgb_feats[last] = rgb_feats[last].to(args.device)
            else:
                rgb_feats = to_cuda(rgb_feats, args.device)
            rgb_feats[-1] = rgb_feats[aggregator.depth - 1]
            batch_size, frames, _, channels = (batch.meta.rgb_shape if "rgb_shape" in batch.meta else batch.meta.rgb.shape)
            image_shape = (batch_size, frames, channels, H, W)

            cam_maps = model.cam_decoder(rgb_feats, final_only=True)
            dpt_map, dpt_cnf = model.dpt_decoder(
                rgb_feats,
                images=image_shape,
                patch_start_idx=model.agg_regator.patch_start_idx,
            )

            dpt_map = dpt_map[..., :H, :W, :]
            dpt_cnf = dpt_cnf[..., :H, :W]

            cam_map = cam_maps[-1].cpu()
            block_output = dotdict(
                cam_map=cam_map[..., :9],
                dpt_map=rearrange(dpt_map, "b s h w c -> b s (h w) c").cpu(),
                dpt_cnf=rearrange(dpt_cnf, "b s h w -> b s (h w) 1").cpu(),
            )
            if args.use_xyz_align or args.save_xyz or not args.backend_cache:
                xyz_map, xyz_cnf = model.xyz_decoder(
                    rgb_feats,
                    images=image_shape,
                    patch_start_idx=model.agg_regator.patch_start_idx,
                )
                block_output.xyz_map = rearrange(xyz_map[..., :H, :W, :], "b s h w c -> b s (h w) c").cpu()
                block_output.xyz_cnf = rearrange(xyz_cnf[..., :H, :W], "b s h w -> b s (h w) 1").cpu()
                del xyz_map, xyz_cnf
            if cam_map.shape[-1] > 9:
                block_output.scale = cam_map[..., -1].mean(dim=-1)
            if args.offload_outputs:
                output[b] = offload_output_block(block_output, args, b)
            else:
                output[b] = block_output

            # Retain decoder features needed by MAGC replay.
            clear_dpt_state(
                dpt_state_refs[b],
                preserve_layers=(4, 11, 17) if collector is not None else (),
            )
            del batch, block_output, cam_map
            del cam_maps, dpt_map, dpt_cnf, rgb_feats
            if should_release_runtime_state(args):
                release_memory(args.device)

            pbar.update()
        pbar.close()

    if collector is not None:
        with torch.enable_grad():
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
            output = _apply_magc_refinement(model, batches, args, collector, output)
            if args.cleanup_offload:
                for features in dpt_state_refs:
                    clear_dpt_state(features)
                for snapshot in collector.layer20_pre_ttt:
                    remove_payload(snapshot)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize(args.device)
    return output
