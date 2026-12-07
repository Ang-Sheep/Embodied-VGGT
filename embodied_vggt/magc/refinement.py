"""Construct MAGC references and replay accepted runtime weights."""


import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from einops import rearrange

from chunk_reconstruction.utils.base_utils import DotDict as dotdict
from chunk_reconstruction.utils.console_utils import get_logger
from chunk_reconstruction.utils.runtime_utils import release_memory
from chunk_reconstruction.utils.offload_utils import (
    get_runtime_root,
    materialize_payload,
    offload_output_block,
)
from embodied_vggt.magc.memory_update import refine_runtime_weights
from embodied_vggt.magc.references import build_reference_bank
from embodied_vggt.magc.memory_replay import replay_last_feature, replay_with_weights


logger = get_logger("chunk_reconstruction.backend")


def _tensor_bundle_checksum(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = value.detach().contiguous().cpu().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _model_parameter_checksum(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        array = parameter.detach().contiguous().cpu().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(tuple(array.shape)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _ttt_cache_checksum(model) -> str:
    digest = hashlib.sha256()
    for index in (20, 23):
        digest.update(str(index).encode("ascii"))
        cache = model.agg_regator.global_ttt_caches[index]
        values = list(cache.last_weights_test)
        digest.update(_tensor_bundle_checksum(values).encode("ascii"))
    return digest.hexdigest()


@torch.no_grad()
def _decode_output_block(model, collector, args, block_index, batch, w20, w23, feature=None):
    frame_ids = [int(value) for value in batch.src_inds[0].tolist()]
    prediction = replay_with_weights(
        model,
        collector,
        batch,
        block_index=block_index,
        w20=w20,
        w23=w23,
        last_feature=feature,
        selected_frame_ids=frame_ids,
        decode_xyz=bool(args.save_xyz or not args.backend_cache),
    )
    block_output = dotdict(
        cam_map=prediction.cam_map[..., :9].detach().cpu(),
        dpt_map=rearrange(prediction.dpt_map, "b s h w c -> b s (h w) c")
        .detach()
        .cpu(),
        dpt_cnf=rearrange(prediction.dpt_confidence, "b s h w -> b s (h w) 1")
        .detach()
        .cpu(),
    )
    if prediction.xyz_map is not None:
        block_output.xyz_map = rearrange(prediction.xyz_map, "b s h w c -> b s (h w) c").detach().cpu()
        block_output.xyz_cnf = rearrange(prediction.xyz_confidence, "b s h w -> b s (h w) 1").detach().cpu()
    if prediction.cam_map.shape[-1] > 9:
        block_output.scale = prediction.cam_map[..., -1].mean(dim=-1).detach().cpu()
    return block_output


def _apply_magc_refinement(model, batches, args, collector, native_output):
    if args.magc_constraint_weight == 0.0:
        return native_output
    if args.use_xyz_align != 0:
        raise ValueError("MAGC requires geometry_source=depth+camera (use_xyz_align=0)")
    collector.validate(len(batches))
    if set(collector.shared_fast_weights) != {20, 23}:
        raise RuntimeError(
            "MAGC requires native shared runtime weights at layers 20 and 23"
        )

    os.makedirs(get_runtime_root(args), exist_ok=True)
    report_path = os.path.join(get_runtime_root(args), "magc_run.json")
    reference_path = os.path.join(get_runtime_root(args), "reference_coverage.json")
    base_weights = tuple(
        value.to(args.device) for value in collector.shared_fast_weights[20]
    )
    later_weights = tuple(
        value.to(args.device) for value in collector.shared_fast_weights[23]
    )
    ttt_cache_checksum_before = _ttt_cache_checksum(model)
    # Load one block or adjacent pair at a time.
    native_batches = batches
    native_w20_checksum = _tensor_bundle_checksum(base_weights)
    native_w23_checksum = _tensor_bundle_checksum(later_weights)

    # Verify same-weight replay before computing geometry gradients.
    native_first = materialize_payload(native_output[0], mmap=True)
    batch_first = materialize_payload(native_batches[0])
    full_ids = [int(value) for value in batch_first.src_inds[0].tolist()]
    with torch.no_grad():
        identity = replay_with_weights(
            model,
            collector,
            batch_first,
            block_index=0,
            w20=base_weights,
            w23=later_weights,
            selected_frame_ids=full_ids,
            decode_xyz=False,
        )
    native_cam = native_first.cam_map[..., :9].to(identity.cam_map.device)
    cam_error = float(
        (native_cam - identity.cam_map[..., :9]).abs().max().detach().cpu()
    )
    native_depth = native_first.dpt_map.reshape(
        1, len(full_ids), int(batch_first.meta.H[0]), int(batch_first.meta.W[0]), 1
    )
    native_depth = native_depth.to(identity.dpt_map.device)
    depth_error = float(
        (native_depth - identity.dpt_map)
        .abs()
        .max()
        .detach()
        .cpu()
    )
    identity_log = {
        "block": 0,
        "frames": len(full_ids),
        "camera_max_abs_error": cam_error,
        "depth_max_abs_error": depth_error,
        "camera_allclose": bool(
            torch.allclose(native_cam, identity.cam_map[..., :9], rtol=1e-5, atol=1e-6)
        ),
        "depth_allclose": bool(
            torch.allclose(
                native_depth,
                identity.dpt_map,
                rtol=1e-5,
                atol=1e-6,
            )
        ),
    }
    if not identity_log["camera_allclose"] or not identity_log["depth_allclose"]:
        report = {
            "status": "stopped_replay_identity_failed",
            "identity": identity_log,
        }
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
        raise RuntimeError(
            f"MAGC replay identity gate failed; see {report_path}: {identity_log}"
        )
    del identity, native_first, batch_first, native_depth

    with torch.no_grad():
        w20_probe = tuple(weight * 1.05 for weight in base_weights)
        w23_probe = tuple(weight * 1.05 for weight in later_weights)

        def probe_camera(weights20, weights23, reference_camera):
            feature = replay_last_feature(model, collector, 0, weights20, weights23)
            camera = model.cam_decoder({-1: feature}, final_only=True)[-1]
            return float((camera[..., :9] - reference_camera).abs().max().cpu())

        camera_delta_from_w20 = probe_camera(w20_probe, later_weights, native_cam)
        camera_delta_from_w23 = probe_camera(base_weights, w23_probe, native_cam)
    camera_path_log = {
        "layer20_relative_probe": 0.05,
        "layer20_camera_max_abs_change": camera_delta_from_w20,
        "layer20_camera_path_present": bool(camera_delta_from_w20 > 0.0),
        "layer23_relative_probe": 0.05,
        "layer23_camera_max_abs_change": camera_delta_from_w23,
        "layer23_camera_negative_control_unchanged": bool(
            camera_delta_from_w23 <= 1e-7
        ),
    }
    del w20_probe, w23_probe
    if (
        not camera_path_log["layer20_camera_path_present"]
        or not camera_path_log["layer23_camera_negative_control_unchanged"]
    ):
        report = {
            "status": "stopped_camera_path_gate_failed",
            "identity": identity_log,
            "camera_path": camera_path_log,
        }
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
        raise RuntimeError(
            f"MAGC camera path gate failed; see {report_path}: {camera_path_log}"
        )
    del native_cam

    # Keep geometry references fixed during memory refinement.
    bank = build_reference_bank(
        native_output,
        native_batches,
        seed=int(args.magc_seed),
        shape_keep_max=float(args.magc_shape_keep_max),
        shape_repair_max=float(args.magc_shape_repair_max),
        motion_keep_max=float(args.magc_motion_keep_max),
        motion_repair_max=float(args.magc_motion_repair_max),
    )
    with open(reference_path, "w", encoding="utf-8") as handle:
        json.dump(bank.coverage, handle, indent=2, sort_keys=True)
        handle.write("\n")

    staged = {}
    staged_bytes = 0

    def stage_trial_block(index, batch, feature, w20, w23):
        nonlocal staged_bytes
        original = Path(native_output[index]["_offload_path"])
        size = original.stat().st_size
        if shutil.disk_usage(original.parent).free < staged_bytes + 2 * size:
            return
        path = original.with_suffix(".candidate.pt")
        try:
            block = _decode_output_block(model, collector, args, index, batch, w20, w23, feature)
        except torch.cuda.OutOfMemoryError:
            return
        try:
            with path.open("wb") as handle:
                torch.save(block, handle)
        except (OSError, RuntimeError):
            path.unlink(missing_ok=True)
            return
        staged[index] = path
        staged_bytes += path.stat().st_size

    stage_outputs = args.offload_outputs and args.cleanup_offload and args.backend_cache and not args.save_xyz
    model_parameter_checksum_before = _model_parameter_checksum(model)
    refinement = refine_runtime_weights(
        model,
        collector,
        native_batches,
        bank,
        native_weights=(base_weights, later_weights),
        on_first_trial_block=stage_trial_block if stage_outputs else None,
        lam=float(args.magc_constraint_weight),
        beta_motion=float(args.magc_beta_motion),
        beta_keep=float(args.magc_beta_keep),
        huber_delta=float(args.magc_huber_delta),
        initial_relative_step=float(args.magc_initial_relative_step),
        max_relative_step=float(args.magc_max_relative_step),
        eta_max=float(args.magc_eta_max),
        gradient_floor=float(args.magc_gradient_floor),
        backtracking_trials=int(args.magc_backtracking_trials),
        backtracking_factor=float(args.magc_backtracking_factor),
        guard_tolerance=float(args.magc_guard_tolerance),
    )
    if not refinement.accepted or refinement.log["backtracking_attempts"] != 0:
        for path in staged.values():
            path.unlink()
        staged.clear()
    chosen_weights = tuple(weight.to(args.device) for weight in refinement.weights)
    model_parameter_checksum_after = _model_parameter_checksum(model)
    if model_parameter_checksum_before != model_parameter_checksum_after:
        raise RuntimeError(
            "MAGC changed pretrained model Parameters; refusing to return outputs"
        )
    ttt_cache_checksum_after_refinement = _ttt_cache_checksum(model)
    if ttt_cache_checksum_before != ttt_cache_checksum_after_refinement:
        raise RuntimeError(
            "MAGC replay mutated the native TTT cache; refusing to return outputs"
        )

    magc_report = {
        "status": refinement.log.get("status", "unknown"),
        "weight_update_accepted": bool(refinement.accepted),
        "reused_output_blocks": len(staged),
        "identity": identity_log,
        "camera_path": camera_path_log,
        "initial_prediction_sha256": bank.initial_prediction_sha256,
        "native_w20_sha256": native_w20_checksum,
        "native_w23_sha256": native_w23_checksum,
        "references": bank.coverage,
        "refinement": refinement.log,
        "pretrained_parameter_sha256_before": model_parameter_checksum_before,
        "pretrained_parameter_sha256_after": model_parameter_checksum_after,
        "pretrained_parameters_unchanged": model_parameter_checksum_before
        == model_parameter_checksum_after,
        "native_ttt_cache_sha256_before": ttt_cache_checksum_before,
        "native_ttt_cache_sha256_after_refinement": ttt_cache_checksum_after_refinement,
        "native_ttt_cache_unchanged_after_refinement": ttt_cache_checksum_before
        == ttt_cache_checksum_after_refinement,
        "geometry_source": "depth+predicted_camera, matching backend use_xyz_align=0",
        "height_reference_mode": "fixed per-chunk S-Height from initial predictions; detached during memory refinement",
    }
    if not refinement.accepted:
        logger.warning(
            "MAGC returned the untouched native output: %s",
            refinement.log.get("status"),
        )
        magc_report["final_output"] = "untouched native output"
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(magc_report, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return native_output

    final_output = []
    w23 = later_weights
    for block_index, batch_ref in enumerate(native_batches):
        if block_index in staged:
            os.replace(staged[block_index], native_output[block_index]["_offload_path"])
            final_output.append(native_output[block_index])
            continue
        batch = materialize_payload(batch_ref)
        block_output = _decode_output_block(
            model, collector, args, block_index, batch, chosen_weights, w23
        )
        if args.offload_outputs:
            # Replace initial predictions one chunk at a time.
            final_output.append(offload_output_block(block_output, args, block_index))
        else:
            final_output.append(block_output)
        del batch, block_output
        if args.offload_outputs or args.device.startswith("cuda"):
            release_memory(args.device)
    model_parameter_checksum_final = _model_parameter_checksum(model)
    ttt_cache_checksum_final = _ttt_cache_checksum(model)
    if model_parameter_checksum_before != model_parameter_checksum_final:
        raise RuntimeError("Final MAGC replay changed pretrained model Parameters")
    if ttt_cache_checksum_before != ttt_cache_checksum_final:
        raise RuntimeError("Final MAGC replay mutated native TTT cache")
    magc_report["pretrained_parameter_sha256_final"] = model_parameter_checksum_final
    magc_report["native_ttt_cache_sha256_final"] = ttt_cache_checksum_final
    magc_report["native_ttt_cache_unchanged_final"] = (
        ttt_cache_checksum_before == ttt_cache_checksum_final
    )
    magc_report["final_output"] = (
        "accepted MAGC runtime fast weights, replayed through all blocks"
    )
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(magc_report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return final_output
