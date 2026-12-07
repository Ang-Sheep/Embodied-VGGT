"""Decode geometry, align chunks, and write the reconstruction cache."""


import gc
import os
import sys
from pathlib import Path

import torch
import numpy as np

from chunk_reconstruction.utils.ray_utils import depth_to_world_points
from chunk_reconstruction.utils.base_utils import DotDict as dotdict
from chunk_reconstruction.utils.cam_utils import decode_camera_params
from chunk_reconstruction.utils.math_utils import affine_inverse, affine_padding
from chunk_reconstruction.utils.console_utils import get_logger, tqdm
from chunk_reconstruction.utils.runtime_utils import release_memory
from chunk_reconstruction.utils.loop import (
    accumulate_transform,
    build_map_processor,
    build_sim3_loop_optimizer,
    combine_transform,
    visualize_loop,
)
from chunk_reconstruction.utils.offload_utils import get_runtime_root, materialize_payload
from chunk_reconstruction.utils.pgo.backend_cache import BackendCacheWriter, _sha256


logger = get_logger("chunk_reconstruction.backend")


def post_process(
    raw: dotdict,
    batches: list,
    indices: list,
    args,
    n_blocks_loop: int = 0,
    alignment: str = "sim3_wet",
    use_xyz_align: int = 1,
):
    i_src = []
    processed = dotdict(output=dotdict(c2w=[], ixt=[]))
    if args.save_dpt:
        processed.output.dpt_map = []
    visualize = dotdict(
        block_xyz=[],
        block_rgb=[],
        block_msk=[],
        world_xyz=[],
        world_rgb=[],
        world_msk=[],
    )
    batch0 = materialize_payload(batches[0])
    height, width = batch0.meta.H[0].item(), batch0.meta.W[0].item()
    del batch0

    logger.info("Using %s for pose graph optimization", alignment)
    map_processor = build_map_processor(
        alignment,
        max_align_points_per_frame=args.max_align_points_per_frame,
    )

    def prepare(batch, output):
        dpt = output.dpt_map[0].cpu()
        cnf = output.dpt_cnf[0].cpu()
        if use_xyz_align == 0:
            w2c, ixt = decode_camera_params(
                output.cam_map[0],
                height,
                width,
                batch.meta.cam_param_type[0],
                not batch.meta.use_world_coord[0].item(),
            )
            xyz = depth_to_world_points(
                dpt, height, width, ixt.cpu(), w2c[..., :3, :3].cpu(), w2c[..., :3, 3:].cpu()
            )
        else:
            xyz = output.xyz_map[0].cpu()
            cnf = output.xyz_cnf[0].cpu()
        if "scale" in output:
            scale = output.scale[0][None, None, None].cpu()
            xyz = xyz * scale
            dpt = dpt * scale
        return xyz.numpy(), dpt.numpy(), cnf.numpy()

    def prepare_camera(batch, output):
        w2c, ixt = decode_camera_params(
            output.cam_map[0],
            height,
            width,
            batch.meta.cam_param_type[0],
            not batch.meta.use_world_coord[0].item(),
        )
        if "scale" in output:
            scale = output.scale[0][None, None, None].cpu()
            w2c[..., :3, 3:] = w2c[..., :3, 3:] * scale.to(w2c.device)
        c2w = affine_inverse(affine_padding(w2c)).cpu().numpy()
        return c2w, ixt.cpu().numpy()

    norm_track, loop_track = [], []
    n_blocks = len(batches) if n_blocks_loop == 0 else len(batches) - n_blocks_loop
    cache_writer = None
    if args.backend_cache:
        cache_writer = BackendCacheWriter(
            args.backend_cache,
            {
                "checkpoint": args.checkpoint,
                "checkpoint_sha256": _sha256(Path(args.checkpoint)),
                "loop_checkpoint_sha256": _sha256(Path(args.loop_ckpt))
                if args.use_loop and not args.loop_file
                else None,
                "config": args.config,
                "input_images": args.input_images,
                "preprocessing": args.preprocessing,
                "sampler_config": args.sampler_config,
                "refinement_profile": "default",
                "precision": args.precision,
                "block_size": int(args.block_size),
                "overlap_size": int(args.overlap_size),
                "loop_size": int(args.loop_size),
                "input_path": args.input_dir,
                "sequence": args.sequence,
                "image_count": int(args.image_count),
                "alignment": alignment,
                "use_xyz_align": int(use_xyz_align),
                "use_loop": bool(args.use_loop),
                "loop_file": args.loop_file,
                "max_align_points_per_frame": args.max_align_points_per_frame,
                "command": sys.argv,
            },
        )

    streaming = bool(args.offload_outputs)
    backend_poses = []
    pbar = tqdm(total=n_blocks, desc="Preparing submaps")
    for b in range(n_blocks):
        batch = materialize_payload(batches[b])
        raw_block = materialize_payload(raw[b], mmap=True)
        xyz, dpt, cnf = prepare(batch, raw_block)
        local_c2w, ixt = None, None
        if cache_writer is not None:
            local_c2w, ixt = prepare_camera(batch, raw_block)
        edge = map_processor.add_submap(
            xyz=xyz,
            dpt=dpt,
            cnf=cnf,
            msk=batch.msk[0].cpu().numpy(),
            file_name=batch.src_inds[0].cpu().numpy().tolist(),
            c2w=local_c2w,
            image_shape=(height, width),
            compute_alignment=streaming,
        )
        if streaming:
            backend_poses.append(map_processor.submap_collection.get_submap(b).global_pose)
            if b:
                norm_track.append(edge)
                del map_processor.submap_collection.submaps[b - 1]
        if cache_writer is not None:
            cache_writer.save_block(
                b,
                xyz=xyz,
                dpt=dpt,
                confidence=cnf,
                mask=batch.msk[0].cpu().numpy(),
                frame_ids=batch.src_inds[0].cpu().numpy(),
                orig_frame_ids=batch.orig_src_inds[0].cpu().numpy(),
                local_c2w=local_c2w,
                intrinsics=ixt,
                overlap_size=int(batch.meta.overlap_size[0].item()),
                image_shape=(height, width),
                is_loop=False,
            )
        del batch, raw_block, xyz, dpt, cnf, local_c2w, ixt
        if args.offload_batches or args.offload_outputs:
            release_memory(args.device)
        pbar.update()
    pbar.close()

    if streaming:
        map_processor.submap_collection.submaps.clear()
    else:
        n_pairs = max(0, n_blocks - 1)
        if args.pgo_workers > 0:
            n_workers = min(n_pairs, args.pgo_workers)
        else:
            n_workers = min(n_pairs, os.cpu_count() or 4)
        logger.info(
            "Aligning %d adjacent block pairs in parallel (%d workers)", n_pairs, n_workers
        )
        norm_track = map_processor.align_submaps_parallel(max_workers=n_workers)

    if n_blocks_loop > 0:
        pbar = tqdm(total=n_blocks_loop, desc="Processing loop closure blocks")
        for k in range(n_blocks_loop):
            block1 = len(batches) - n_blocks_loop + k
            block0, _, block2, _ = indices[block1]

            processor0 = build_map_processor(
                alignment,
                max_align_points_per_frame=args.max_align_points_per_frame,
            )
            processor2 = build_map_processor(
                alignment,
                max_align_points_per_frame=args.max_align_points_per_frame,
            )
            batch0 = materialize_payload(batches[block0])
            batch1 = materialize_payload(batches[block1])
            batch2 = materialize_payload(batches[block2])
            raw0 = materialize_payload(raw[block0], mmap=True)
            raw1 = materialize_payload(raw[block1], mmap=True)
            raw2 = materialize_payload(raw[block2], mmap=True)
            xyz0, dpt0, cnf0 = prepare(batch0, raw0)
            xyz1, dpt1, cnf1 = prepare(batch1, raw1)
            xyz2, dpt2, cnf2 = prepare(batch2, raw2)
            local_c2w1, ixt1 = None, None

            if cache_writer is not None:
                local_c2w1, ixt1 = prepare_camera(batch1, raw1)
                cache_writer.save_block(
                    block1,
                    xyz=xyz1,
                    dpt=dpt1,
                    confidence=cnf1,
                    mask=batch1.msk[0].cpu().numpy(),
                    frame_ids=batch1.src_inds[0].cpu().numpy(),
                    orig_frame_ids=batch1.orig_src_inds[0].cpu().numpy(),
                    local_c2w=local_c2w1,
                    intrinsics=ixt1,
                    overlap_size=int(batch1.meta.overlap_size[0].item()),
                    image_shape=(height, width),
                    is_loop=True,
                    relation=indices[block1],
                )

            processor0.add_submap(
                xyz=xyz0,
                dpt=dpt0,
                cnf=cnf0,
                msk=batch0.msk[0].cpu().numpy(),
                file_name=batch0.src_inds[0].cpu().numpy().tolist(),
                edge_type="loop",
            )
            s0, R0, t0 = processor0.add_submap(
                xyz=xyz1,
                dpt=dpt1,
                cnf=cnf1,
                msk=batch1.msk[0].cpu().numpy(),
                file_name=batch1.src_inds[0].cpu().numpy().tolist(),
                edge_type="loop",
            )
            processor2.add_submap(
                xyz=xyz2,
                dpt=dpt2,
                cnf=cnf2,
                msk=batch2.msk[0].cpu().numpy(),
                file_name=batch2.src_inds[0].cpu().numpy().tolist(),
                edge_type="loop",
            )
            s1, R1, t1 = processor2.add_submap(
                xyz=xyz1,
                dpt=dpt1,
                cnf=cnf1,
                msk=batch1.msk[0].cpu().numpy(),
                file_name=batch1.src_inds[0].cpu().numpy().tolist(),
                edge_type="loop",
            )

            s01, R01, t01 = combine_transform(s0, R0, t0, s1, R1, t1)
            loop_track.append((block0, block2, (s01, R01, t01)))
            del batch0, batch1, batch2
            del raw0, raw1, raw2
            del xyz0, xyz1, xyz2, dpt0, dpt1, dpt2, cnf0, cnf1, cnf2
            del local_c2w1, ixt1
            del processor0, processor2
            if args.offload_batches or args.offload_outputs:
                release_memory(args.device)
            pbar.update()
        pbar.close()

    if n_blocks_loop > 0:
        optimizer = build_sim3_loop_optimizer()
        ini_track = optimizer.sequential_to_absolute_poses(norm_track)
        opt_track = optimizer.optimize(norm_track, loop_track)
        res_track = accumulate_transform(opt_track)
        vis_track = optimizer.sequential_to_absolute_poses(opt_track)
        visualize_loop(ini_track, vis_track, loop_track, get_runtime_root(args))

        raw = raw[:n_blocks]
        batches = batches[:n_blocks]
        indices = indices[:n_blocks]
    elif streaming:
        res_track = backend_poses
    else:
        res_track = [
            map_processor.submap_collection.get_submap(i).global_pose
            for i in range(len(batches))
        ]

    if cache_writer is not None:
        # The portable postprocessor consumes the exact live Sim(3) graph.
        cache_writer.save_graph(norm_track, loop_track, res_track)
        manifest_path = cache_writer.finalize(
            normal_blocks=int(n_blocks),
            loop_blocks=int(n_blocks_loop),
            total_blocks=int(n_blocks + n_blocks_loop),
            indices=indices,
            output_shapes={
                "image_shape": [int(height), int(width)],
                "trajectory_frames": int(args.image_count),
            },
        )
        logger.info("Backend cache saved to %s", manifest_path)

    del map_processor
    gc.collect()

    overlap_prev_inds, overlap_curr_inds = [], []
    for b, batch_ref in enumerate(batches):
        if b == len(batches) - 1:
            continue
        batch = materialize_payload(batch_ref)
        next_batch = materialize_payload(batches[b + 1])
        prev_src_inds = batch.src_inds[0].tolist()
        curr_src_inds = next_batch.src_inds[0].tolist()
        overlap_prev_inds.append(
            torch.as_tensor(
                [
                    prev_src_inds.index(idx)
                    for idx in batch.orig_src_inds[0].tolist()
                    if idx in curr_src_inds
                ],
                dtype=torch.long,
            )
            .numpy()
            .tolist()
        )
        overlap_curr_inds.append(
            torch.as_tensor(
                [
                    curr_src_inds.index(idx)
                    for idx in batch.orig_src_inds[0].tolist()
                    if idx in curr_src_inds
                ],
                dtype=torch.long,
            )
            .numpy()
            .tolist()
        )
        del batch, next_batch

    pbar = tqdm(total=len(batches), desc="Getting aligned results")
    for b, batch_ref in enumerate(batches):
        batch = materialize_payload(batch_ref)
        raw_block = materialize_payload(raw[b], mmap=True)
        S = raw_block.cam_map[0].shape[0]
        j = b
        overlap_size = batch.meta.overlap_size[0].item()
        w2c, ixt = decode_camera_params(
            raw_block.cam_map[0],
            height,
            width,
            batch.meta.cam_param_type[0],
            not batch.meta.use_world_coord[0].item(),
        )

        if "scale" in raw_block:
            scale = raw_block.scale[0][None, None, None].cpu()
            w2c[..., :3, 3:] = w2c[..., :3, 3:] * scale.to(w2c.device)

        inds = torch.arange(S).numpy().tolist()
        if j % 2 == 0 and j < len(batches) - 1:
            midx = [
                k for k in inds if k not in overlap_prev_inds[j][overlap_size // 2 :]
            ]
            if j > 0:
                midx = [
                    k
                    for k in midx
                    if k not in overlap_curr_inds[j - 1][: overlap_size // 2]
                ]
        elif j % 2 == 1 and j > 0:
            midx = [
                k
                for k in inds
                if k not in overlap_curr_inds[j - 1][: overlap_size // 2]
            ]
            if j < len(batches) - 1:
                midx = [
                    k
                    for k in midx
                    if k not in overlap_prev_inds[j][overlap_size // 2 :]
                ]
        elif j % 2 == 0 and j == len(batches) - 1 and len(batches) > 1:
            midx = [
                k
                for k in inds
                if k not in overlap_curr_inds[j - 1][: overlap_size // 2]
            ]
        else:
            midx = inds
        i_src.extend(batch.src_inds[0][midx].cpu().numpy().tolist())

        processed.output.c2w.append(
            res_track[j][None] @ affine_inverse(affine_padding(w2c[midx])).cpu().numpy()
        )
        processed.output.ixt.append(ixt[midx].cpu().numpy())
        if args.save_dpt:
            processed.output.dpt_map.append(raw_block.dpt_map[0][midx].cpu().numpy())

        if args.save_xyz:
            block_xyz, block_rgb, block_msk = [], [], []
            xyz, _, cnf = prepare(batch, raw_block)
            for k in range(raw_block.xyz_map[0].shape[0]):
                xyz_map = xyz[k]
                xyz_map = np.concatenate(
                    [xyz_map, np.ones_like(xyz_map[..., :1])], axis=-1
                )
                xyz_map = xyz_map @ res_track[j][:3].T

                msk = (
                    cnf[k][..., 0]
                    > np.mean(cnf[k][..., 0]) * args.confidence_xyz_threshold
                )
                xyz_map = xyz_map[msk]
                rgb_map = batch.meta.rgb[0][k].cpu().numpy()[msk]

                if k in midx:
                    visualize.world_xyz.append(xyz_map)
                    visualize.world_rgb.append(rgb_map)
                    visualize.world_msk.append(msk.reshape(height, width))

                block_xyz.append(xyz_map)
                block_rgb.append(rgb_map)
                block_msk.append(msk.reshape(height, width))

            visualize.block_xyz.append(block_xyz)
            visualize.block_rgb.append(block_rgb)
            visualize.block_msk.append(block_msk)

        del batch, raw_block
        if args.offload_batches or args.offload_outputs:
            release_memory(args.device)
        pbar.update()
    pbar.close()

    order = np.argsort(i_src, kind="stable")
    for key in processed.output.keys():
        processed.output[key] = np.concatenate(processed.output[key], axis=0)
        processed.output[key] = processed.output[key][order]

    return processed, raw, batches, indices, visualize
