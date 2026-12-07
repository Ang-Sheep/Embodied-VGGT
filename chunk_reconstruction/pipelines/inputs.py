"""Prepare ordered normal and loop chunks for neural inference."""


import os
from typing import List

from chunk_reconstruction.utils.base_utils import DotDict as dotdict
from chunk_reconstruction.utils.console_utils import get_logger, tqdm
from chunk_reconstruction.utils.runtime_utils import release_memory
from chunk_reconstruction.utils.image_utils import (
    build_image_only_block,
    collect_image_paths,
    collect_frame_list_paths,
    load_and_preprocess_images,
)
from chunk_reconstruction.utils.loop import build_loop_batches, detect_loops
from chunk_reconstruction.utils.offload_utils import get_runtime_root, offload_batch_block
from chunk_reconstruction.utils.pgo.backend_cache import image_records


logger = get_logger("chunk_reconstruction.backend")


def load_loop_pairs(path: str) -> list[tuple[int, int]]:
    pairs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = [field.strip() for field in line.split(",")]
            if len(fields) < 2:
                raise ValueError(f"Invalid loop-pair line in {path}: {line}")
            pairs.append((int(fields[0]), int(fields[1])))
    return pairs


def load_data(dataset_cfg: dotdict, args):
    image_paths = (
        collect_frame_list_paths(args.frame_list)
        if args.frame_list
        else collect_image_paths(args.input_dir, args.image_patterns)
    )
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    args.image_count = len(image_paths)
    if args.image_count < 2:
        raise ValueError("At least two input images are required")
    if args.backend_cache:
        args.input_images = image_records(image_paths)
        args.preprocessing = dict(dataset_cfg)
    sequence, height, width = load_and_preprocess_images(
        image_paths,
        dataset_cfg,
        preprocess_workers=args.preprocess_workers,
        windowed=True,
    )

    n_samples = len(sequence)
    block_size, overlap_size = args.block_size, args.overlap_size
    assert block_size > overlap_size, (
        f"[ERROR] block_size {block_size} must be larger than overlap_size {overlap_size}"
    )

    n_srcs = block_size
    n_blocks = (n_samples - overlap_size + (n_srcs - overlap_size) - 1) // (
        n_srcs - overlap_size
    )
    if n_blocks == 0 or n_samples <= block_size:
        block_size = n_samples
        n_srcs = n_samples
        n_blocks = 1

    batches, indices = [], []
    batch_index = 0

    def build_block(
        sequence,
        block_indices: List[int],
        block_height: int,
        block_width: int,
        block_overlap_size: int,
        block_dataset_cfg: dotdict,
    ):
        nonlocal batch_index
        sequence.select(block_indices)
        batch = build_image_only_block(
            sequence,
            block_indices,
            block_height,
            block_width,
            block_overlap_size,
            block_dataset_cfg,
        )
        if args.offload_batches:
            batch = offload_batch_block(batch, args, batch_index)
            release_memory(args.device)
        batch_index += 1
        return batch

    pbar = tqdm(total=n_blocks, desc="Loading image blocks")
    for i in range(n_blocks):
        sampler_index = i * (n_srcs - overlap_size)
        block_indices = list(
            range(sampler_index, min(sampler_index + n_srcs, n_samples))
        )
        batches.append(
            build_block(
                sequence, block_indices, height, width, overlap_size, dataset_cfg
            )
        )
        indices.append((sampler_index, min(sampler_index + n_srcs, n_samples)))
        pbar.update()
    pbar.close()

    args.n_blocks = n_blocks
    logger.info(
        "Loading finished, %d blocks are loaded from %d images",
        len(batches),
        len(image_paths),
    )

    if args.use_loop:
        os.makedirs(get_runtime_root(args), exist_ok=True)
        if args.loop_file:
            loop_list = load_loop_pairs(args.loop_file)
            logger.info("Loaded %d loop pairs from %s", len(loop_list), args.loop_file)
        else:
            loop_list = detect_loops(
                image_paths,
                result_dir=get_runtime_root(args),
                loop_ckpt=args.loop_ckpt,
                nms_threshold=25,
                min_frame_gap=10,
                device=args.device,
            )
        batches_loop, indices_loop = build_loop_batches(
            sequence,
            indices,
            loop_list,
            args.loop_size,
            height,
            width,
            dataset_cfg,
            build_block,
            logger.info,
        )
        batches.extend(batches_loop)
        indices.extend(indices_loop)
        args.n_blocks_loop = len(batches_loop)

    del sequence
    release_memory(args.device)
    return batches, indices
