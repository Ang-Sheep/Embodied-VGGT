"""Run the neural reconstruction stages and save their outputs."""


from os.path import join
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from chunk_reconstruction.utils.result_utils import save_results
from chunk_reconstruction.models import build_sampler_from_config
from chunk_reconstruction.engine.path import get_default_output_dir, resolve_release_path
from chunk_reconstruction.utils.console_utils import get_logger, log_block, log_exceptions
from chunk_reconstruction.utils.offload_utils import cleanup_offload_root, get_state_root
from chunk_reconstruction.utils.runtime_utils import release_memory
from embodied_vggt.magc.memory_state import NativeStateCollector
from chunk_reconstruction.pipelines.arguments import format_runtime_config, parse_args
from chunk_reconstruction.pipelines.inputs import load_data
from chunk_reconstruction.pipelines.forward import forward
from chunk_reconstruction.pipelines.mapping import post_process


logger = get_logger("chunk_reconstruction.backend")


@log_exceptions(logger, "Unhandled exception in backend")
def main():
    args = parse_args()
    if not 0.0 <= float(args.magc_constraint_weight) <= 1.0:
        raise ValueError("Invalid internal refinement configuration")
    if (
        args.block_size < 2
        or not 0 <= args.overlap_size < args.block_size
        or args.loop_size < 2
    ):
        raise ValueError("Invalid chunk, overlap, or loop size")
    args.config = str(resolve_release_path(args.config))
    args.result_dir = str(
        resolve_release_path(args.result_dir or get_default_output_dir("run"))
    )
    args.runtime_dir = str(
        resolve_release_path(args.runtime_dir)
        if args.runtime_dir
        else join(args.result_dir, "runtime")
    )
    if args.checkpoint:
        args.checkpoint = str(resolve_release_path(args.checkpoint))
    if args.loop_ckpt:
        args.loop_ckpt = str(resolve_release_path(args.loop_ckpt))
    if args.loop_file:
        args.loop_file = str(resolve_release_path(args.loop_file))
    if args.offload_dir:
        args.offload_dir = str(resolve_release_path(args.offload_dir))
    if args.backend_cache:
        args.backend_cache = str(Path(args.backend_cache).expanduser().resolve())
    if not args.sequence:
        input_path = Path(args.input_dir).expanduser().resolve()
        args.sequence = (
            input_path.parent.name if input_path.name == "image_2" else input_path.name
        )
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    log_block("Runtime config: (", format_runtime_config(args), closing=")")

    scratch = None
    try:
        if args.state_dir:
            parent = Path(args.state_dir).expanduser().resolve()
            parent.mkdir(parents=True, exist_ok=True)
            scratch = TemporaryDirectory(dir=parent, prefix="embodied-state-")
            args.state_dir = scratch.name
        from chunk_reconstruction.engine.config import load_config
        from chunk_reconstruction.models.chunk_predictor import resolve_checkpoint_path, extract_sampler_cfg

        config = load_config(args.config)
        args.checkpoint = resolve_checkpoint_path(config, args.checkpoint)
        args.sampler_config = extract_sampler_cfg(config)
        sampler, dataset_cfg = build_sampler_from_config(args.config, device, args.checkpoint)
        collector = None
        if args.magc_constraint_weight > 0.0:
            for parameter in sampler.parameters():
                parameter.requires_grad_(False)
            collector = NativeStateCollector(
                spill_root=get_state_root(args, "magc_state")
            )
        batches, indices = load_data(dataset_cfg, args)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high" if args.precision == "tf32" else "highest")

        amp_enabled = bool(args.test_use_amp and device.type == "cuda")
        amp_dtype = (
            torch.bfloat16
            if device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8
            else torch.float16
        )
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                output = forward(
                    sampler,
                    batches,
                    args,
                    collector=collector,
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        del collector, sampler
        release_memory(args.device, force=True)
        processed, output, batches, indices, visualize = post_process(
            output,
            batches,
            indices,
            args,
            n_blocks_loop=args.get("n_blocks_loop", 0),
            alignment="sim3_wet",
            use_xyz_align=args.use_xyz_align,
        )
        save_results(processed, batches, visualize, args)
        logger.info("Results saved to %s", args.result_dir)
    finally:
        try:
            cleanup_offload_root(args)
        finally:
            if scratch is not None:
                scratch.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
