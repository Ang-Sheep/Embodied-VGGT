# Reconstruction Parameters

Edit [`configs/reconstruction.yaml`](../configs/reconstruction.yaml) to configure each run.

| YAML setting | Description |
| --- | --- |
| `chunk_size: 60` | Frames per chunk, including overlap. Use at least 2. |
| `overlap_size: 30` | Frames reused in the next chunk. For multiple chunks, use at least 3 and fewer than `chunk_size`. |
| `loop_size: 20` | Window around each loop match, in frames. Use at least 2. A window fits within its chunk. |
| `precision: fp32` | Use `fp32` for higher precision. `tf32` can be faster on supported GPUs. |
| `alignment_workers: 4` | How many pairs of neighboring chunks to align at once. |
| `export: []` | Choose [Outputs](../README.md#outputs): scene cloud (`cloud`), chunk clouds (`chunks`), or preview image (`overview`). `[]` skips exports. |

For export and loop options, see [Additional Commands](Additional%20Commands.md).
