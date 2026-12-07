"""CUDA implementation of two-dimensional rotary embeddings."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(values, positions, cosines, sines, result, heads, length, rows,
            batch_stride, head_stride, row_stride, channel_stride,
            pos_batch_stride, pos_row_stride, pos_axis_stride,
            DIM: tl.constexpr, TILE_ROWS: tl.constexpr, TILE_DIM: tl.constexpr,
            TRANSPOSE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    channel = tl.arange(0, TILE_DIM)
    batch = row // (heads * length)
    head = row // length % heads
    token = row % length
    valid = (row[:, None] < rows) & (channel[None, :] < DIM)
    axis_width: tl.constexpr = DIM // 2
    quarter: tl.constexpr = DIM // 4
    axis = channel // axis_width
    local = channel % axis_width
    first = local < quarter
    partner = tl.where(first, channel + quarter, channel - quarter)

    pos_offset = batch * pos_batch_stride + token * pos_row_stride
    y = tl.load(positions + pos_offset, row < rows, other=0)
    x = tl.load(positions + pos_offset + pos_axis_stride, row < rows, other=0)
    angle = tl.where(axis[None, :] == 0, y[:, None], x[:, None]) * axis_width + local[None, :]
    c = tl.load(cosines + angle, valid, other=0)
    s = tl.load(sines + angle, valid, other=0)
    base = batch * batch_stride + head * head_stride + token * row_stride
    a = tl.load(values + base[:, None] + channel[None, :] * channel_stride, valid, other=0)
    b = tl.load(values + base[:, None] + partner[None, :] * channel_stride, valid, other=0)
    negative = ~first if TRANSPOSE else first
    b = tl.where(negative[None, :], -b, b)
    # Preserve rounding at each multiplication in the unfused expression.
    u = (a * c).to(a.dtype)
    v = (b * s).to(a.dtype)
    tl.store(result + row[:, None] * DIM + channel[None, :], u + v, valid)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, positions, cosines, sines, transpose):
        batch, heads, length, dim = values.shape
        rows = batch * heads * length
        tile_dim = triton.next_power_of_2(dim)
        tile_rows = max(1, 1024 // tile_dim)
        result = torch.empty(values.shape, device=values.device, dtype=values.dtype)
        with torch.cuda.device(values.device):
            _rotate[(triton.cdiv(rows, tile_rows),)](
                values, positions, cosines, sines, result, heads, length, rows,
                *values.stride(), *positions.stride(), dim, tile_rows, tile_dim,
                transpose, enable_fp_fusion=False,
            )
        ctx.save_for_backward(positions, cosines, sines)
        ctx.transpose = transpose
        return result

    @staticmethod
    def backward(ctx, grad):
        return _Rotary.apply(grad, *ctx.saved_tensors, not ctx.transpose), None, None, None, None


def rotate(tokens, positions, cosines, sines):
    return _Rotary.apply(tokens, positions, cosines, sines, False)
