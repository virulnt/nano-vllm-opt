"""Qwen3.5 的 BF16 CuTe 归一化：Final RMSNorm 和 Q/K norm + RoPE。"""

import math

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl import dsl_user_op
from cutlass.utils import SmemAllocator

from operators.common.cute_support import launch, warp_sum

__all__ = ["final_rmsnorm", "qk_rmsnorm_rope"]

_THREADS = 128


@cute.kernel
def _final_rmsnorm(
    x: cute.Pointer,
    residual: cute.Pointer,
    weight: cute.Pointer,
    output: cute.Pointer,
    stride_x: Int64,
    stride_r: Int64,
    eps: Float32,
    width: cutlass.Constexpr,
):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane, warp = tid % 32, tid // 32
    hx = cute.make_tensor(x + Int64(row) * stride_x, (width,))
    hr = cute.make_tensor(residual + Int64(row) * stride_r, (width,))
    w = cute.make_tensor(weight, (width,))
    y = cute.make_tensor(output + Int64(row) * width, (width,))
    shared = SmemAllocator().allocate_tensor(Float32, cute.make_layout(_THREADS // 32))
    vals = cute.make_rmem_tensor((cute.ceil_div(width, _THREADS),), Float32)
    sumsq = Float32(0)
    for i in cutlass.range_constexpr(cute.size(vals)):
        col = tid + i * _THREADS
        v = Float32(0)
        if col < width:
            v = Float32(hx[col]) + Float32(hr[col])
        vals[i] = v
        sumsq += v * v
    sumsq = warp_sum(sumsq)
    if lane == 0:
        shared[warp] = sumsq
    cute.arch.sync_threads()
    sumsq = Float32(0)
    for i in cutlass.range_constexpr(_THREADS // 32):
        sumsq += shared[i]
    inv = cute.math.rsqrt(sumsq / width + eps)
    for i in cutlass.range_constexpr(cute.size(vals)):
        col = tid + i * _THREADS
        if col < width:
            # Norm 使用未舍回 BF16 的 residual sum；Final Norm 没有 residual 消费者。
            y[col] = BFloat16((vals[i] * inv) * (1.0 + Float32(w[col])))


@cute.jit
def _launch_final_rmsnorm(
    x: cute.Pointer,
    residual: cute.Pointer,
    weight: cute.Pointer,
    output: cute.Pointer,
    tokens: Int32,
    stride_x: Int64,
    stride_r: Int64,
    eps: Float32,
    width: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _final_rmsnorm(x, residual, weight, output, stride_x, stride_r, eps, width).launch(
        grid=(tokens, 1, 1), block=(_THREADS, 1, 1), stream=stream,
    )


def final_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """BF16 [T,H] 与 [H] → 连续 BF16 [T,H]，允许输入行带 padding，保留 1-centered 权重语义。"""
    if not x.is_cuda or x.device != residual.device or x.device != weight.device:
        raise ValueError("Final RMSNorm 输入必须在同一 CUDA 设备")
    if x.ndim != 2 or x.shape != residual.shape or any(t.dtype != torch.bfloat16 for t in (x, residual, weight)):
        raise ValueError("Final RMSNorm 要求 BF16 x/residual[T,H] 和 weight[H]")
    rows, width = x.shape
    if not 0 < width <= 16384 or rows >= 2**31 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Final RMSNorm 要求 H 在 [1,16384]、T < 2**31，且 eps 为有限正数")
    if weight.shape != (width,) or not weight.is_contiguous():
        raise ValueError("weight 必须是连续的 [H]")
    if any(t.stride(1) != 1 or t.stride(0) < width for t in (x, residual)):
        raise ValueError("x/residual 的行必须连续且互不重叠")
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        launch(
            _launch_final_rmsnorm, (x, residual, weight, output), (BFloat16,) * 4,
            (Int32(1), Int64(width), Int64(width), Float32(1e-6), width),
            rows, x.stride(0), residual.stride(0), eps,
        )
    return output


_WARPS = 4


@dsl_user_op
def _trap(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "trap;", "", has_side_effects=True, loc=loc, ip=ip)


@cute.jit
def _normalize_rotate(src, weight, dst, angles, lane, width: cutlass.Constexpr, rotary: cutlass.Constexpr, eps):
    per_lane = width // 32
    half = rotary // 2
    values = cute.make_rmem_tensor((per_lane,), Float32)
    square_sum = Float32(0)
    for j in cutlass.range_constexpr(per_lane):
        value = Float32(src[lane * per_lane + j])
        values[j] = value
        square_sum += value * value
    inv = cute.math.rsqrt(warp_sum(square_sum) / width + eps)
    for j in cutlass.range_constexpr(per_lane):
        dim = lane * per_lane + j
        values[j] = Float32(BFloat16((values[j] * inv) * (1.0 + Float32(weight[dim]))))

    for j in cutlass.range_constexpr(per_lane):
        dim = lane * per_lane + j
        value = values[j]
        # rotary 的半区边界不跨 lane 内元素；所有 lane 先 shuffle，再按维度选择。
        partner = cute.arch.shuffle_sync_bfly(value, half // per_lane)
        if dim < half:
            value = value * angles[dim] - partner * angles[half + dim]
        elif dim < rotary:
            value = value * angles[dim - half] + partner * angles[dim]
        dst[dim] = BFloat16(value)


@cute.kernel
def _qk_norm_rope(
    q: cute.Pointer, k: cute.Pointer, qw: cute.Pointer, kw: cute.Pointer,
    cache: cute.Pointer, positions: cute.Pointer, qo: cute.Pointer, ko: cute.Pointer,
    tokens: Int32, nhq: Int32, nhk: Int32, qts: Int64, qhs: Int64, kts: Int64, khs: Int64,
    capacity: Int64, eps: Float32, width: cutlass.Constexpr, rotary: cutlass.Constexpr,
):
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    item = block * _WARPS + tid // 32
    heads = nhq + nhk
    if item < tokens * heads:
        row, head = item // heads, item % heads
        pos = cute.make_tensor(positions, (tokens,))[row]
        if (pos >= 0) & (pos < capacity):
            angles = cute.make_tensor(cache + pos * rotary, (rotary,))
            if head < nhq:
                src = cute.make_tensor(q + Int64(row) * qts + Int64(head) * qhs, (width,))
                dst = cute.make_tensor(qo + (Int64(row) * nhq + head) * width, (width,))
                _normalize_rotate(src, cute.make_tensor(qw, (width,)), dst, angles, lane, width, rotary, eps)
            else:
                h = head - nhq
                src = cute.make_tensor(k + Int64(row) * kts + Int64(h) * khs, (width,))
                dst = cute.make_tensor(ko + (Int64(row) * nhk + h) * width, (width,))
                _normalize_rotate(src, cute.make_tensor(kw, (width,)), dst, angles, lane, width, rotary, eps)
        else:
            _trap()


@cute.jit
def _launch_qk_norm_rope(
    q: cute.Pointer, k: cute.Pointer, qw: cute.Pointer, kw: cute.Pointer,
    cache: cute.Pointer, positions: cute.Pointer, qo: cute.Pointer, ko: cute.Pointer,
    tokens: Int32, nhq: Int32, nhk: Int32, qts: Int64, qhs: Int64, kts: Int64, khs: Int64,
    capacity: Int64, eps: Float32, width: cutlass.Constexpr, rotary: cutlass.Constexpr, stream: cuda.CUstream,
):
    _qk_norm_rope(q, k, qw, kw, cache, positions, qo, ko,
                  tokens, nhq, nhk, qts, qhs, kts, khs, capacity, eps, width, rotary).launch(
        grid=(cute.ceil_div(tokens * (nhq + nhk), _WARPS), 1, 1), block=(_WARPS * 32, 1, 1), stream=stream,
    )


def qk_rmsnorm_rope(
    query: torch.Tensor, key: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor, positions: torch.Tensor, rotary_dim: int, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [T,heads,D]（可为带 pitch 的 Q+gate 视图）→ 两份连续 BF16 张量。

    weight 为未加 1 的 BF16 [D]；cache 为 FP32 [max_pos,1,rotary_dim]；位置必须在缓存范围内。
    支持 D=128/256；rotary_dim 必须为 2 的幂且左右半区均对齐到完整 lane。
    """
    args = (query, key, q_weight, k_weight, cos_sin_cache, positions)
    if not query.is_cuda or any(t.device != query.device for t in args):
        raise ValueError("Q/K norm+RoPE 输入必须在同一 CUDA 设备")
    if any(t.ndim != 3 or t.dtype != torch.bfloat16 or t.stride(2) != 1 for t in (query, key)):
        raise ValueError("Q/K 必须是末维连续的 BF16 [T,heads,D]")
    rows, nq, width = query.shape
    nk = key.size(1)
    if key.shape != (rows, nk, width) or width not in (128, 256) or min(nq, nk) == 0:
        raise ValueError("Q/K 的 T 和 D 必须一致，且 D=128 或 256")
    if (rows * (nq + nk) >= 2**31 or not width // 16 <= rotary_dim <= width
            or rotary_dim & (rotary_dim - 1) or not math.isfinite(eps) or eps <= 0):
        raise ValueError("无效的行数、rotary_dim 或 eps")
    for t in (query, key):
        if t.stride(1) < width or t.stride(0) < (t.size(1) - 1) * t.stride(1) + width:
            raise ValueError("Q/K 的 token 和 head 不允许重叠")
    if any(t.shape != (width,) or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (q_weight, k_weight)):
        raise ValueError("Q/K weight 必须为连续 BF16 [D]")
    if (cos_sin_cache.ndim != 3 or cos_sin_cache.shape[1:] != (1, rotary_dim)
            or cos_sin_cache.shape[0] == 0 or cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous()):
        raise ValueError("RoPE cache 必须为连续 FP32 [max_pos,1,rotary_dim]")
    if positions.shape != (rows,) or positions.dtype != torch.int64 or not positions.is_contiguous():
        raise ValueError("positions 必须为连续 int64 [T]")

    qo = torch.empty(query.shape, dtype=torch.bfloat16, device=query.device)
    ko = torch.empty(key.shape, dtype=torch.bfloat16, device=key.device)
    if rows:
        sig = (Int32(1), Int32(1), Int32(1), Int64(width), Int64(width),
               Int64(width), Int64(width), Int64(1), Float32(1e-6), width, rotary_dim)
        launch(
            _launch_qk_norm_rope, (*args, qo, ko), (BFloat16,) * 4 + (Float32, Int64, BFloat16, BFloat16), sig,
            rows, nq, nk, *query.stride()[:2], *key.stride()[:2], cos_sin_cache.shape[0], eps,
        )
    return qo, ko
