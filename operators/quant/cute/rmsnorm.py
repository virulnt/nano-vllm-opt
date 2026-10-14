"""Qwen3.5 Final RMSNorm：residual add + 1-centered RMSNorm，输出 BF16。"""

import math

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass.utils import SmemAllocator

from operators.common.cute.ffi import launch
from operators.common.cute.reduction import warp_sum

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
