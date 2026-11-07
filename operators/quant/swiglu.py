"""MLP gate/up → 模型 dtype 舍入 → per-token E4M3 和 FP32 scale。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, cute
from cutlass.utils import SmemAllocator

from operators.common.launch import launch
from operators.quant.encode_fp8 import THREADS as _THREADS
from operators.quant.encode_fp8 import div_rn, encode, store_row


@cute.kernel
def _silu(x: cute.Pointer, out: cute.Pointer, scales: cute.Pointer, stride: Int64,
          width: cutlass.Constexpr):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    src = cute.make_tensor(x + Int64(row) * stride, (2 * width,))
    dst = cute.make_tensor(out + Int64(row) * width, (width,))
    values = cute.make_rmem_tensor((cute.ceil_div(width, _THREADS),), src.element_type)
    peaks = SmemAllocator().allocate_tensor(Float32, cute.make_layout(_THREADS // 32))
    peak = Float32(0)
    for i in cutlass.range_constexpr(cute.size(values)):
        col = tid + i * _THREADS
        if col < width:
            gate = Float32(src[col])
            # 在 SiLU * up 之后才舍回模型 dtype。
            value = src.element_type(div_rn(gate, 1.0 + cute.math.exp(-gate)) * Float32(src[col + width]))
            values[i] = value
            v = Float32(value)
            if v > peak:
                peak = v
            elif -v > peak:
                peak = -v
    store_row(values, dst, scales, row, tid, peak, peaks, width)


@cute.jit
def _launch(x: cute.Pointer, out: cute.Pointer, scales: cute.Pointer, rows: Int32, stride: Int64,
            width: cutlass.Constexpr, stream: cuda.CUstream):
    _silu(x, out, scales, stride, width).launch(grid=(rows, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@cute.jit
def _warp_peak(v):
    for i in cutlass.range_constexpr(5):
        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, 16 >> i))
    return v


@cute.kernel
def _silu_tiles(x: cute.Pointer, y: cute.Pointer, peaks: cute.Pointer, stride: Int64):
    tile, row, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    # 将单个 12288 列 token 分到 32 个 CTA；第二阶段每个 warp 恰好读齐全部局部峰值。
    src = cute.make_tensor(x + Int64(row) * stride + tile * 384, (12288 + 384,))
    dst = cute.make_tensor(y + (Int64(row) * 32 + tile) * 384, (384,))
    peak = Float32(0)
    for i in cutlass.range_constexpr(3):
        j = tid + i * 128
        g = Float32(src[j])
        val = BFloat16(div_rn(g, 1.0 + cute.math.exp(-g)) * Float32(src[12288 + j]))
        dst[j] = val
        v = Float32(val)
        peak = cute.arch.fmax(peak, cute.arch.fmax(v, -v))
    peak = _warp_peak(peak)
    scratch = SmemAllocator().allocate_tensor(Float32, cute.make_layout(4))
    if tid % 32 == 0:
        scratch[tid // 32] = peak
    cute.arch.sync_threads()
    if tid == 0:
        for i in cutlass.range_constexpr(4):
            peak = cute.arch.fmax(peak, scratch[i])
        cute.make_tensor(peaks + row * 32 + tile, (1,))[0] = peak


@cute.kernel
def _quant_tiles(y: cute.Pointer, peaks: cute.Pointer, q: cute.Pointer, s: cute.Pointer):
    tile, row, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    peak = _warp_peak(cute.make_tensor(peaks + row * 32, (32,))[tid % 32])
    scale = Float32(1)
    if peak > 0:
        scale = div_rn(peak, Float32(448))
    if (tile == 0) & (tid == 0):
        cute.make_tensor(s + row, (1,))[0] = scale
    inv = div_rn(Float32(1), scale)
    base = (Int64(row) * 32 + tile) * 384
    src, dst = cute.make_tensor(y + base, (384,)), cute.make_tensor(q + base, (384,))
    for i in cutlass.range_constexpr(3):
        j = tid + i * 128
        dst[j] = encode(Float32(src[j]), scale, inv)


@cute.jit
def _launch_tiles(x: cute.Pointer, y: cute.Pointer, peaks: cute.Pointer, q: cute.Pointer, s: cute.Pointer,
                  rows: Int32, stride: Int64, stream: cuda.CUstream):
    _silu_tiles(x, y, peaks, stride).launch(grid=(32, rows, 1), block=(128, 1, 1), stream=stream)
    _quant_tiles(y, peaks, q, s).launch(grid=(32, rows, 1), block=(128, 1, 1), stream=stream)


def silu_and_mul_quantized_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA FP16/BF16 [..., 2K]，末维连续；返回连续的 [..., K] payload 和 [...] scale。"""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("SiluAndMul requires a CUDA fp16/bf16 input")
    if x.ndim < 2 or x.stride(-1) != 1:
        raise RuntimeError("SiluAndMul requires at least 2 dims and a contiguous last dimension")
    if not x.size(-1) or x.size(-1) % 2:
        raise RuntimeError("SiluAndMul input last dim must be even and nonzero")
    width = x.size(-1) // 2
    flat = x.reshape(-1, 2 * width)
    if flat.size(0) >= 2**31 or 2 * width >= 2**31:
        raise RuntimeError("SiluAndMul rows and last dimension must fit in int32")
    out = torch.empty((*x.shape[:-1], width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
    if flat.size(0):
        dtype = BFloat16 if x.dtype == torch.bfloat16 else Float16
        if width == 12288 and flat.size(0) <= 4 and dtype is BFloat16 and torch.cuda.get_device_capability(x.device) == (12, 0):
            y = flat.new_empty((flat.size(0), width))
            peaks = torch.empty((flat.size(0), 32), device=x.device, dtype=torch.float32)
            launch(_launch_tiles, (flat, y, peaks, out, scales), (dtype, dtype, Float32, Float8E4M3FN, Float32),
                   (Int32, Int64), flat.size(0), flat.stride(0))
            return out, scales
        launch(_launch, (flat, out, scales), (dtype, Float8E4M3FN, Float32),
               (Int32, Int64, width), flat.size(0), flat.stride(0))
    return out, scales
