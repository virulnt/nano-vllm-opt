"""CuTe GDN 的 gated RMSNorm，保留模型中间值的 BF16 舍入点。"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass.cute.runtime import make_ptr

from .decode import _sum_k


@cute.jit
def _gated_rows(tile: Int32, x: cute.Pointer, z: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, heads: Int32, z_stride: Int64, eps: Float32):
    tid, _, _ = cute.arch.thread_idx()
    group, lane = tid // 32, tid % 32
    head_row = tile * 4 + group
    if head_row < rows * heads:
        offset = Int64(head_row) * 128
        raw = cute.make_tensor(x + offset, (128,))
        dst = cute.make_tensor(out + offset, (128,))
        gate = cute.make_tensor(z + Int64(head_row // heads) * z_stride + (head_row % heads) * 128, (128,))
        w = cute.make_tensor(weight, (128,))
        vals = cute.make_rmem_tensor(4, Float32)
        ss = Float32(0)
        for i in cutlass.range_constexpr(4):
            v = Float32(raw[lane + i * 32])
            vals[i] = v
            ss = cute.math.fma(v, v, ss)
        inv = cute.math.rsqrt(_sum_k(ss, 1) * (1.0 / 128) + eps)
        for i in cutlass.range_constexpr(4):
            v = lane + i * 32
            normalized = BFloat16(vals[i] * inv)
            weighted = BFloat16(Float32(normalized) * Float32(w[v]))
            zv = Float32(gate[v])
            silu = zv / (1.0 + cute.math.exp(-zv))
            dst[v] = BFloat16(Float32(weighted) * silu)


@cute.kernel
def _gated_norm(x: cute.Pointer, z: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, heads: Int32, z_stride: Int64, eps: Float32):
    tile, _, _ = cute.arch.block_idx()
    _gated_rows(tile, x, z, weight, out, rows, heads, z_stride, eps)


@cute.jit
def _launch(x: cute.Pointer, z: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
            rows: Int32, heads: Int32, z_stride: Int64, eps: Float32, stream: cuda.CUstream):
    _gated_norm(x, z, weight, out, rows, heads, z_stride, eps).launch(
        grid=(cute.ceil_div(rows * heads, 4), 1, 1), block=(128, 1, 1), stream=stream,
    )


@cache
def _compile(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up CuTe GDN gated epilogue before CUDA graph capture")
    ptrs = [make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2) for _ in range(4)]
    return cute.compile(_launch, *ptrs, Int32(5), Int32(32), Int64(8192), Float32(1e-6), cuda.CUstream(0),
                        options="--enable-tvm-ffi")


def _check_gated_inputs(x, z, weight, out):
    if x.ndim != 3:
        raise ValueError("x must be [rows, heads, 128]")
    rows, heads, v = x.shape
    device = x.device
    if (not 0 < rows * heads <= 2**31 - 4 or v != 128 or z.shape != x.shape or out.shape != x.shape
            or weight.shape != (128,) or not x.is_contiguous() or not weight.is_contiguous()
            or not out.is_contiguous() or z.stride()[1:] != (128, 1)
            or (rows > 1 and z.stride(0) < heads * 128) or device.type != "cuda"
            or any(t.device != device or t.dtype != torch.bfloat16 for t in (x, z, weight, out))):
        raise ValueError("expected BF16 gated norm inputs on one CUDA device with dense head layout")


def gated_norm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, *, out: torch.Tensor,
               eps: float = 1e-6) -> torch.Tensor:
    """Decode / verify 收尾：同卡 BF16，x/out [rows,heads,128] 连续，z 可有行距；支持原地写 out=x。"""
    _check_gated_inputs(x, z, weight, out)
    rows, heads, _ = x.shape
    with torch.cuda.device(x.device):
        run = _compile(x.device)
        run(x.data_ptr(), z.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, heads, z.stride(0),
            eps, torch.cuda.current_stream().cuda_stream)
    return out
