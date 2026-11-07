"""每个 warp 独占一个 (token, head)，K/V 的非有限判定彼此独立。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm

from operators.common.launch import launch
from operators.kv import KV_SCALE_MIN
from operators.quant.encode_fp8 import div_rn


@cute.jit
def _copy(src, dst, scales, index, lane, dim: cutlass.Constexpr, quant: cutlass.Constexpr):
    if cutlass.const_expr(quant):
        peak = Float32(0)
        for i in cutlass.range_constexpr(cute.ceil_div(dim, 32)):
            col = lane + i * 32
            if col < dim:
                x = Float32(src[col])
                if x != x:  # noqa: PLR0124
                    peak = Float32(float('inf'))
                else:
                    peak = cute.arch.fmax(peak, cute.arch.fmax(x, -x))
        for j in cutlass.range_constexpr(5):
            peak = cute.arch.fmax(peak, cute.arch.shuffle_sync_bfly(peak, 16 >> j))
        valid = peak != float('inf')
        scale = Float32(1)
        if valid:
            scale = cute.arch.fmax(div_rn(peak, Float32(448)), Float32(KV_SCALE_MIN))
        if lane == 0:
            cute.make_tensor(scales + index, (1,))[0] = scale
        for i in cutlass.range_constexpr(cute.ceil_div(dim, 32)):
            col = lane + 32 * i
            if col < dim:
                q = Float32(0)
                if valid:
                    q = div_rn(Float32(src[col]), scale)
                    q = -cute.arch.fmax(-448.0, -cute.arch.fmax(-448.0, q))
                dst[col] = Float8E4M3FN(q)
    else:
        for i in cutlass.range_constexpr(cute.ceil_div(dim, 32)):
            col = lane + 32 * i
            if col < dim:
                dst[col] = src[col]


@cute.kernel
def _store(k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer, kc: cute.Pointer, vc: cute.Pointer,
           ks: cute.Pointer, vs: cute.Pointer, capacity: Int64, kt: Int64, kh: Int64, vt: Int64, vh: Int64,
           heads: cutlass.Constexpr, dim: cutlass.Constexpr, quant: cutlass.Constexpr):
    t, h, _ = cute.arch.block_idx()
    lane, _, _ = cute.arch.thread_idx()
    slot = cute.make_tensor(slots + t, (1,))[0]
    if (slot < -1) | (slot >= capacity):
        llvm.inline_asm(None, [], 'trap;', '', has_side_effects=True)
    if slot >= 0:
        idx = Int64(slot) * heads + h
        _copy(cute.make_tensor(k + t * kt + h * kh, (dim,)), cute.make_tensor(kc + idx * dim, (dim,)),
              ks, idx, lane, dim, quant)
        _copy(cute.make_tensor(v + t * vt + h * vh, (dim,)), cute.make_tensor(vc + idx * dim, (dim,)),
              vs, idx, lane, dim, quant)


@cute.jit
def _launch(k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer, kc: cute.Pointer, vc: cute.Pointer,
            ks: cute.Pointer, vs: cute.Pointer, rows: Int32, capacity: Int64, kt: Int64, kh: Int64, vt: Int64,
            vh: Int64, heads: cutlass.Constexpr, dim: cutlass.Constexpr, quant: cutlass.Constexpr, stream: cuda.CUstream):
    _store(k, v, slots, kc, vc, ks, vs, capacity, kt, kh, vt, vh, heads, dim, quant).launch(
        grid=(rows, heads, 1), block=(32, 1, 1), stream=stream)


def scatter(k, v, slots, kc, vc, ks=None, vs=None):
    quant = ks is not None
    tensors = (k, v, slots, kc, vc, ks, vs) if quant else (k, v, slots, kc, vc, kc, vc)
    if not k.is_cuda or any(t.device != k.device for t in tensors):
        raise RuntimeError('KV tensors must share a CUDA device')
    if (k.ndim != 3 or v.shape != k.shape or v.dtype != k.dtype or k.dtype not in (torch.bfloat16, torch.float16)
            or k.stride(-1) != 1 or v.stride(-1) != 1):
        raise RuntimeError('invalid KV input')
    rows, heads, dim = k.shape
    if not 0 < heads <= 65535 or not 0 < dim or rows >= 2**31 or (quant and dim > 1024):
        raise RuntimeError('invalid KV dimensions')
    if not quant and (k.stride(1) != dim or v.stride(1) != dim):
        raise RuntimeError('key/value token rows must be contiguous')
    if (kc.ndim != 4 or vc.shape != kc.shape or kc.shape[2:] != (heads, dim) or not kc.is_contiguous()
            or not vc.is_contiguous() or slots.shape != (rows,) or slots.dtype != torch.int32 or not slots.is_contiguous()):
        raise RuntimeError('invalid KV cache or slot_mapping')
    if kc.dtype != (torch.float8_e4m3fn if quant else k.dtype) or vc.dtype != kc.dtype:
        raise TypeError('invalid KV cache dtype')
    if quant and any(t.dtype != torch.float32 or t.shape != kc.shape[:-1] or not t.is_contiguous() for t in (ks, vs)):
        raise ValueError('invalid FP8 KV scales')
    if rows:
        dtype = BFloat16 if k.dtype == torch.bfloat16 else Float16
        dst = Float8E4M3FN if quant else dtype
        launch(_launch, tensors, (dtype, dtype, Int32, dst, dst) + ((Float32,) if quant else (dst,)) * 2,
               (Int32, Int64, Int64, Int64, Int64, Int64, heads, dim, quant), rows, kc.size(0) * kc.size(1),
               *k.stride()[:2], *v.stride()[:2])
