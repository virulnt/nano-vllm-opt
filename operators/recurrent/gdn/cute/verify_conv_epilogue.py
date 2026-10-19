"""B1T5 实验收尾：同一 grid 的两组 CTA 分别执行 gated norm 和 conv checkpoint。"""
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass.cute.runtime import make_ptr

from .gated_norm import _gated_rows


@cute.kernel
def _kernel(raw: cute.Pointer, z: cute.Pointer, norm: cute.Pointer, qkv: cute.Pointer,
            history: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, qs: Int64, zs: Int64, eps: Float32):
    block, _, _ = cute.arch.block_idx()
    if block < 40:
        _gated_rows(block, raw, z, norm, raw, Int32(5), Int32(32), zs, eps)
    else:
        tid, _, _ = cute.arch.thread_idx()
        ch = (block - 40) * 128 + tid
        src = cute.make_tensor(slots, (1,))[0]
        ptr = history + cute.assume((src * 8192 + ch) * 4, divby=4)
        window = cute.make_rmem_tensor(4, BFloat16)
        cute.autovec_copy(cute.make_tensor(ptr, (4,)), window)
        for t in cutlass.range_constexpr(5):
            x = cute.make_tensor(qkv + t * qs + ch, (1,))[0]
            window[0], window[1], window[2], window[3] = window[1], window[2], window[3], x
            dst = cute.make_tensor(writes, (5,))[t]
            target = history + cute.assume((dst * 8192 + ch) * 4, divby=4)
            cute.autovec_copy(window, cute.make_tensor(target, (4,)))


@cute.jit
def _launch(raw: cute.Pointer, z: cute.Pointer, norm: cute.Pointer, qkv: cute.Pointer,
            history: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, qs: Int64, zs: Int64,
            eps: Float32, stream: cuda.CUstream):
    _kernel(raw, z, norm, qkv, history, slots, writes, qs, zs, eps).launch(
        grid=(104, 1, 1), block=(128, 1, 1), stream=stream)


@cache
def compile_epilogue(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('warm up Verify5 conv epilogue before capture')
    types = [BFloat16] * 5 + [Int64] * 2
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=8 if i == 4 else t.width // 8)
            for i, t in enumerate(types)]
    return cute.compile(_launch, *ptrs, Int64(8192), Int64(12288), Float32(1e-6), cuda.CUstream(0),
                        options='--enable-tvm-ffi')
