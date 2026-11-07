"""每个 CTA 量化一个 token；可融合 RMSNorm、residual 或输出门控。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, cute
from cutlass.utils import SmemAllocator

from operators.common.launch import launch
from operators.common.warp_sum import warp_sum
from operators.quant.encode_fp8 import THREADS, div_rn, encode, store_row


@cute.kernel
def _produce(x: cute.Pointer, aux: cute.Pointer, wt: cute.Pointer, residual_out: cute.Pointer,
             out: cute.Pointer, scales: cute.Pointer, xt: Int64, xh: Int64, at: Int64, ah: Int64,
             eps: Float32, offset: Float32, d: cutlass.Constexpr, heads: cutlass.Constexpr, mode: cutlass.Constexpr):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane, warp = tid % 32, tid // 32
    width = d * heads
    src = cute.make_tensor(x + Int64(row) * xt, cute.make_layout((heads, d), stride=(xh, 1)))
    side = cute.make_tensor(aux + Int64(row) * at, cute.make_layout((heads, d), stride=(ah, 1)))
    weights = cute.make_tensor(wt, (d,))
    res = cute.make_tensor(residual_out + Int64(row) * width, (width,))
    dst = cute.make_tensor(out + Int64(row) * width, (width,))
    smem = SmemAllocator()
    scratch = smem.allocate_tensor(Float32, cute.make_layout(THREADS // 32))
    inv = Float32(1)
    head_inv = smem.allocate_tensor(Float32, cute.make_layout(heads))
    if cutlass.const_expr(mode == 'gdn'):
        for h in cutlass.range(warp, heads, THREADS // 32):
            ss = Float32(0)
            for j in cutlass.range_constexpr(cute.ceil_div(d, 32)):
                col = lane + j * 32
                if col < d:
                    v = Float32(src[h, col])
                    ss += v * v
            ss = warp_sum(ss)
            if lane == 0:
                head_inv[h] = cute.math.rsqrt(ss / d + eps)
        cute.arch.sync_threads()
    if cutlass.const_expr(mode == 'norm' or mode == 'residual'):
        ss = Float32(0)
        for i in cutlass.range_constexpr(cute.ceil_div(d, THREADS)):
            col = tid + i * THREADS
            if col < d:
                v = Float32(src[0, col])
                if cutlass.const_expr(mode == 'residual'):
                    v += Float32(side[0, col])
                    res[col] = src.element_type(v)
                ss += v * v
        ss = warp_sum(ss)
        if lane == 0:
            scratch[warp] = ss
        cute.arch.sync_threads()
        ss = Float32(0)
        for w in cutlass.range_constexpr(THREADS // 32):
            ss += scratch[w]
        inv = cute.math.rsqrt(ss / d + eps)
        cute.arch.sync_threads()
    values = cute.make_rmem_tensor((cute.ceil_div(width, THREADS),), src.element_type)
    peak = Float32(0)
    for i in cutlass.range_constexpr(cute.size(values)):
        col = tid + i * THREADS
        if col < width:
            h, j = col // d, col % d
            v = Float32(src[h, j])
            if cutlass.const_expr(mode == 'residual'):
                v += Float32(side[h, j])
            if cutlass.const_expr(mode == 'residual' or mode == 'norm'):
                v = v * inv * (Float32(weights[j]) + offset)
            if cutlass.const_expr(mode == 'attention' or mode == 'gdn'):
                g = Float32(side[h, j])
                den = 1.0 + cute.math.exp(-g)
                if cutlass.const_expr(mode == 'attention'):
                    v *= Float32(src.element_type(div_rn(Float32(1), den)))
                else:
                    n = src.element_type(v * head_inv[h])
                    v = Float32(src.element_type(Float32(n) * Float32(weights[j]))) * div_rn(g, den)
            values[i] = src.element_type(v)
            rounded = Float32(values[i])
            peak = cute.arch.fmax(peak, cute.arch.fmax(rounded, -rounded))
    store_row(values, dst, scales, row, tid, peak, scratch, width)


@cute.jit
def _launch(x: cute.Pointer, aux: cute.Pointer, wt: cute.Pointer, res: cute.Pointer, out: cute.Pointer,
            scales: cute.Pointer, rows: Int32, xt: Int64, xh: Int64, at: Int64, ah: Int64,
            eps: Float32, offset: Float32, d: cutlass.Constexpr, heads: cutlass.Constexpr, mode: cutlass.Constexpr,
            stream: cuda.CUstream):
    _produce(x, aux, wt, res, out, scales, xt, xh, at, ah, eps, offset, d, heads, mode).launch(
        grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream)


@cute.kernel
def _gdn_output(x: cute.Pointer, z: cute.Pointer, w: cute.Pointer, q: cute.Pointer, s: cute.Pointer,
            xt: Int64, xh: Int64, zt: Int64, zh: Int64, eps: Float32):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    head, lane = tid // 32, tid % 32
    raw = cute.make_tensor(x + Int64(row) * xt + head * xh, (128,))
    gate = cute.make_tensor(z + Int64(row) * zt + head * zh, (128,))
    wt = cute.make_tensor(w, (128,))
    dst = cute.make_tensor(q + (Int64(row) * 32 + head) * 128, (128,))
    vals = cute.make_rmem_tensor(4, Float32)
    ss = Float32(0)
    for i in cutlass.range_constexpr(4):
        v = Float32(raw[lane + i * 32])
        vals[i] = v
        ss = cute.math.fma(v, v, ss)
    r = cute.math.rsqrt(warp_sum(ss) * (1.0 / 128) + eps)
    peak = Float32(0)
    for i in cutlass.range_constexpr(4):
        k = lane + i * 32
        weight = BFloat16(Float32(BFloat16(vals[i] * r)) * Float32(wt[k]))
        zv = Float32(gate[k])
        vals[i] = Float32(BFloat16(Float32(weight) * div_rn(zv, 1.0 + cute.math.exp(-zv))))
        peak = cute.arch.fmax(peak, cute.arch.fmax(vals[i], -vals[i]))
    for i in cutlass.range_constexpr(5):
        peak = cute.arch.fmax(peak, cute.arch.shuffle_sync_bfly(peak, 16 >> i))
    peaks = SmemAllocator().allocate_tensor(Float32, cute.make_layout(32))
    if lane == 0:
        peaks[head] = peak
    cute.arch.sync_threads()
    peak = peaks[lane]
    for i in cutlass.range_constexpr(5):
        peak = cute.arch.fmax(peak, cute.arch.shuffle_sync_bfly(peak, 16 >> i))
    scale = Float32(1)
    if peak > 0:
        scale = div_rn(peak, Float32(448))
    if tid == 0:
        cute.make_tensor(s + row, (1,))[0] = scale
    inv = div_rn(Float32(1), scale)
    for i in cutlass.range_constexpr(4):
        dst[lane + i * 32] = encode(vals[i], scale, inv)


@cute.jit
def _launch_gdn_output(x: cute.Pointer, z: cute.Pointer, w: cute.Pointer, q: cute.Pointer, s: cute.Pointer,
                  rows: Int32, xt: Int64, xh: Int64, zt: Int64, zh: Int64, eps: Float32, stream: cuda.CUstream):
    _gdn_output(x, z, w, q, s, xt, xh, zt, zh, eps).launch(grid=(rows, 1, 1), block=(1024, 1, 1), stream=stream)


def quantize_activation(mode, x, aux=None, weight=None, eps=0.0, offset=0.0):
    gated = mode in ('gdn', 'attention')
    if (not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16) or not x.ndim or x.stride(-1) != 1
            or (gated and x.ndim != 3) or (mode in ('norm', 'residual') and x.ndim < 2) or not x.size(-1)):
        raise ValueError(f'invalid {mode} producer input')
    d = x.size(-1)
    if weight is not None and (weight.shape != (d,) or weight.dtype != x.dtype or weight.device != x.device
                               or not weight.is_contiguous()):
        raise ValueError('invalid RMSNorm weight')
    if aux is not None and (aux.shape != x.shape or aux.dtype != x.dtype or aux.device != x.device or aux.stride(-1) != 1):
        raise ValueError('invalid gate or residual')
    src = x if gated else x.reshape(-1, 1, d)
    side = src if aux is None else (aux if gated else aux.reshape(-1, 1, d))
    rows, heads, _ = src.shape
    if not heads or rows >= 2**31 or heads * d >= 2**31:
        raise ValueError('invalid producer dimensions')
    q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((rows,) if gated else x.shape[:-1], device=x.device, dtype=torch.float32)
    res = torch.empty(x.shape, device=x.device, dtype=x.dtype) if mode == 'residual' else src
    if rows:
        dtype = BFloat16 if x.dtype == torch.bfloat16 else Float16
        if mode == 'gdn' and rows <= 4 and heads == 32 and d == 128 and dtype is BFloat16:
            launch(_launch_gdn_output, (src, side, weight, q, s), (dtype, dtype, dtype, Float8E4M3FN, Float32),
                   (Int32, Int64, Int64, Int64, Int64, Float32), rows, *src.stride()[:2], *side.stride()[:2], eps)
            return q, s
        launch(_launch, (src, side, src if weight is None else weight, res, q, s), (dtype,) * 4 + (Float8E4M3FN, Float32),
               (Int32, Int64, Int64, Int64, Int64, Float32, Float32, d, heads, mode),
               rows, *src.stride()[:2], *side.stride()[:2], eps, offset)
    return (q, s, res) if mode == 'residual' else (q, s)
