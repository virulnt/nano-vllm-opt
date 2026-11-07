"""GDN W=4 depthwise conv。decode/verify 原地推进，prefill 先并行读旧 history 再发布新状态。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm

from operators.common.launch import launch


@cute.jit
def _check(ok):
    if not ok:
        llvm.inline_asm(None, [], 'trap;', '', has_side_effects=True)


@cute.jit
def _step(a, b, c, x, w):
    acc = Float32(a) * Float32(w[0])
    acc = cute.math.fma(Float32(b), Float32(w[1]), acc)
    acc = cute.math.fma(Float32(c), Float32(w[2]), acc)
    y = Float32(BFloat16(cute.math.fma(Float32(x), Float32(w[3]), acc)))
    return BFloat16(y * (1.0 / (1.0 + cute.math.exp(-y))))


@cute.kernel
def _update(x: cute.Pointer, pool: cute.Pointer, taps: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer,
            cu: cute.Pointer, rows: Int32, capacity: Int64, stride: Int64, width: Int32,
            channels: cutlass.Constexpr, multi: cutlass.Constexpr):
    tile, seq, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    ch = tile * 128 + tid
    slot = cute.make_tensor(slots + seq, (1,))[0]
    _check((slot >= 0) & (slot < capacity))
    lo, hi = Int64(seq), Int64(seq + 1)
    if cutlass.const_expr(multi):
        bounds = cute.make_tensor(cu + seq, (2,))
        lo, hi = bounds[0], bounds[1]
        _check((lo >= 0) & (hi > lo) & (hi <= rows) & (hi - lo <= width))
    if ch < channels:
        hist = cute.make_tensor(pool + (slot * channels + ch) * 4, (4,))
        a, b, c = hist[1], hist[2], hist[3]
        w = cute.make_tensor(taps + Int64(ch) * 4, (4,))
        for t in range(Int32(hi - lo)):
            dst = slot
            if cutlass.const_expr(multi):
                dst = cute.make_tensor(writes + Int64(seq) * width + t, (1,))[0]
                _check((dst >= 0) & (dst < capacity))
            elem = cute.make_tensor(x + (lo + t) * stride + ch, (1,))
            raw = elem[0]
            elem[0] = _step(a, b, c, raw, w)
            nxt = cute.make_tensor(pool + (dst * channels + ch) * 4, (4,))
            nxt[0], nxt[1], nxt[2], nxt[3] = a, b, c, raw
            a, b, c = b, c, raw


@cute.jit
def _launch_update(x: cute.Pointer, pool: cute.Pointer, taps: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer,
                   cu: cute.Pointer, rows: Int32, batch: Int32, capacity: Int64, stride: Int64, width: Int32,
                   channels: cutlass.Constexpr, multi: cutlass.Constexpr, stream: cuda.CUstream):
    _update(x, pool, taps, slots, writes, cu, rows, capacity, stride, width, channels, multi).launch(
        grid=(cute.ceil_div(channels, 128), batch, 1), block=(128, 1, 1), stream=stream)


def _validate(x, weight, pool, slots, batch):
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2 or x.stride(1) != 1
            or (x.size(0) > 1 and x.stride(0) < x.size(1)) or not 0 < x.size(1) < 2**31
            or x.size(0) >= 2**31 or not 0 <= batch <= 65535):
        raise ValueError('expected packed BF16 CUDA [T,C]')
    if weight.shape != (x.size(1), 4) or not weight.is_contiguous() or weight.device != x.device or weight.dtype != x.dtype:
        raise ValueError('expected contiguous BF16 [C,4] taps')
    if (pool is None) != (slots is None):
        raise ValueError('pool and slots must be provided together')
    if pool is not None and (pool.ndim != 3 or pool.shape[1:] != weight.shape or pool.dtype != x.dtype
                             or pool.device != x.device or not pool.is_contiguous() or slots.device != x.device
                             or slots.dtype != torch.int64 or slots.shape != (batch,) or not slots.is_contiguous()):
        raise ValueError('invalid history pool or slots')


def _packed(x, pool, weight, slots, writes=None, cu=None):
    batch = slots.numel()
    _validate(x, weight, pool, slots, batch)
    multi = writes is not None
    if multi and (writes.ndim != 2 or writes.size(0) != batch or not 0 < writes.size(1) < 2**31
                  or cu.shape != (batch + 1,) or not batch <= x.size(0) <= batch * writes.size(1)
                  or any(t.device != x.device or t.dtype != torch.int64 or not t.is_contiguous() for t in (cu, writes))):
        raise ValueError('invalid packed verify metadata')
    if not multi and batch != x.size(0):
        raise ValueError('one slot required per decode token')
    if batch:
        launch(_launch_update, (x, pool, weight, slots, writes if multi else slots, cu if multi else slots),
               (BFloat16,) * 3 + (Int64,) * 3, (Int32, Int32, Int64, Int64, Int32, x.size(1), multi),
               x.size(0), batch, pool.size(0), x.stride(0), writes.size(1) if multi else 1)
    return x


def causal_conv_update_packed(projected_qkv, conv_state, weight, state_slots):
    return _packed(projected_qkv, conv_state, weight, state_slots)


def causal_conv_update_packed_multi(projected_qkv, conv_state, weight, state_slots, out_slots, verify_cu):
    return _packed(projected_qkv, conv_state, weight, state_slots, out_slots, verify_cu)


@cute.jit
def _head_inv(values, lane):
    # 相邻两条 lane 串联累加八个元素，保留 FlashInfer normalize_qk 的求和顺序。
    ss = Float32(0)
    for i in cutlass.range_constexpr(4):
        ss = cute.math.fma(values[i], values[i], ss)
    neighbor = cute.arch.shuffle_sync_bfly(ss, 1)
    if lane % 2 == 1:
        ss = neighbor
        for i in cutlass.range_constexpr(4):
            ss = cute.math.fma(values[i], values[i], ss)
    for j in cutlass.range_constexpr(4):
        ss += cute.arch.shuffle_sync_bfly(ss, 16 >> j)
    neighbor = cute.arch.shuffle_sync_bfly(ss, 1)
    if lane % 2 == 0:
        ss = neighbor
    return cute.math.rsqrt(ss + 1e-6)


@cute.kernel
def _prefill(x: cute.Pointer, weight: cute.Pointer, cu: cute.Pointer, pool: cute.Pointer, slots: cute.Pointer,
             q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, rows: Int32, batch: Int32, capacity: Int64, stride: Int64,
             channels: cutlass.Constexpr, key_dim: cutlass.Constexpr, norm: cutlass.Constexpr,
             cached: cutlass.Constexpr, publish: cutlass.Constexpr):
    item, tile, _ = cute.arch.block_idx()
    lane, _, _ = cute.arch.thread_idx()
    bounds = cute.make_tensor(cu, (batch + 1,))
    _check((bounds[0] == 0) & (bounds[batch] == rows))
    seq = item
    if cutlass.const_expr(not publish):
        seq, end = Int32(0), batch
        while seq < end:
            mid = (seq + end) // 2
            if bounds[mid + 1] <= item:
                seq = mid + 1
            else:
                end = mid
        _check(seq < batch)
    lo, hi = Int64(bounds[seq]), Int64(bounds[seq + 1])
    _check((lo >= 0) & (hi <= rows) & (lo <= hi))
    slot = Int64(0)
    if cutlass.const_expr(cached):
        slot = cute.make_tensor(slots + seq, (1,))[0]
        _check((slot >= 0) & (slot < capacity))
    values = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        ch = tile * 128 + lane * 4 + i
        if (ch < channels) & (hi > lo):
            if cutlass.const_expr(publish):
                hist = cute.make_tensor(pool + (slot * channels + ch) * 4, (4,))
                nxt = cute.make_rmem_tensor((4,), BFloat16)
                for j in cutlass.range_constexpr(4):
                    pos = hi - 4 + j
                    if pos >= lo:
                        nxt[j] = cute.make_tensor(x + pos * stride + ch, (1,))[0]
                    else:
                        nxt[j] = hist[4 + pos - lo]
                for j in cutlass.range_constexpr(4):
                    hist[j] = nxt[j]
            else:
                _check((lo <= item) & (item < hi))
                prev = cute.make_rmem_tensor((4,), BFloat16)
                for j in cutlass.range_constexpr(4):
                    pos = Int64(item) - 3 + j
                    p = BFloat16(0)
                    if pos >= lo:
                        p = cute.make_tensor(x + pos * stride + ch, (1,))[0]
                    elif cutlass.const_expr(cached):
                        p = cute.make_tensor(pool + (slot * channels + ch) * 4, (4,))[4 + pos - lo]
                    prev[j] = p
                w = cute.make_tensor(weight + Int64(ch) * 4, (4,))
                values[i] = Float32(_step(prev[0], prev[1], prev[2], prev[3], w))
    if cutlass.const_expr(not publish):
        inv = Float32(1)
        if (tile * 128 < 2 * key_dim) & norm:
            inv = _head_inv(values, lane)
        for i in cutlass.range_constexpr(4):
            ch = tile * 128 + lane * 4 + i
            if key_dim == 0:
                if ch < channels:
                    cute.make_tensor(q + Int64(item) * channels + ch, (1,))[0] = BFloat16(values[i])
            else:
                if ch < key_dim:
                    cute.make_tensor(q + Int64(item) * key_dim + ch, (1,))[0] = BFloat16(values[i] * inv)
                elif ch < 2 * key_dim:
                    cute.make_tensor(k + Int64(item) * key_dim + ch - key_dim, (1,))[0] = BFloat16(values[i] * inv)
                else:
                    off = Int64(item) * (channels - 2 * key_dim) + ch - 2 * key_dim
                    cute.make_tensor(v + off, (1,))[0] = BFloat16(values[i])


@cute.jit
def _launch_prefill(x: cute.Pointer, w: cute.Pointer, cu: cute.Pointer, pool: cute.Pointer, slots: cute.Pointer,
                    q: cute.Pointer, k: cute.Pointer, v: cute.Pointer, rows: Int32, batch: Int32, capacity: Int64,
                    stride: Int64, c: cutlass.Constexpr, kd: cutlass.Constexpr, norm: cutlass.Constexpr,
                    cached: cutlass.Constexpr, stream: cuda.CUstream):
    _prefill(x, w, cu, pool, slots, q, k, v, rows, batch, capacity, stride, c, kd, norm, cached, False).launch(
        grid=(rows, cute.ceil_div(c, 128), 1), block=(32, 1, 1), stream=stream)
    if cutlass.const_expr(cached):
        _prefill(x, w, cu, pool, slots, q, k, v, rows, batch, capacity, stride, c, kd, norm, cached, True).launch(
            grid=(batch, cute.ceil_div(c, 128), 1), block=(32, 1, 1), stream=stream)


def _varlen(x, w, cu, pool, slots, kd, norm):
    batch = cu.numel() - 1
    _validate(x, w, pool, slots, batch)
    rows, c = x.shape
    if (cu.ndim != 1 or cu.dtype not in (torch.int32, torch.int64) or cu.device != x.device or not cu.is_contiguous()
            or (not batch and rows) or c > 128 * 65535):
        raise ValueError('invalid packed convolution dimensions or prefix sums')
    if kd and (kd <= 0 or kd % 128 or c % 128 or c <= 2 * kd):
        raise ValueError('invalid Q/K/V geometry')
    if kd:
        q, k, v = (x.new_empty((rows, h // 128, 128)) for h in (kd, kd, c - 2 * kd))
    else:
        q = k = v = x.new_empty((rows, c))
    if rows:
        cached = pool is not None
        index = Int64 if cu.dtype == torch.int64 else Int32
        launch(_launch_prefill, (x, w, cu, pool if cached else x, slots if cached else cu, q, k, v),
               (BFloat16, BFloat16, index, BFloat16, Int64 if cached else index) + (BFloat16,) * 3,
               (Int32, Int32, Int64, Int64, c, kd, norm, cached), rows, batch,
               pool.size(0) if cached else 0, x.stride(0))
    return (q, k, v) if kd else q


def causal_conv1d_prefill_varlen(x, weight, cu_seqlens, conv_state, state_slots):
    return _varlen(x, weight, cu_seqlens, conv_state, state_slots, 0, False)


def causal_conv1d_prefill_varlen_qkv(x, weight, cu_seqlens, conv_state, state_slots, *, key_dim, head_dim=128,
                                     normalize_qk=True):
    if head_dim != 128 or key_dim <= 0:
        raise ValueError('expected 128-wide heads')
    return _varlen(x, weight, cu_seqlens, conv_state, state_slots, key_dim, normalize_qk)
