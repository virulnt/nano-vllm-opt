"""SM120 五位置验证：Verify5.kernel 推进递归；融合卷积时再发射收尾 grid。

第一趟读取源 history、写逐位置 recurrent 快照和 raw；第二趟就地 gated norm 并写
conv 快照。两个 grid 在同一流依次发射，避免覆盖第一趟其他 CTA 仍在读的源槽。
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.utils import SmemAllocator

from operators.common.warp_sum import warp_sum_k as _sum_k

from .gated_norm import _gated_rows


class Verify5:
    """SM120 BF16 verify：CTA 预计算最多五步的 Q/K 与门控，跨步保留 BF16 状态。"""

    def __init__(self, tile, split, full, fused_conv=False):
        self.fused_conv = fused_conv
        self.tile = tile
        self.split = split
        self.full = full

    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer, out: cute.Pointer,
                 batch: Int32, capacity: Int64, rows: Int64, width: Int32, qs: Int64, bs: Int64,
                 scale: Float32, eps: Float32, stream: cuda.CUstream):
        self.kernel(qkv, ba, a_log, bias, pool, slots, writes, cu, out, qkv, qkv, capacity, rows, qs, bs, scale, eps).launch(
            grid=(32 * (128 // self.tile), batch, 1), block=(self.tile * self.split, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
               pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer, out: cute.Pointer,
               history: cute.Pointer, weight: cute.Pointer, capacity: Int64, rows: Int64, qs: Int64,
               bs: Int64, scale: Float32, eps: Float32):
        bx, seq, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        tile, split = self.tile, self.split
        hv = bx // (128 // tile)
        v0 = (bx % (128 // tile)) * tile
        part, vc = warp % split, (warp // split) * 32 + (lane % 8) * 4
        kr = part * 4 + lane // 8
        bounds = cute.make_tensor(cu + seq, (2,))
        lo, hi = bounds[0], bounds[1]
        src = cute.make_tensor(slots + seq, (1,))[0]
        if (lo < 0) | (hi > rows) | (hi <= lo) | (hi - lo > 5) | (src < 0) | (src >= capacity):
            llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
        if cutlass.const_expr(self.full):
            # rows == batch * width 由 host 形状确定；仍检查设备上的行边界。
            if (hi - lo != 5) | (lo != Int64(seq) * 5):
                llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
            lo = Int64(seq) * 5
            n = Int32(5)
        else:
            n = Int32(hi - lo)
        sm = SmemAllocator()
        aux = sm.allocate_tensor(Float32, cute.make_layout(5 * 258))
        values = sm.allocate_tensor(Float32, cute.make_layout(5 * tile))
        destinations = sm.allocate_tensor(Int64, cute.make_layout(5))
        # 下一步写另一个缓冲区；连续两次跨 warp 归约之间不再需要读后 barrier。
        pred_part = sm.allocate_tensor(Float32, cute.make_layout(2 * tile * split))
        raw_part = sm.allocate_tensor(Float32, cute.make_layout(5 * tile * split))
        carry = cute.make_rmem_tensor((32 // split, 4), BFloat16)
        base = pool + cute.assume((src * 32 + hv) * 16384 + v0 + vc, divby=4)
        for i in cutlass.range_constexpr(32 // split):
            kpos = (kr + i * 4 * split) ^ ((hv * 16) % 128)
            buf = cute.make_rmem_tensor(4, BFloat16)
            cute.autovec_copy(cute.make_tensor(base + cute.assume(kpos * 128, divby=128), (4,)), buf)
            for e in cutlass.range_constexpr(4):
                carry[i, e] = buf[e]

        if cutlass.const_expr(self.fused_conv):
            # 对齐独立卷积路径：卷积和 SiLU 后各舍入一次 BF16。
            for idx in range(tid, 256 + tile, tile * split):
                ch = (hv // 2) * 128 + idx % 128 + (idx // 128) * 2048
                if idx >= 256:
                    ch = 4096 + hv * 128 + v0 + idx - 256
                h = cute.make_rmem_tensor(4, BFloat16)
                w = cute.make_rmem_tensor(4, BFloat16)
                cute.autovec_copy(cute.make_tensor(history + cute.assume((src * 8192 + ch) * 4, divby=4), (4,)), h)
                cute.autovec_copy(cute.make_tensor(weight + cute.assume(ch * 4, divby=4), (4,)), w)
                a, b, c = h[1], h[2], h[3]
                for t in cutlass.range_constexpr(5):
                    x = cute.make_tensor(qkv + (lo + t) * qs + ch, (1,))[0]
                    acc = Float32(a) * Float32(w[0])
                    acc = cute.math.fma(Float32(b), Float32(w[1]), acc)
                    acc = cute.math.fma(Float32(c), Float32(w[2]), acc)
                    acc = Float32(BFloat16(cute.math.fma(Float32(x), Float32(w[3]), acc)))
                    y = Float32(BFloat16(acc * (1.0 / (1.0 + cute.math.exp(-acc)))))
                    if idx < 256:
                        aux[t * 258 + idx] = y
                    else:
                        values[t * tile + idx - 256] = y
                    a, b, c = b, c, x
            cute.arch.sync_threads()
        # 时间维的输入互不依赖；每个 warp 先为一个位置准备 Q/K 和门控，再开始串行递归。
        for u in range(warp, n, (tile // 32) * split):
            tok = qkv + (lo + u) * qs + (hv // 2) * 128
            q = cute.make_tensor(tok, (128,))
            k = cute.make_tensor(tok + 2048, (128,))
            qn, kn = Float32(0), Float32(0)
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.fused_conv):
                    qv = aux[u * 258 + j * 32 + lane]
                    kv = aux[u * 258 + 128 + j * 32 + lane]
                else:
                    qv, kv = Float32(q[j * 32 + lane]), Float32(k[j * 32 + lane])
                qn += qv * qv
                kn += kv * kv
            qi = cute.math.rsqrt(_sum_k(qn, 1) + eps) * scale
            ki = cute.math.rsqrt(_sum_k(kn, 1) + eps)
            for j in cutlass.range_constexpr(4):
                p = j * 32 + lane
                if cutlass.const_expr(self.fused_conv):
                    aux[u * 258 + p] = aux[u * 258 + p] * qi
                    aux[u * 258 + 128 + p] = aux[u * 258 + 128 + p] * ki
                else:
                    aux[u * 258 + p] = Float32(q[p]) * qi
                    aux[u * 258 + 128 + p] = Float32(k[p]) * ki
            vv = cute.make_tensor(qkv + (lo + u) * qs + 4096 + hv * 128 + v0, (tile,))
            for j in cutlass.range_constexpr(tile // 32):
                if cutlass.const_expr(not self.fused_conv):
                    values[u * tile + j * 32 + lane] = Float32(vv[j * 32 + lane])
            if lane == 0:
                dst_slot = cute.make_tensor(writes + Int64(seq) * 5 + u, (1,))[0]
                if (dst_slot < 0) | (dst_slot >= capacity):
                    llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
                destinations[u] = dst_slot
                gates = cute.make_tensor(ba + (lo + u) * bs, (64,))
                x = Float32(gates[32 + hv]) + Float32(cute.make_tensor(bias, (32,))[hv])
                softplus = x
                if x <= 20.0:
                    softplus = cute.math.log1p(cute.math.exp(x))
                aux[u * 258 + 256] = cute.math.exp(-cute.math.exp(cute.make_tensor(a_log, (32,))[hv]) * softplus)
                aux[u * 258 + 257] = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(gates[hv])))))
        cute.arch.sync_threads()
        # 时间步必须串行：每步写出目标槽的 BF16 快照，下一步从同一份寄存器副本继续。
        for t in cutlass.range(n, unroll_full=self.full):
            dst = destinations[t]
            target = pool + cute.assume((dst * 32 + hv) * 16384 + v0 + vc, divby=4)
            decay, beta = aux[t * 258 + 256], aux[t * 258 + 257]
            pred = cute.make_rmem_tensor(4, Float32)
            pred.fill(0.0)
            for i in cutlass.range_constexpr(32 // split):
                kval = aux[t * 258 + 128 + ((kr + i * 4 * split) ^ ((hv * 16) % 128))]
                for e in cutlass.range_constexpr(4):
                    pred[e] = cute.math.fma(kval, Float32(carry[i, e]) * decay, pred[e])
            for e in cutlass.range_constexpr(4):
                partial = _sum_k(pred[e], 8)
                if lane < 8:
                    pred_part[((t % 2) * split + part) * tile + vc + e] = partial
            cute.arch.sync_threads()
            for e in cutlass.range_constexpr(4):
                subtotal = Float32(0)
                for j in cutlass.range_constexpr(split):
                    subtotal += pred_part[((t % 2) * split + j) * tile + vc + e]
                pred[e] = beta * (values[t * tile + vc + e] - subtotal)
            raw = cute.make_rmem_tensor(4, Float32)
            raw.fill(0.0)
            for i in cutlass.range_constexpr(32 // split):
                kpos = (kr + i * 4 * split) ^ ((hv * 16) % 128)
                qval, kval = aux[t * 258 + kpos], aux[t * 258 + 128 + kpos]
                buf = cute.make_rmem_tensor(4, BFloat16)
                for e in cutlass.range_constexpr(4):
                    new = cute.math.fma(kval, pred[e], Float32(carry[i, e]) * decay)
                    buf[e] = BFloat16(new)
                    carry[i, e] = buf[e]
                    # 本步读出用未舍入的 FP32 新状态，而不是下一步使用的 BF16 carry。
                    raw[e] = cute.math.fma(qval, new, raw[e])
                cute.autovec_copy(buf, cute.make_tensor(target + cute.assume(kpos * 128, divby=128), (4,)))
            for e in cutlass.range_constexpr(4):
                partial = _sum_k(raw[e], 8)
                if lane < 8:
                    raw_part[(t * split + part) * tile + vc + e] = partial
        # raw 不反馈递归，一次 barrier 后可并行收尾所有有效位置。
        cute.arch.sync_threads()
        for idx in range(tid, n * tile, tile * split):
            tpos, col = idx // tile, idx % tile
            total = Float32(0)
            for j in cutlass.range_constexpr(split):
                total += raw_part[(tpos * split + j) * tile + col]
            cute.make_tensor(out + (lo + tpos) * 4096 + hv * 128 + v0, (tile,))[col] = BFloat16(total)


class ConvVerify5(Verify5):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer, out: cute.Pointer,
                 history: cute.Pointer, weight: cute.Pointer, batch: Int32, capacity: Int64, rows: Int64,
                 width: Int32, qs: Int64, bs: Int64, scale: Float32, eps: Float32, stream: cuda.CUstream):
        self.kernel(qkv, ba, a_log, bias, pool, slots, writes, cu, out, history, weight, capacity, rows,
                    qs, bs, scale, eps).launch(grid=(32 * (128 // self.tile), batch, 1),
                                              block=(self.tile * self.split, 1, 1),
                                              stream=stream)


@cute.kernel
def _verify_conv_epilogue(
    raw: cute.Pointer, z: cute.Pointer, norm: cute.Pointer, qkv: cute.Pointer,
    history: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, qs: Int64, zs: Int64, eps: Float32,
):
    # 同一 grid 内分别归一化输出和写卷积检查点，两组 CTA 互不依赖。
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
def _launch_verify_conv_epilogue(
    raw: cute.Pointer, z: cute.Pointer, norm: cute.Pointer, qkv: cute.Pointer,
    history: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, qs: Int64, zs: Int64,
    eps: Float32, stream: cuda.CUstream,
):
    _verify_conv_epilogue(raw, z, norm, qkv, history, slots, writes, qs, zs, eps).launch(
        grid=(104, 1, 1), block=(128, 1, 1), stream=stream)


@cache
def _compile_verify_conv_epilogue(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('warm up Verify5 conv epilogue before capture')
    types = [BFloat16] * 5 + [Int64] * 2
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=8 if i == 4 else t.width // 8)
            for i, t in enumerate(types)]
    return cute.compile(
        _launch_verify_conv_epilogue, *ptrs, Int64(8192), Int64(12288), Float32(1e-6), cuda.CUstream(0),
        options="--enable-tvm-ffi",
    )
