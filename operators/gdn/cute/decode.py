"""GDN BF16 CuTe decode/verify：SIMT 递归及 gated RMSNorm 收尾。"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.utils import SmemAllocator


@cute.jit
def _sum_k(value: Float32, v_lanes: cutlass.Constexpr):
    for j in cutlass.range_constexpr((32 // v_lanes).bit_length() - 1):
        value += cute.arch.shuffle_sync_bfly(value, 16 >> j)
    return value


class Decode:
    def __init__(self, v_tile: int):
        self.v_tile = v_tile
        self.v_lanes = 4 if v_tile == 32 else 8

    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, batch: Int32,
                 capacity: Int64, q_stride: Int64, ba_stride: Int64, scale: Float32, eps: Float32,
                 stream: cuda.CUstream):
        warps = self.v_tile // (4 * self.v_lanes)
        self.kernel(qkv, ba, a_log, bias, pool, slots, out, capacity, q_stride, ba_stride, scale, eps).launch(
            grid=(32 * (128 // self.v_tile), batch, 1), block=(32 * warps, 1, 1), stream=stream,
        )

    @cute.kernel
    def kernel(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
               pool: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, capacity: Int64,
               q_stride: Int64, ba_stride: Int64, scale: Float32, eps: Float32):
        _, seq, _ = cute.arch.block_idx()
        slot = cute.make_tensor(slots + seq, (1,))[0]
        if (slot < 0) | (slot >= capacity):
            llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
        self.step(qkv + Int64(seq) * q_stride, ba + Int64(seq) * ba_stride, a_log, bias,
                  pool, slot, slot, out + Int64(seq) * 4096, scale, eps)

    @cute.jit
    def step(self, token: cute.Pointer, ba_row: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
             pool: cute.Pointer, src_slot: Int64, dst_slot: Int64, output: cute.Pointer, scale: Float32, eps: Float32):
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        tile, vl = self.v_tile, self.v_lanes
        hv, tile_id = bx // (128 // tile), bx % (128 // tile)
        col = tile_id * tile + (warp * vl + lane % vl) * 4
        k_lane, k_lanes = lane // vl, 32 // vl
        nrows = 128 // k_lanes
        # 各 head 错开起始 K 行；异或是双射，不改变列的所有权。
        row_mask = (hv * 16) % 128 if cutlass.const_expr(tile == 32) else 0
        state = pool + cute.assume((src_slot * 32 + hv) * 16384 + col, divby=4)
        next_state = pool + cute.assume((dst_slot * 32 + hv) * 16384 + col, divby=4)
        q_src = cute.make_tensor(token + (hv // 2) * 128, (128,))
        k_src = cute.make_tensor(token + (hv // 2) * 128 + 2048, (128,))
        row = cute.make_tensor(ba_row, (64,))
        x = Float32(row[32 + hv]) + Float32(cute.make_tensor(bias, (32,))[hv])
        softplus = x
        if x <= 20.0:
            softplus = cute.math.log1p(cute.math.exp(x))
        decay = cute.math.exp(-cute.math.exp(cute.make_tensor(a_log, (32,))[hv]) * softplus)
        beta = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(row[hv])))))

        q = cute.make_rmem_tensor(nrows, Float32)
        k = cute.make_rmem_tensor(nrows, Float32)
        s = cute.make_rmem_tensor((nrows, 4), Float32)
        q_norm, k_norm = Float32(0), Float32(0)
        for i in cutlass.range_constexpr(nrows):
            r = (k_lane + i * k_lanes) ^ row_mask
            q[i], k[i] = Float32(q_src[r]), Float32(k_src[r])
            q_norm += q[i] * q[i]
            k_norm += k[i] * k[i]
            buf = cute.make_rmem_tensor(4, BFloat16)
            cute.autovec_copy(cute.make_tensor(state + cute.assume(r * 128, divby=128), (4,)), buf)
            for e in cutlass.range_constexpr(4):
                s[i, e] = Float32(buf[e]) * decay
        qi = cute.math.rsqrt(_sum_k(q_norm, vl) + eps) * scale
        ki = cute.math.rsqrt(_sum_k(k_norm, vl) + eps)
        pred = cute.make_rmem_tensor(4, Float32)
        pred.fill(0.0)
        for i in cutlass.range_constexpr(nrows):
            k[i] *= ki
            for e in cutlass.range_constexpr(4):
                pred[e] = cute.math.fma(k[i], s[i, e], pred[e])
        v = cute.make_tensor(token + 4096 + hv * 128 + col, (4,))
        for e in cutlass.range_constexpr(4):
            pred[e] = beta * (Float32(v[e]) - _sum_k(pred[e], vl))

        raw = cute.make_rmem_tensor(4, Float32)
        raw.fill(0.0)
        for i in cutlass.range_constexpr(nrows):
            r = (k_lane + i * k_lanes) ^ row_mask
            buf = cute.make_rmem_tensor(4, BFloat16)
            for e in cutlass.range_constexpr(4):
                new = cute.math.fma(k[i], pred[e], s[i, e])
                buf[e] = BFloat16(new)
                # raw 使用本步 FP32 新状态，BF16 舍入只作用于跨步状态。
                raw[e] = cute.math.fma(q[i] * qi, new, raw[e])
            cute.autovec_copy(buf, cute.make_tensor(next_state + cute.assume(r * 128, divby=128), (4,)))
        dst = cute.make_tensor(output + hv * 128 + col, (4,))
        for e in cutlass.range_constexpr(4):
            total = _sum_k(raw[e], vl)
            if k_lane == 0:
                dst[e] = BFloat16(total)


class VerifySimt(Decode):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer, out: cute.Pointer,
                 batch: Int32, capacity: Int64, rows: Int64, width: Int32, qs: Int64, bs: Int64,
                 scale: Float32, eps: Float32, stream: cuda.CUstream):
        warps = self.v_tile // (4 * self.v_lanes)
        self.verify(qkv, ba, a_log, bias, pool, slots, writes, cu, out, capacity, rows, width, qs, bs,
                    scale, eps).launch(grid=(32 * (128 // self.v_tile), batch, 1), block=(32 * warps, 1, 1),
                                       stream=stream)

    @cute.kernel
    def verify(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
               pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer,
               out: cute.Pointer, capacity: Int64, rows: Int64, width: Int32, qs: Int64, bs: Int64,
               scale: Float32, eps: Float32):
        _, seq, _ = cute.arch.block_idx()
        bounds = cute.make_tensor(cu + seq, (2,))
        lo, hi = bounds[0], bounds[1]
        src = cute.make_tensor(slots + seq, (1,))[0]
        if (lo < 0) | (hi > rows) | (hi <= lo) | (hi - lo > width) | (src < 0) | (src >= capacity):
            llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
        for t in range(Int32(hi - lo)):
            dst = cute.make_tensor(writes + Int64(seq) * width + t, (1,))[0]
            if (dst < 0) | (dst >= capacity):
                llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
            # 每个线程独占同一片 K/V 状态，并从前一位置的 BF16 快照继续；不访问 padding 槽。
            r = lo + t
            self.step(qkv + r * qs, ba + r * bs, a_log, bias, pool, src, dst, out + r * 4096, scale, eps)
            src = dst


def _compile_verify_kernel(kernel, bf16_bias: bool, aligned_pool: bool, *, fused_conv: bool = False):
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, BFloat16,
             Int64, Int64, Int64, BFloat16)
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=8 if i == 4 and aligned_pool else t.width // 8)
            for i, t in enumerate(types)]
    if fused_conv:
        ptrs += [make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=8) for _ in range(2)]
    return cute.compile(kernel, *ptrs, Int32(1), Int64(1), Int64(5), Int32(5), Int64(8192),
                        Int64(64), Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")


def compile_verify(v_tile: int, bf16_bias: bool, aligned_pool: bool):
    return _compile_verify_kernel(VerifySimt(v_tile), bf16_bias, aligned_pool)


def compile_decode(v_tile: int, bf16_bias: bool, aligned_pool: bool):
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, BFloat16, Int64, BFloat16)
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=8 if i == 4 and aligned_pool else t.width // 8)
            for i, t in enumerate(types)]
    return cute.compile(Decode(v_tile), *ptrs, Int32(1), Int64(1), Int64(8192), Int64(64),
                        Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")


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
            # 多个 CTA 读取同一源槽的 Q/K history；只在后继 norm grid 中覆盖它。
            # 保留独立 CUDA conv 的两次 BF16 舍入：conv 后一次，SiLU 后一次。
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


def compile_verify5(tile, split, full, bf16_bias, aligned_pool, fused_conv=False):
    kernel = ConvVerify5(tile, split, full, fused_conv) if fused_conv else Verify5(tile, split, full)
    return _compile_verify_kernel(kernel, bf16_bias, aligned_pool, fused_conv=fused_conv)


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
