"""单步 BF16 SIMT recurrence，每个 warp 独占一段 V，不需要跨 warp 同步。"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr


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


def compile_verify(v_tile: int, bf16_bias: bool, aligned_pool: bool):
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, BFloat16,
             Int64, Int64, Int64, BFloat16)
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=8 if i == 4 and aligned_pool else t.width // 8)
            for i, t in enumerate(types)]
    return cute.compile(VerifySimt(v_tile), *ptrs, Int32(1), Int64(1), Int64(5), Int32(5), Int64(8192),
                        Int64(64), Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")


def compile_decode(v_tile: int, bf16_bias: bool, aligned_pool: bool):
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, BFloat16, Int64, BFloat16)
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=8 if i == 4 and aligned_pool else t.width // 8)
            for i, t in enumerate(types)]
    return cute.compile(Decode(v_tile), *ptrs, Int32(1), Int64(1), Int64(8192), Int64(64),
                        Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")
