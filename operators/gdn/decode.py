"""单步 GDN decode 与复用同一状态更新的通用 SIMT verify。

池为每头 [V, K]（K 连续）。8 个相邻 lane 组成一个 K 组，共同负责一行 V：每个 lane 持有
16 个 K 分量，按 16B 片段交错读写，使每条访存指令覆盖完整的 128B 行段。一个 warp 有
四个 K 组，每个线程负责 R 行；同一趟读取同时累加 k·S 与 q·S，读出按
o = decay * (q·S) + delta * (q·k) 计算，不必在更新后再做一次归约。FP32 累加次序与 KV 布局版
不同，结果不逐位一致；BF16 舍入点（跨步池 dtype、读出 BF16）不变。
"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr

__all__ = ["Decode", "VerifySimt", "compile_decode"]

# 每个 CTA 固定 4 个 warp；V tile 越大，每个线程负责的行越多。
_ROWS = {32: 2, 64: 4, 128: 8}


def _reduce_scatter(values, lane):
    """8 lane 组内对 R 个部分和做 reduce-scatter；lane j 得到第 j * R // 8 行的总和。"""
    vals = list(values)
    mask = 4
    while len(vals) > 1:
        half = len(vals) // 2
        upper = (lane & mask) != 0
        merged = []
        for a in range(half):
            lo, hi = vals[a], vals[a + half]
            keep = Float32(cutlass.select_(upper, hi, lo))
            send = Float32(cutlass.select_(upper, lo, hi))
            merged.append(keep + cute.arch.shuffle_sync_bfly(send, mask))
        vals = merged
        mask //= 2
    total = vals[0]
    while mask >= 1:
        total += cute.arch.shuffle_sync_bfly(total, mask)
        mask //= 2
    return total


class Decode:
    def __init__(self, v_tile: int, state_type=BFloat16, rows: int | None = None):
        self.state_type = state_type
        self.v_tile = v_tile
        self.rows = rows if rows is not None else _ROWS[v_tile]
        # 16B 片段的元素数；每个 lane 在一行内持有 16 个 K。
        self.vec = 8 if state_type is BFloat16 else 4
        self.chunks = 16 // self.vec
        assert v_tile % (4 * self.rows) == 0 and 8 % self.rows == 0

    @property
    def threads(self):
        return 32 * (self.v_tile // (4 * self.rows))

    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, out: cute.Pointer, batch: Int32,
                 capacity: Int64, q_stride: Int64, ba_stride: Int64, scale: Float32, eps: Float32,
                 stream: cuda.CUstream):
        self.kernel(qkv, ba, a_log, bias, pool, slots, out, capacity, q_stride, ba_stride, scale, eps).launch(
            grid=(32 * (128 // self.v_tile), batch, 1), block=(self.threads, 1, 1), stream=stream,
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
        tile, nrows, vec, chunks = self.v_tile, self.rows, self.vec, self.chunks
        hv, tile_id = bx // (128 // tile), bx % (128 // tile)
        j = lane % 8
        # 线程第 i 行为 first + 4 * i；同一条指令里四个 K 组访问四个相邻 V 行。
        first = tile_id * tile + warp * (4 * nrows) + lane // 8

        # 先发出全部状态读取，再计算归一化，掩盖 L2 延迟。
        src_head = (src_slot * 32 + hv) * 128
        state = []
        for i in cutlass.range_constexpr(nrows):
            row = pool + cute.assume((src_head + first + 4 * i) * 128, divby=128)
            parts = []
            for t in cutlass.range_constexpr(chunks):
                buf = cute.make_rmem_tensor(vec, self.state_type)
                cute.autovec_copy(cute.make_tensor(row + cute.assume((j + 8 * t) * vec, divby=vec), (vec,)), buf)
                parts.append(buf)
            state.append(parts)

        q_src = token + (hv // 2) * 128
        k_src = q_src + 2048
        qf, kf = [], []
        for t in cutlass.range_constexpr(chunks):
            qb = cute.make_rmem_tensor(vec, BFloat16)
            kb = cute.make_rmem_tensor(vec, BFloat16)
            cute.autovec_copy(cute.make_tensor(q_src + (j + 8 * t) * vec, (vec,)), qb)
            cute.autovec_copy(cute.make_tensor(k_src + (j + 8 * t) * vec, (vec,)), kb)
            for e in cutlass.range_constexpr(vec):
                qf.append(Float32(qb[e]))
                kf.append(Float32(kb[e]))
        gates = cute.make_tensor(ba_row, (64,))
        x = Float32(gates[32 + hv]) + Float32(cute.make_tensor(bias, (32,))[hv])
        softplus = x
        if x <= 20.0:
            softplus = cute.math.log1p(cute.math.exp(x))
        decay = cute.math.exp(-cute.math.exp(cute.make_tensor(a_log, (32,))[hv]) * softplus)
        beta = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(gates[hv])))))

        qq, kk, qk = Float32(0), Float32(0), Float32(0)
        for n in cutlass.range_constexpr(16):
            qq = cute.math.fma(qf[n], qf[n], qq)
            kk = cute.math.fma(kf[n], kf[n], kk)
            qk = cute.math.fma(qf[n], kf[n], qk)
        for m in cutlass.range_constexpr(3):
            qq += cute.arch.shuffle_sync_bfly(qq, 4 >> m)
            kk += cute.arch.shuffle_sync_bfly(kk, 4 >> m)
            qk += cute.arch.shuffle_sync_bfly(qk, 4 >> m)
        qi = cute.math.rsqrt(qq + eps) * scale
        ki = cute.math.rsqrt(kk + eps)
        kq = qk * (qi * ki)
        kn, qn = [], []
        for n in cutlass.range_constexpr(16):
            kn.append(kf[n] * ki)
            qn.append(qf[n] * qi)

        ks, qs = [], []
        for i in cutlass.range_constexpr(nrows):
            ka, qa = Float32(0), Float32(0)
            for t in cutlass.range_constexpr(chunks):
                for e in cutlass.range_constexpr(vec):
                    s = Float32(state[i][t][e])
                    ka = cute.math.fma(kn[t * vec + e], s, ka)
                    qa = cute.math.fma(qn[t * vec + e], s, qa)
            ks.append(ka)
            qs.append(qa)
        pred = _reduce_scatter(ks, lane)
        sq = _reduce_scatter(qs, lane)
        owned = first + 4 * ((j * nrows) // 8)
        vin = Float32(cute.make_tensor(token + 4096 + hv * 128 + owned, (1,))[0])
        delta = beta * (vin - decay * pred)
        # 更新后的 FP32 状态与 q 的点积：decay * (q·S) + delta * (q·k)。
        if j % (8 // nrows) == 0:
            cute.make_tensor(output + hv * 128 + owned, (1,))[0] = BFloat16(decay * sq + delta * kq)

        dst_head = (dst_slot * 32 + hv) * 128
        group = lane - j
        for i in cutlass.range_constexpr(nrows):
            d = cute.arch.shuffle_sync(delta, group + i * (8 // nrows))
            row = pool + cute.assume((dst_head + first + 4 * i) * 128, divby=128)
            for t in cutlass.range_constexpr(chunks):
                buf = cute.make_rmem_tensor(vec, self.state_type)
                for e in cutlass.range_constexpr(vec):
                    new = cute.math.fma(kn[t * vec + e], d, Float32(state[i][t][e]) * decay)
                    buf[e] = self.state_type(new)
                cute.autovec_copy(buf, cute.make_tensor(row + cute.assume((j + 8 * t) * vec, divby=vec), (vec,)))


class VerifySimt(Decode):
    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer, out: cute.Pointer,
                 batch: Int32, capacity: Int64, rows: Int64, width: Int32, qs: Int64, bs: Int64,
                 scale: Float32, eps: Float32, stream: cuda.CUstream):
        self.verify(qkv, ba, a_log, bias, pool, slots, writes, cu, out, capacity, rows, width, qs, bs,
                    scale, eps).launch(grid=(32 * (128 // self.v_tile), batch, 1), block=(self.threads, 1, 1),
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
            # 线程独占同一片状态，只沿有效位置读写快照，不访问 padding 槽。
            r = lo + t
            self.step(qkv + r * qs, ba + r * bs, a_log, bias, pool, src, dst, out + r * 4096, scale, eps)
            src = dst


def compile_decode(v_tile: int, bf16_bias: bool, aligned_pool: bool, fp32_pool=False, rows=None):
    state_type = Float32 if fp32_pool else BFloat16
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, state_type, Int64, BFloat16)
    ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16 if i == 4 and aligned_pool else t.width // 8)
            for i, t in enumerate(types)]
    return cute.compile(Decode(v_tile, state_type, rows), *ptrs, Int32(1), Int64(1), Int64(8192), Int64(64),
                        Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")
