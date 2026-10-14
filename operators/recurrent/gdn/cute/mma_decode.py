"""逐位置 BF16 GDN Raw Decode 实验：状态保留在 warp MMA 的 A 寄存器中。"""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr

from .decode import _sum_k


class MmaDecode:
    def __init__(self, heads: int, warps: int):
        self.heads = heads
        self.warps = warps

    @cute.jit
    def __call__(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
                 pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer,
                 out: cute.Pointer, batch: Int32, capacity: Int64, rows: Int64, max_steps: Int32,
                 q_stride: Int64, ba_stride: Int64, scale: Float32, eps: Float32, stream: cuda.CUstream):
        self.kernel(qkv, ba, a_log, bias, pool, slots, writes, cu, out, capacity, rows, max_steps,
                    q_stride, ba_stride, scale, eps).launch(
            grid=(self.heads * (8 // self.warps), batch, 1), block=(32 * self.warps, 1, 1), stream=stream,
        )

    @cute.kernel
    def kernel(self, qkv: cute.Pointer, ba: cute.Pointer, a_log: cute.Pointer, bias: cute.Pointer,
               pool: cute.Pointer, slots: cute.Pointer, writes: cute.Pointer, cu: cute.Pointer,
               out: cute.Pointer, capacity: Int64, rows: Int64, max_steps: Int32,
               q_stride: Int64, ba_stride: Int64, scale: Float32, eps: Float32):
        bx, seq, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        group, pair = lane // 4, lane % 4
        hv, tile = bx // (8 // self.warps), bx % (8 // self.warps)
        # A 的第 group 与 group+8 行对应相邻的物理 V；同一个 lane 可以读写 BF16x2。
        v0 = (tile * self.warps + tid // 32) * 16 + group * 2
        hq = hv // (self.heads // 16)
        bounds = cute.make_tensor(cu + seq, (2,))
        lo, hi = bounds[0], bounds[1]
        src_slot = cute.make_tensor(slots + seq, (1,))[0]
        if (lo < 0) | (hi > rows) | (hi <= lo) | (hi - lo > max_steps) | (src_slot < 0) | (src_slot >= capacity):
            llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)

        mma = cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)))
        # A 是 [V,K] 的逻辑视图，池仍用物理 [K,V]；每 warp 处理连续 16 个 V。
        state = cute.make_rmem_tensor(cute.make_layout((8, 1, 8), stride=(1, 0, 8)), BFloat16)
        query = cute.make_rmem_tensor((4, 1), BFloat16)
        acc = cute.make_rmem_tensor((4, 1, 1), Float32)
        src = cute.make_tensor(pool + (src_slot * self.heads + hv) * 16384, (16384,))
        vec = cute.make_rmem_tensor(2, BFloat16)
        for block in cutlass.range_constexpr(8):
            for j in cutlass.range_constexpr(4):
                r = block * 16 + pair * 2 + (j // 2) * 8 + j % 2
                i = j + (j // 2) * 2
                cute.autovec_copy(cute.make_tensor(src.iterator + cute.assume(r * 128 + v0, divby=2), (2,)), vec)
                state[i, 0, block], state[i + 2, 0, block] = vec[0], vec[1]

        for t in range(Int32(hi - lo)):
            row = lo + t
            token = qkv + row * q_stride
            q = cute.make_tensor(token + hq * 128, (128,))
            k = cute.make_tensor(token + hq * 128 + 2048, (128,))
            v = cute.make_tensor(token + 4096 + hv * 128, (128,))
            gates = cute.make_tensor(ba + row * ba_stride, (2 * self.heads,))
            x = Float32(gates[self.heads + hv]) + Float32(cute.make_tensor(bias, (self.heads,))[hv])
            softplus = x
            if x <= 20.0:
                softplus = cute.math.log1p(cute.math.exp(x))
            decay = cute.math.exp(-cute.math.exp(cute.make_tensor(a_log, (self.heads,))[hv]) * softplus)
            beta = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(gates[hv])))))

            qq, kk, qk = Float32(0), Float32(0), Float32(0)
            for i in cutlass.range_constexpr(4):
                xq, xk = Float32(q[lane + i * 32]), Float32(k[lane + i * 32])
                qq = cute.math.fma(xq, xq, qq)
                kk = cute.math.fma(xk, xk, kk)
                qk = cute.math.fma(xq, xk, qk)
            qi = cute.math.rsqrt(_sum_k(qq, 1) + eps) * scale
            ki = cute.math.rsqrt(_sum_k(kk, 1) + eps)
            qki = _sum_k(qk, 1) * qi * ki

            # MMA 在原始 BF16 操作数上同时算 S*q 和 S*k；归一化与 decay 保留 FP32。
            acc.fill(0.0)
            for block in cutlass.range_constexpr(8):
                for i in cutlass.range_constexpr(4):
                    r = block * 16 + pair * 2 + (i // 2) * 8 + i % 2
                    query[i, 0] = q[r] if group % 2 == 0 else k[r]
                cute.gemm(mma, acc, state[None, None, block], query, acc)
            qs0 = cute.arch.shuffle_sync(acc[0, 0, 0], group * 4)
            ks0 = cute.arch.shuffle_sync(acc[1, 0, 0], group * 4)
            qs1 = cute.arch.shuffle_sync(acc[2, 0, 0], group * 4)
            ks1 = cute.arch.shuffle_sync(acc[3, 0, 0], group * 4)
            delta0 = beta * (Float32(v[v0]) - ks0 * (decay * ki))
            delta1 = beta * (Float32(v[v0 + 1]) - ks1 * (decay * ki))
            if pair == 0:
                y = cute.make_tensor(out + (row * self.heads + hv) * 128, (128,))
                # q * S_new 在本步 BF16 写回之前计算，避免把状态舍入提前到输出路径。
                y[v0] = BFloat16(cute.math.fma(qki, delta0, qs0 * (decay * qi)))
                y[v0 + 1] = BFloat16(cute.math.fma(qki, delta1, qs1 * (decay * qi)))

            dst_slot = cute.make_tensor(writes + Int64(seq) * max_steps + t, (1,))[0]
            if (dst_slot < 0) | (dst_slot >= capacity):
                llvm.inline_asm(None, [], "trap;", "", has_side_effects=True)
            dst = cute.make_tensor(pool + (dst_slot * self.heads + hv) * 16384, (16384,))
            for block in cutlass.range_constexpr(8):
                for j in cutlass.range_constexpr(4):
                    r = block * 16 + pair * 2 + (j // 2) * 8 + j % 2
                    kn = Float32(k[r]) * ki
                    i = j + (j // 2) * 2
                    next0 = BFloat16(cute.math.fma(kn, delta0, Float32(state[i, 0, block]) * decay))
                    next1 = BFloat16(cute.math.fma(kn, delta1, Float32(state[i + 2, 0, block]) * decay))
                    state[i, 0, block], state[i + 2, 0, block] = next0, next1
                    vec[0], vec[1] = next0, next1
                    cute.autovec_copy(vec, cute.make_tensor(dst.iterator + cute.assume(r * 128 + v0, divby=2), (2,)))


def compile_mma_decode(heads: int, warps: int, bf16_bias: bool):
    types = (BFloat16, BFloat16, Float32, BFloat16 if bf16_bias else Float32, BFloat16,
             Int64, Int64, Int64, BFloat16)
    ptrs = [make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=4 if i == 4 else dtype.width // 8)
            for i, dtype in enumerate(types)]
    return cute.compile(MmaDecode(heads, warps), *ptrs, Int32(1), Int64(1), Int64(5), Int32(5), Int64(8192),
                        Int64(64), Float32(1), Float32(1e-6), cuda.CUstream(0), options="--enable-tvm-ffi")
