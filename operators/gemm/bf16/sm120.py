"""SM120 小 M BF16 head。一个 CTA 扫完一个词表 tile 的 K，按行输出局部最大值。"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16, Float32, Int32, Int64, cute, pipeline, utils
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl import dsl_user_op

from operators.common.cute_support import INVALID_INDEX, argmax_take_other, launch_argmax_tiles, warp_argmax


@dsl_user_op
def _streaming_l2_policy(*, loc=None, ip=None):
    return Int64(llvm.inline_asm(
        Int64.mlir_type, [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", loc=loc, ip=ip,
    ))


class Bf16Head:
    def __init__(self, tile, streaming_weights):
        self.bm, self.bn, self.bk, self.stages, self.wm, self.wn = tile
        self.streaming = streaming_weights
        self.warps = self.wm * self.wn

    @cute.jit
    def __call__(self, hidden: cute.Pointer, weight: cute.Pointer, pairs: cute.Pointer, output: cute.Pointer,
                 m: Int32, n: Int32, k: Int32, stream: cuda.CUstream):
        k = cute.assume(k, divby=16)
        n = cute.assume(n, divby=8)
        a = cute.make_tensor(hidden, cute.make_layout((m, k), stride=(k, 1)))
        b = cute.make_tensor(weight, cute.make_layout((n, k), stride=(k, 1)))
        tiles = cute.ceil_div(n, self.bn)
        out = cute.make_tensor(pairs, cute.make_layout((m, tiles, 2), stride=(2 * tiles, 2, 1)))
        tile = (self.bm, self.bn, self.bk)
        row_major = utils.LayoutEnum.ROW_MAJOR
        la = sm90_utils.make_smem_layout_a(row_major, tile, BFloat16, self.stages)
        lb = sm90_utils.make_smem_layout_b(row_major, tile, BFloat16, self.stages)
        lc = cute.slice_(sm90_utils.make_smem_layout_epi(BFloat16, row_major, tile[:2], 1), (None, None, 0))
        load = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        ta, ga = cute.nvgpu.cpasync.make_tiled_tma_atom(load, a, cute.slice_(la, (None, None, 0)), (self.bm, self.bk))
        tb, gb = cute.nvgpu.cpasync.make_tiled_tma_atom(load, b, cute.slice_(lb, (None, None, 0)), (self.bn, self.bk))
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        self.kernel(ta, ga, tb, gb, out, la, lb, lc, mma, m, n).launch(
            grid=(tiles, 1, 1), block=(32 * (1 + self.warps), 1, 1), stream=stream,
        )

        launch_argmax_tiles(pairs, output, m, tiles, stream)

    @cute.kernel
    def kernel(self, ta: cute.CopyAtom, ga: cute.Tensor, tb: cute.CopyAtom, gb: cute.Tensor, out: cute.Tensor,
               la: cute.ComposedLayout, lb: cute.ComposedLayout, lc: cute.ComposedLayout, mma: cute.TiledMma,
               m: Int32, n: Int32):
        tile, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = utils.SmemAllocator()
        sa = smem.allocate_tensor(BFloat16, la.outer, byte_alignment=1024, swizzle=la.inner)
        sb = smem.allocate_tensor(BFloat16, lb.outer, byte_alignment=1024, swizzle=lb.inner)
        sc = smem.allocate_tensor(BFloat16, lc.outer, byte_alignment=1024, swizzle=lc.inner)
        barriers = smem.allocate_tensor(Int64, cute.make_layout(2 * self.stages), byte_alignment=8)
        pipe = pipeline.PipelineTmaAsync.create(
            num_stages=self.stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.warps),
            tx_count=2 * self.bk * (self.bm + self.bn), barrier_storage=barriers.iterator,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        a = cute.local_tile(ga, (self.bm, self.bk), (0, None))
        b = cute.local_tile(gb, (self.bn, self.bk), (tile, None))
        k_tiles = cute.size(a, mode=[2])
        if warp == self.warps:
            da, src_a = cute.nvgpu.cpasync.tma_partition(
                ta, 0, cute.make_layout(1), cute.group_modes(sa, 0, 2), cute.group_modes(a, 0, 2),
            )
            db, src_b = cute.nvgpu.cpasync.tma_partition(
                tb, 0, cute.make_layout(1), cute.group_modes(sb, 0, 2), cute.group_modes(b, 0, 2),
            )
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            if cutlass.const_expr(self.streaming):
                policy = _streaming_l2_policy()
            for kt in cutlass.range(k_tiles, unroll=1):
                pipe.producer_acquire(state)
                bar = pipe.producer_get_barrier(state)
                cute.copy(ta, src_a[None, kt], da[None, state.index], tma_bar_ptr=bar)
                if cutlass.const_expr(self.streaming):
                    cute.copy(tb, src_b[None, kt], db[None, state.index], tma_bar_ptr=bar, cache_policy=policy)
                else:
                    cute.copy(tb, src_b[None, kt], db[None, state.index], tma_bar_ptr=bar)
                pipe.producer_commit(state)
                state.advance()
            pipe.producer_tail(state)
        else:
            thread = mma.get_slice(tid)
            ra = mma.make_fragment_A(thread.partition_A(sa)[None, None, None, 0])
            rb = mma.make_fragment_B(thread.partition_B(sb)[None, None, None, 0])
            acc = cute.make_rmem_tensor(thread.partition_C(sc).shape, Float32)
            acc.fill(0)
            ld = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
            ld_a = cute.make_tiled_copy_A(ld, mma)
            ld_b = cute.make_tiled_copy_B(ld, mma)
            ldal, ldbl = ld_a.get_slice(tid), ld_b.get_slice(tid)
            src_a, dst_a = ldal.partition_S(sa), ldal.retile(ra)
            src_b, dst_b = ldbl.partition_S(sb), ldbl.retile(rb)
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            for kt in cutlass.range(k_tiles, unroll=1):
                pipe.consumer_wait(state)
                for kb in cutlass.range_constexpr(self.bk // 16):
                    cute.copy(ld_a, src_a[None, None, kb, state.index], dst_a[None, None, kb])
                    cute.copy(ld_b, src_b[None, None, kb, state.index], dst_b[None, None, kb])
                    cute.gemm(mma, acc, ra[None, None, kb], rb[None, None, kb], acc)
                pipe.consumer_release(state)
                state.advance()

            # 先舍入 BF16，再用 stmatrix 把 MMA 片段重排为逐行 argmax 的读布局。
            rounded = cute.make_fragment_like(acc, BFloat16)
            rounded.store(acc.load().to(BFloat16))
            st = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), BFloat16)
            store = cute.make_tiled_copy_S(st, cute.make_tiled_copy_C_atom(st, mma))
            writer = store.get_slice(tid)
            cute.copy(store, writer.retile(rounded), writer.partition_D(sc))
            pipeline.NamedBarrier(barrier_id=1, num_threads=32 * self.warps).arrive_and_wait()
            lane = tid % 32
            for i in cutlass.range_constexpr(self.bm // self.warps):
                row = warp + i * self.warps
                if row < m:
                    best, index = Float32(float("-inf")), Int32(INVALID_INDEX)
                    for j in cutlass.range_constexpr(self.bn // 32):
                        col = lane + j * 32
                        word = tile * self.bn + col
                        if word < n:
                            value = Float32(sc[row, col])
                            if argmax_take_other(best, index, value, word):
                                best, index = value, word
                    best, index = warp_argmax(best, index)
                    if lane == 0:
                        out[row, tile, 0] = best.bitcast(Int32)
                        out[row, tile, 1] = index
