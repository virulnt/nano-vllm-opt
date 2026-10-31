"""sm_120 FP8 GEMM：TMA 搬运与 MMA warp 分工。

    生产 warp：等 empty -> TMA A/B -> full
                                      |
    MMA warps：等 full -> ldmatrix + mma -> 释放 empty
                                      |
          可选 split-K 固定序归约 -> scale -> stmatrix -> TMA store

warp 0..W-1 计算，warp W 搬运；主循环 stage 与输出暂存复用 smem。
TMA 自动补零输入尾部、裁剪输出，无需整除特化。数学和 split-K 契约同 sm80.py。
依赖 TMA/mbarrier/stmatrix，入口仅在 sm_120 选用。
"""

from __future__ import annotations

from typing import cast

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import cute, pipeline, utils

from operators.common.cute_support import INVALID_INDEX, argmax_take_other, warp_argmax

from .sm80 import TileConfig

__all__ = ["Fp8GemmKernel", "TileConfig", "fp8_gemm"]

_MMA_SHAPE = (16, 8, 32)
# mbarrier 段 + scale 段 + split 计数 + 对齐余量，计入 smem 上限检查。
_SMEM_EXTRA = 1024
_SMEM_LIMIT = 101376
# sync_threads 用 0；MMA warp 之间的同步用 1，生产 warp 不参与。
_MMA_BARRIER_ID = 1


def smem_bytes(cfg: TileConfig, out_bytes: int = 2) -> int:
    return max(cfg.stages * (cfg.bm + cfg.bn) * cfg.bk, cfg.bm * cfg.bn * out_bytes) + 4 * (cfg.bm + cfg.bn) + _SMEM_EXTRA


class Fp8GemmKernel:
    """``out[M,N] = (a[M,K] @ b[N,K]^T) * a_scale[M,None] * b_scale[None,N]``，sm_120 TMA 版本。

    入口参数与 sm80 相同（裸指针 + 运行时整数）。对齐假设由 Torch 入口校验：a/b 首地址与行距 16 B 对齐、
    K 是 16 的倍数、N 是 8 的倍数、out 行主序连续；这些也正是 TMA 描述符对全局地址与步长的要求。

    ``splits > 1`` 的 workspace / 计数器契约与 sm80 完全相同（见 sm80.Fp8GemmKernel）。
    """

    def __init__(self, cfg: TileConfig, out_dtype: type[cutlass.Numeric], splits: int = 1, *, argmax: bool = False):
        # 不复用 sm80 的 cp.async 线程约束；TMA 允许不同的 tile/warp 排布。
        mma_m, mma_n, _ = _MMA_SHAPE
        if cfg.bm % (cfg.warps_m * mma_m) or cfg.bn % (cfg.warps_n * mma_n * 2):
            raise ValueError(f"{cfg}: BM/BN 必须整除 warp 排布 × MMA 形状")
        if cfg.bk not in (64, 128):
            raise ValueError(f"{cfg}: BK 只支持 64 或 128（对应 64 B / 128 B swizzle 原子）")
        if cfg.stages < 3:
            raise ValueError(f"{cfg}: 流水级数至少为 3")
        if splits < 1:
            raise ValueError("splits 必须 >= 1")
        if cfg.bn % 64:
            raise ValueError(f"{cfg}: sm120 尾处理按 64 列的 128 B swizzle 原子组织 sC，BN 必须是 64 的倍数")
        if smem_bytes(cfg) > _SMEM_LIMIT:
            raise ValueError(f"{cfg}: smem {smem_bytes(cfg)} B 超过 sm_120 单 CTA 上限 {_SMEM_LIMIT} B")
        self.cfg = cfg
        self.out_dtype = out_dtype
        self.splits = splits
        self.split = splits > 1
        self.argmax = argmax
        self.mma_warps = cfg.warps_m * cfg.warps_n
        self.mma_threads = self.mma_warps * 32
        self.threads = self.mma_threads + 32

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_scale_ptr: cute.Pointer,
        b_scale_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        cnt_ptr: cute.Pointer,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        lda: cutlass.Int32,
        ldb: cutlass.Int32,
        raster: cutlass.Int32,
        k_per: cutlass.Int32,
        stream: cuda.CUstream,
        valid_n: cutlass.Int32 = 0,
    ):
        cfg = self.cfg
        k = cute.assume(k, divby=16)
        n = cute.assume(n, divby=8)
        lda = cute.assume(lda, divby=16)
        ldb = cute.assume(ldb, divby=16)
        mA = cute.make_tensor(a_ptr, cute.make_layout((m, k), stride=(lda, 1)))  # (M, K)，FP8
        mB = cute.make_tensor(b_ptr, cute.make_layout((n, k), stride=(ldb, 1)))  # (N, K)，FP8
        mSA = cute.make_tensor(a_scale_ptr, cute.make_layout(m))  # (M,)，FP32
        mSB = cute.make_tensor(b_scale_ptr, cute.make_layout(n))  # (N,)，FP32

        tiler = (cfg.bm, cfg.bn, cfg.bk)
        # BK=128/64 B 对应同宽 swizzle，TMA 写布局与 sm80 的 ldmatrix 读视图一致。
        sA_layout = sm90_utils.make_smem_layout_a(utils.LayoutEnum.ROW_MAJOR, tiler, cutlass.Float8E4M3FN, cfg.stages)
        sB_layout = sm90_utils.make_smem_layout_b(utils.LayoutEnum.ROW_MAJOR, tiler, cutlass.Float8E4M3FN, cfg.stages)
        # 输出 N-major，BN >= 64 个 16 位元素恰为 128 B swizzle 原子宽；TMA store 按 64 列拆成多条指令。
        sC_layout = cute.slice_(
            sm90_utils.make_smem_layout_epi(self.out_dtype, utils.LayoutEnum.ROW_MAJOR, (cfg.bm, cfg.bn), 1),
            (None, None, 0),
        )

        tma_a, tma_mA = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mA, cute.slice_(sA_layout, (None, None, 0)), (cfg.bm, cfg.bk)
        )
        tma_b, tma_mB = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mB, cute.slice_(sB_layout, (None, None, 0)), (cfg.bn, cfg.bk)
        )
        tiles_n = cute.ceil_div(n, cfg.bn)
        if cutlass.const_expr(self.argmax):
            # 不构造输出 TMA 描述符；tma_c 参数在这一特化不访问。
            tma_c = tma_a
            tma_mC = cute.make_tensor(c_ptr, cute.make_layout((m, tiles_n, 2), stride=(2 * tiles_n, 2, 1)))
        else:
            mC = cute.make_tensor(c_ptr, cute.make_layout((m, n), stride=(n, 1)))
            tma_c, tma_mC = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), mC, sC_layout, (cfg.bm, cfg.bn)
            )

        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((cfg.warps_m, cfg.warps_n, 1)),
            permutation_mnk=(cfg.warps_m * 16, cfg.warps_n * 16, 32),
        )

        tiles_m = cute.ceil_div(m, cfg.bm)
        ldw = tiles_n * cfg.bn
        mW = cute.make_tensor(ws_ptr, cute.make_layout((m, ldw, self.splits), stride=(ldw, 1, m * ldw)))  # (M, ldw, S)，FP32
        self.kernel(
            tma_a, tma_mA, tma_b, tma_mB, tma_c, tma_mC, mSA, mSB, mW, cnt_ptr,
            sA_layout, sB_layout, sC_layout, mma, m, n, raster, k_per, valid_n,
        ).launch(
            grid=(tiles_m * raster, cute.ceil_div(tiles_n, raster), self.splits),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        mSA: cute.Tensor,
        mSB: cute.Tensor,
        mW: cute.Tensor,
        cnt_ptr: cute.Pointer,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        sC_layout: cute.ComposedLayout,
        mma: cute.TiledMma,
        M: cutlass.Int32,
        N: cutlass.Int32,
        raster: cutlass.Int32,
        k_per: cutlass.Int32,
        valid_n: cutlass.Int32,
    ):
        cfg = self.cfg
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, bidz = cute.arch.block_idx()
        tile_m = bidx // raster
        tile_n = bidx % raster + bidy * raster
        tiles_n = cute.ceil_div(N, cfg.bn)

        # 光栅化补出的越界 CTA 整体退出；判定对全 CTA 一致，后面的 CTA 级同步不受影响。
        if tile_m * cfg.bm < M and tile_n * cfg.bn < N:
            if warp_idx == self.mma_warps:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
                if cutlass.const_expr(not self.argmax):
                    cute.nvgpu.cpasync.prefetch_descriptor(tma_c)

            # 阶段 1：stage/sC 复用 smem，128 B swizzle 要求基址 1024 B 对齐。
            # mbarrier、scale 和计数器跨阶段存活，单独分配。
            @cute.struct
            class StorageAB:
                __annotations__ = {
                    "a": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sA_layout)], 1024],
                    "b": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(sB_layout)], 1024],
                }

            @cute.struct
            class StorageC:
                __annotations__ = {
                    "c": cute.struct.Align[cute.struct.MemRange[self.out_dtype, cute.cosize(sC_layout)], 1024],
                }

            smem = cutlass.utils.SmemAllocator()
            raw = smem.allocate(max(StorageAB.size_in_bytes(), StorageC.size_in_bytes()), byte_alignment=1024)
            mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2 * cfg.stages), byte_alignment=8)  # (2 * stages,)
            sSA = smem.allocate_tensor(cutlass.Float32, cute.make_layout(cfg.bm), byte_alignment=16)  # (BM,)
            sSB = smem.allocate_tensor(cutlass.Float32, cute.make_layout(cfg.bn), byte_alignment=16)  # (BN,)
            # 非 split 路径不访问计数器；借用已有 view，不额外分配 smem。
            sArrive = sSA
            if cutlass.const_expr(self.split):
                sArrive = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1), byte_alignment=4)  # (1,)
            sA = StorageAB(raw).a.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)  # (BM, BK, stages)
            sB = StorageAB(raw).b.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)  # (BN, BK, stages)
            sC = StorageC(raw).c.get_tensor(sC_layout.outer, swizzle=sC_layout.inner)  # (BM, BN)

            # 阶段 2：full 等 TMA 字节到齐，empty 等每个 MMA warp 的 lane0 释放。
            # create 内含初始化 fence 与全 CTA 同步。
            stage_bytes = (cfg.bm + cfg.bn) * cfg.bk  # TMA 对越界部分填零，也按整箱计字节
            mainloop = pipeline.PipelineTmaAsync.create(
                num_stages=cfg.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mma_warps),
                tx_count=stage_bytes,
                barrier_storage=mbar.iterator,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            )

            gA = cute.local_tile(mA, (cfg.bm, cfg.bk), (tile_m, None))  # (BM, BK, k_tiles)，TMA 坐标张量
            gB = cute.local_tile(mB, (cfg.bn, cfg.bk), (tile_n, None))  # (BN, BK, k_tiles)
            if cutlass.const_expr(self.argmax):
                gC = mC  # 全局 [M, tiles_n, 2]，只写当前 tile 的局部结果。
            else:
                gC = cute.local_tile(mC, (cfg.bm, cfg.bn), (tile_m, tile_n))
            k_tiles = cute.size(gA, mode=[2])
            k_begin = cutlass.Int32(0)
            if cutlass.const_expr(self.split):
                k_begin = bidz * k_per
                k_tiles = cutlass.min(k_per, k_tiles - k_begin)

            if warp_idx < self.mma_warps:
                self._mma_warps(
                    mainloop, sA, sB, sC, sSA, sSB, mSA, mSB, gC, mW, cnt_ptr,
                    sArrive,
                    tma_c, mma, tidx, warp_idx, tile_m, tile_n, tiles_n, bidz, k_tiles, M, N, valid_n,
                )
            else:
                # 阶段 3（生产 warp）：每个 k-tile 等 stage 空出、登记期望字节，再发 A、B 两条 TMA。
                # TMA copy 由 DSL 自行选出一个发射线程，整个 warp 一起调用。
                tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
                    tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
                )
                tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
                    tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2)
                )
                state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, cfg.stages)
                for kt in cutlass.range(k_tiles, unroll=1):
                    mainloop.producer_acquire(state)
                    bar = mainloop.producer_get_barrier(state)
                    cute.copy(tma_a, tAgA[None, k_begin + kt], tAsA[None, state.index], tma_bar_ptr=bar)
                    cute.copy(tma_b, tBgB[None, k_begin + kt], tBsB[None, state.index], tma_bar_ptr=bar)
                    mainloop.producer_commit(state)
                    state.advance()
                # 按上游 producer_tail 约定，等 MMA 释放剩余 stage 后再退出生产 warp。
                mainloop.producer_tail(state)

    @cute.jit
    def _k_tile(
        self,
        mainloop: pipeline.PipelineTmaAsync,
        mma: cute.TiledMma,
        acc: cute.Tensor,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        s2r_A: cute.TiledCopy,
        s2r_B: cute.TiledCopy,
        tXsA: cute.Tensor,
        tXrA: cute.Tensor,
        tXsB: cute.Tensor,
        tXrB: cute.Tensor,
        s: cutlass.Constexpr,
        phase: cutlass.Int32,
        kt: cutlass.Int32,
        k_tiles: cutlass.Int32,
    ):
        """计算读 stage ``s`` 的第 ``kt`` 个 k-tile；进入时第 0 个 k-block 已在寄存器里。"""
        cfg = self.cfg
        k_blocks = cute.size(tCrA, mode=[2])
        for kb in cutlass.range_constexpr(k_blocks):
            kb_next = (kb + 1) % k_blocks
            src = s
            if cutlass.const_expr(kb == k_blocks - 1):
                src = (s + 1) % cfg.stages
                phase_next = phase
                if cutlass.const_expr(src == 0):
                    # 上游 XOR 只标注 Numeric；Int32 与整数 1 异或仍为 Int32。
                    phase_next = cast(cutlass.Int32, phase ^ 1)
                if kt + 1 < k_tiles:
                    mainloop.consumer_wait(pipeline.PipelineState(cfg.stages, cutlass.Int32(0), src, phase_next))
            # ldmatrix 保持无条件，避免分支汇合产生片段 phi/MOV；末 tile 多读的旧值不会使用。
            cute.copy(s2r_A, tXsA[None, None, kb_next, src], tXrA[None, None, kb_next])
            cute.copy(s2r_B, tXsB[None, None, kb_next, src], tXrB[None, None, kb_next])
            cute.gemm(mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)
            if cutlass.const_expr(kb == k_blocks - 1):
                # 必须在这条 MMA 后释放 stage：它等待最后一次 ldmatrix 完成。
                # mbarrier arrive 本身不等待读取，提前释放会让 TMA 覆盖仍在读的 smem。
                mainloop.consumer_release(pipeline.PipelineState(cfg.stages, cutlass.Int32(0), s, phase))

    @cute.jit
    def _mma_warps(
        self,
        mainloop: pipeline.PipelineTmaAsync,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sC: cute.Tensor,
        sSA: cute.Tensor,
        sSB: cute.Tensor,
        mSA: cute.Tensor,
        mSB: cute.Tensor,
        gC: cute.Tensor,
        mW: cute.Tensor,
        cnt_ptr: cute.Pointer,
        sArrive: cute.Tensor,
        tma_c: cute.CopyAtom,
        mma: cute.TiledMma,
        tidx: cutlass.Int32,
        warp_idx: cutlass.Int32,
        tile_m: cutlass.Int32,
        tile_n: cutlass.Int32,
        tiles_n: cutlass.Int32,
        bidz: cutlass.Int32,
        k_tiles: cutlass.Int32,
        M: cutlass.Int32,
        N: cutlass.Int32,
        valid_n: cutlass.Int32,
    ):
        cfg = self.cfg
        mma_sync = pipeline.NamedBarrier(barrier_id=_MMA_BARRIER_ID, num_threads=self.mma_threads)

        # 阶段 3（MMA warp）：4 B cp.async 预取 scale，尾处理前等待；越界输出由 TMA 裁剪。
        scale_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS), cutlass.Float32, num_bits_per_copy=32
        )
        for i in cutlass.range_constexpr(cute.ceil_div(cfg.bm, self.mma_threads)):
            r = tidx + i * self.mma_threads
            if r < cfg.bm and tile_m * cfg.bm + r < M:
                cute.copy(
                    scale_atom,
                    cute.make_tensor(mSA.iterator + (tile_m * cfg.bm + r), cute.make_layout(1)),
                    cute.make_tensor(sSA.iterator + r, cute.make_layout(1)),
                )
        for i in cutlass.range_constexpr(cute.ceil_div(cfg.bn, self.mma_threads)):
            c = tidx + i * self.mma_threads
            if c < cfg.bn and tile_n * cfg.bn + c < N:
                cute.copy(
                    scale_atom,
                    cute.make_tensor(mSB.iterator + (tile_n * cfg.bn + c), cute.make_layout(1)),
                    cute.make_tensor(sSB.iterator + c, cute.make_layout(1)),
                )
        cute.arch.cp_async_commit_group()

        # 阶段 4：MMA 片段与 ldmatrix 视图，与 sm80 相同。
        thr_mma = mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = mma.make_fragment_A(tCsA[None, None, None, 0])  # (MMA, MMA_M, MMA_K)
        tCrB = mma.make_fragment_B(tCsB[None, None, None, 0])  # (MMA, MMA_N, MMA_K)
        # Argmax 的 gC 是全局归约缓冲，片段几何应取 CTA 的 BF16 sC。
        if cutlass.const_expr(self.argmax):
            acc_shape = thr_mma.partition_C(sC).shape
        else:
            acc_shape = thr_mma.partition_C(gC).shape
        acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        acc.fill(0.0)
        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN), mma
        )
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN), mma
        )
        tXsA = s2r_A.get_slice(tidx).partition_S(sA)
        tXrA = s2r_A.get_slice(tidx).retile(tCrA)
        tXsB = s2r_B.get_slice(tidx).partition_S(sB)
        tXrB = s2r_B.get_slice(tidx).retile(tCrB)

        # 阶段 5：跨 tile 寄存器双缓冲，ldmatrix 与 MMA 交错；每个 split 至少一个 k-tile。
        # stages 静态展开，固定 swizzle 地址；第 r 轮 full 相位为 r%2，stage 释放点见 _k_tile。
        mainloop.consumer_wait(pipeline.PipelineState(cfg.stages, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)))
        cute.copy(s2r_A, tXsA[None, None, 0, 0], tXrA[None, None, 0])
        cute.copy(s2r_B, tXsB[None, None, 0, 0], tXrB[None, None, 0])
        # 完整轮次不加数据分支，避免片段 phi；不足一轮的尾部单独展开。
        n_full = k_tiles // cfg.stages
        for r in cutlass.range(n_full, unroll=1):
            for s in cutlass.range_constexpr(cfg.stages):
                self._k_tile(mainloop, mma, acc, tCrA, tCrB, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB,
                             s, r % 2, r * cfg.stages + s, k_tiles)
        tail = k_tiles - n_full * cfg.stages
        for s in cutlass.range_constexpr(cfg.stages - 1):
            if s < tail:
                self._k_tile(mainloop, mma, acc, tCrA, tCrB, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB,
                             s, n_full % 2, n_full * cfg.stages + s, k_tiles)

        cute.arch.cp_async_wait_group(0)
        # 不切 K 时这里保证 scale 可见且所有 ldmatrix 已完成，sC 才能覆盖 stage。
        # 切 K 时先写各线程独占的 workspace，下面计数前的屏障同时满足这两个依赖，无需重复等待。
        if cutlass.const_expr(not self.split):
            mma_sync.arrive_and_wait()

        # 阶段 5b：split-K 归约，与 sm80 相同的 workspace 格式与固定 z 序求和。
        is_last = cutlass.Boolean(True)
        tile_id = tile_m * tiles_n + tile_n
        cW = cute.local_tile(
            cute.make_identity_tensor((M, cute.size(mW, mode=[1]))), (cfg.bm, cfg.bn), (tile_m, tile_n)
        )
        tCcW = thr_mma.partition_C(cW)
        if cutlass.const_expr(self.split):
            tCgW = thr_mma.partition_C(cute.local_tile(mW[None, None, bidz], (cfg.bm, cfg.bn), (tile_m, tile_n)))
            for i in cutlass.range_constexpr(cute.size(acc)):
                if cute.elem_less(tCcW[i][0], M):
                    tCgW[i] = acc[i]
            cute.arch.fence_acq_rel_gpu()  # 本线程的部分和先于下面的计数对其它 CTA 可见
            mma_sync.arrive_and_wait()  # 全部 MMA 线程写完再计数
            if tidx == 0:
                sArrive[0] = cute.arch.atomic_add(cnt_ptr + tile_id, cutlass.Int32(1), sem="acq_rel", scope="gpu")
            mma_sync.arrive_and_wait()
            is_last = sArrive[0] == self.splits - 1
        if is_last:
            if cutlass.const_expr(self.split):
                cute.arch.fence_acq_rel_gpu()  # 与写方的 fence 配对：之后读到全部 split 的部分和
                acc.fill(0.0)
                for z in cutlass.range_constexpr(self.splits):
                    tCgWz = thr_mma.partition_C(cute.local_tile(mW[None, None, z], (cfg.bm, cfg.bn), (tile_m, tile_n)))
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        if cute.elem_less(tCcW[i][0], M):
                            acc[i] = acc[i] + tCgWz[i]
                if tidx == 0:
                    cute.make_tensor(cnt_ptr + tile_id, cute.make_layout(1))[0] = cutlass.Int32(0)

            # 阶段 6：寄存器内融合 scale，乘法顺序 (acc * a_scale) * b_scale 与 sm80 相同；片段偏移在 trace 期去重。
            tCcC = thr_mma.partition_C(cute.make_identity_tensor((cfg.bm, cfg.bn)))
            row0, col0 = tCcC[0]
            offsets = [tCcC.layout(i) for i in range(cute.size(acc))]
            sa = {r: sSA[row0 + r] for r in sorted({o[0] for o in offsets})}
            sb = {c: sSB[col0 + c] for c in sorted({o[1] for o in offsets})}
            out = cute.make_fragment_like(acc, self.out_dtype)
            for i in cutlass.range_constexpr(cute.size(acc)):
                out[i] = ((acc[i] * sa[offsets[i][0]]) * sb[offsets[i][1]]).to(self.out_dtype)

            # 阶段 7：stmatrix -> sC -> warp0 TMA store；128 B swizzle 同时匹配两侧布局。
            r2s = cute.make_tiled_copy_S(
                cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), self.out_dtype),
                cute.make_tiled_copy_C_atom(
                    cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4), self.out_dtype), mma
                ),
            )
            thr_r2s = r2s.get_slice(tidx)
            cute.copy(r2s, thr_r2s.retile(out), thr_r2s.partition_D(sC))
            if cutlass.const_expr(self.argmax):
                mma_sync.arrive_and_wait()
                self._store_argmax_tiles(sC, gC, tidx % 32, warp_idx, tile_m, tile_n, M, valid_n)
            else:
                # 通用代理写入的 sC 要对 TMA（异步代理）可见：每个写线程先 fence，再屏障。
                cute.arch.fence_proxy("async.shared", space="cta")
                mma_sync.arrive_and_wait()
                if warp_idx == 0:
                    tDsC, tDgC = cute.nvgpu.cpasync.tma_partition(
                        tma_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(gC, 0, 2)
                    )
                    cute.copy(tma_c, tDsC, tDgC)
                    cute.arch.cp_async_bulk_commit_group()
                    # CTA 退出前 TMA 必须读完 sC；只等读完成，写入 gmem 由 kernel 结束保证可见。
                    cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def _store_argmax_tiles(self, sC, pairs, lane, warp, tile_m, tile_n, rows, valid_n):
        cfg = self.cfg
        # 完成所有 K 段累加、两个 scale 和 BF16 舍入后再比较。填充列不能与真实负 logit 竞争。
        for i in cutlass.range_constexpr(cute.ceil_div(cfg.bm, self.mma_warps)):
            row = warp + i * self.mma_warps
            global_row = tile_m * cfg.bm + row
            if (row < cfg.bm) & (global_row < rows):
                best, best_id = cutlass.Float32(float("-inf")), cutlass.Int32(INVALID_INDEX)
                for j in cutlass.range_constexpr(cfg.bn // 32):
                    col = lane + j * 32
                    word = tile_n * cfg.bn + col
                    if word < valid_n:
                        value = cutlass.Float32(sC[row, col])
                        if argmax_take_other(best, best_id, value, word):
                            best, best_id = value, word
                best, best_id = warp_argmax(best, best_id)
                if lane == 0:
                    pairs[global_row, tile_n, 0] = best.bitcast(cutlass.Int32)
                    pairs[global_row, tile_n, 1] = best_id


def fp8_gemm(a, b, a_scale, b_scale, out_dtype=None, tile: str | None = None, splits: int | None = None):
    """显式调用 sm120 版本；参数、返回与异常同 sm80.fp8_gemm，另要求设备是 SM120。"""
    import torch

    from .dispatch import fp8_gemm as dispatch_gemm

    return dispatch_gemm(a, b, a_scale, b_scale, out_dtype or torch.bfloat16, tile, version="sm120", splits=splits)
