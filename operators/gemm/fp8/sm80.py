"""cp.async 多级流水 FP8 GEMM，sm_89 默认实现。

    E4M3 A/B -> cp.async 环形 smem -> ldmatrix + mma.sync -> FP32 acc
                                                               |
                      可选 split-K 固定序归约 -> 行/列 scale -> BF16/FP16

split-K 的最后一个 CTA 按 split 序号求和，到达顺序不影响结果；配置只改变 FP32 累加顺序。
数学契约：(a @ b.T) * a_scale[:,None] * b_scale[None,:]。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute

from operators.common.cute_support import INVALID_INDEX, launch_argmax_tiles

__all__ = ["Fp8GemmKernel", "TileConfig", "fp8_gemm"]

_MMA_SHAPE = (16, 8, 32)
_COPY_BYTES = 16  # cp.async 与输出写回都用 16 B 向量

# (BM, BN, BK, stages, warps_m, warps_n)。分档阈值与校验共用 dispatch.py，计算主体在本文件展开。
TILE_CONFIGS = {
    "m16": (16, 64, 128, 5, 1, 2),
    "m32": (32, 64, 128, 5, 2, 2),
    "wide": (128, 64, 128, 3, 2, 2),
    "vllm_n4k": (128, 128, 64, 5, 2, 4),
    "vllm_big": (128, 128, 64, 5, 2, 4),
    "vllm_n8k": (256, 128, 64, 3, 4, 2),
    "vllm_n4k_streamk": (128, 128, 64, 5, 2, 4),
}


@dataclass(frozen=True)
class TileConfig:
    """CTA tile 与 warp 排布；全部是编译期常量。"""

    bm: int
    bn: int
    bk: int
    stages: int
    warps_m: int
    warps_n: int

    @property
    def threads(self) -> int:
        return self.warps_m * self.warps_n * 32

    def smem_bytes(self, out_bytes: int = 2) -> int:
        # 主循环 smem 与 epilogue 暂存复用同一块，取两者较大值。
        return max(self.stages * (self.bm + self.bn) * self.bk, self.bm * self.bn * out_bytes)

    def validate(self) -> None:
        """编译前检查 tile 合法性；不合法是配置表写错，直接报错。"""
        mma_m, mma_n, mma_k = _MMA_SHAPE
        # B 的 permutation 把 N 方向扩成 16，ldmatrix 才能用 x4。
        if self.bm % (self.warps_m * mma_m) or self.bn % (self.warps_n * mma_n * 2):
            raise ValueError(f"{self}: BM/BN 必须整除 warp 排布 × MMA 形状")
        if self.bk not in (64, 128) or self.bk % mma_k:
            raise ValueError(f"{self}: BK 只支持 64 或 128")
        if self.stages < 3:
            raise ValueError(f"{self}: 流水级数至少为 3")
        chunks_k = self.bk // _COPY_BYTES
        if self.threads % chunks_k or self.bm % (self.threads // chunks_k) or self.bn % (self.threads // chunks_k):
            raise ValueError(f"{self}: cp.async 线程排布必须整除 (BM, BK) 与 (BN, BK)")
        chunks_n = self.bn // 8
        if self.threads % chunks_n or self.bm % (self.threads // chunks_n):
            raise ValueError(f"{self}: 输出写回线程排布必须整除 (BM, BN)")
        if self.smem_bytes() > 101376:
            raise ValueError(f"{self}: smem {self.smem_bytes()} B 超过 sm_89/sm_120 单 CTA 上限 101376 B")


def _ab_smem_layout(cfg: TileConfig, rows: int):
    """K-major smem：BK=128/64 分别用 Swizzle<3,4,3>/<2,4,3>，匹配 cp.async 与 ldmatrix 访问。"""
    atom = cute.make_composed_layout(
        cute.make_swizzle(3 if cfg.bk == 128 else 2, 4, 3),
        0,
        cute.make_layout((8, cfg.bk), stride=(cfg.bk, 1)),
    )
    return cute.tile_to_shape(atom, (rows, cfg.bk, cfg.stages), order=(0, 1, 2))


def _c_smem_layout(cfg: TileConfig):
    """16 位输出 smem：16 B 块号与行号 XOR，分散同列 8 行的 bank 访问。

    swizzle 按字节而非元素寻址，块内位数必须为 4；写成 3 会让 r 与 r+4 行仍冲突。
    """
    width = min(cfg.bn, 64)
    chunk_bits = int(math.log2(width // 8))  # 每行 16 B 块数的位数，行距恰为 2^(4 + chunk_bits) 字节
    atom = cute.make_composed_layout(
        cute.make_swizzle(chunk_bits, 4, chunk_bits),
        0,
        cute.make_layout((8, width), stride=(width, 1)),
    )
    return cute.tile_to_shape(atom, (cfg.bm, cfg.bn), order=(0, 1))


class Fp8GemmKernel:
    """``out[M,N] = (a[M,K] @ b[N,K]^T) * a_scale[M,None] * b_scale[None,N]``。

    入口只接受裸指针与运行时整数，避免每次调用构造 DLPack 张量；对齐假设由 Torch 入口校验：
    a/b 首地址与行距 16 B 对齐、K 是 16 的倍数、N 是 8 的倍数、out 行主序连续。

    ``even=True`` 要求 M/N/K 分别为 BM/BN/BK 的倍数，省去边界谓词；否则统一用带谓词路径，
    不在主循环混入整块/尾块双分支，避免重复地址计算与搬运指令。

    ``argmax=True`` 时 c_ptr 是 [M, tiles_n, 2] 的 Int32 缓冲，每个 pair 保存 BF16 舍入后的分数位模式
    （拓宽到 FP32）和逻辑列号；valid_n 之外的列不参与归约。

    ``splits > 1`` 是 split-K 版本（段数是编译期常量，归约时各段读回可以并发发出），额外要求：
    - ``ws_ptr``：FP32 workspace，(splits, M, ldw)，ldw = ceil(N / BN) * BN；不需要清零，每个 split
      在计数前写完自己负责的全部有效行；
    - ``cnt_ptr``：Int32 计数器，至少 ceil(M / BM) * ceil(N / BN) 个，launch 前必须全为零；最后到达的
      CTA 把自己的计数器复位为零，所以同一缓冲可被同一 stream 上后续 launch 复用，但不能被
      两个并发执行的 launch 共用；
    - ``k_per``：每个 split 的 k-tile 数，调用方保证 (splits - 1) * k_per < k_tiles，即每个 split 非空。
    """

    def __init__(
        self, cfg: TileConfig, out_dtype: type[cutlass.Numeric], even: bool, splits: int = 1, *, argmax: bool = False,
    ):
        cfg.validate()
        if splits < 1:
            raise ValueError("splits 必须 >= 1")
        if argmax and out_dtype is not cutlass.BFloat16:
            raise ValueError("FP8 GEMM+Argmax 要求 BF16 舍入")
        self.cfg = cfg
        self.out_dtype = out_dtype
        self.even = even
        self.argmax = argmax
        self.splits = splits
        self.split = splits > 1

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
        output_ptr: cute.Pointer = None,
    ):
        cfg = self.cfg
        # 对齐假设写进类型，cp.async 与 16 B 写回才能证明向量化合法。
        k = cute.assume(k, divby=cfg.bk if self.even else 16)
        n = cute.assume(n, divby=8)
        lda = cute.assume(lda, divby=16)
        ldb = cute.assume(ldb, divby=16)
        mA = cute.make_tensor(a_ptr, cute.make_layout((m, k), stride=(lda, 1)))  # (M, K)，FP8
        mB = cute.make_tensor(b_ptr, cute.make_layout((n, k), stride=(ldb, 1)))  # (N, K)，FP8
        tiles_n = cute.ceil_div(n, cfg.bn)
        if cutlass.const_expr(self.argmax):
            mC = cute.make_tensor(c_ptr, cute.make_layout((m, tiles_n, 2), stride=(2 * tiles_n, 2, 1)))
        else:
            mC = cute.make_tensor(c_ptr, cute.make_layout((m, n), stride=(n, 1)))  # (M, N)，BF16/FP16
        mSA = cute.make_tensor(a_scale_ptr, cute.make_layout(m))  # (M,)，FP32
        mSB = cute.make_tensor(b_scale_ptr, cute.make_layout(n))  # (N,)，FP32

        sA_layout = _ab_smem_layout(cfg, cfg.bm)
        sB_layout = _ab_smem_layout(cfg, cfg.bn)
        sC_layout = _c_smem_layout(cfg)

        chunks_k = cfg.bk // _COPY_BYTES
        g2s = cute.make_tiled_copy_tv(
            cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                cutlass.Float8E4M3FN,
                num_bits_per_copy=_COPY_BYTES * 8,
            ),
            cute.make_layout((cfg.threads // chunks_k, chunks_k), stride=(chunks_k, 1)),
            cute.make_layout((1, _COPY_BYTES)),
        )
        chunks_n = cfg.bn // 8
        s2g = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.out_dtype, num_bits_per_copy=128),
            cute.make_layout((cfg.threads // chunks_n, chunks_n), stride=(chunks_n, 1)),
            cute.make_layout((1, 8)),
        )
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((cfg.warps_m, cfg.warps_n, 1)),
            permutation_mnk=(cfg.warps_m * 16, cfg.warps_n * 16, 32),
        )

        # 光栅化：沿 M 方向每 raster 个 CTA 一组再推进 N，让同组共享 B 列块、提高 L2 复用。
        tiles_m = cute.ceil_div(m, cfg.bm)
        ldw = tiles_n * cfg.bn
        mW = cute.make_tensor(ws_ptr, cute.make_layout((m, ldw, self.splits), stride=(ldw, 1, m * ldw)))  # (M, ldw, S)，FP32
        self.kernel(
            mA, mB, mSA, mSB, mC, mW, cnt_ptr, sA_layout, sB_layout, sC_layout, g2s, s2g, mma, raster, k_per, valid_n
        ).launch(
            grid=(tiles_m * raster, cute.ceil_div(tiles_n, raster), self.splits),
            block=(cfg.threads, 1, 1),
            stream=stream,
        )
        if cutlass.const_expr(self.argmax):
            # 同一 TVM-FFI 调用连续发射两阶段，避免中间回到 Python、拉大短 kernel 间隙。
            launch_argmax_tiles(c_ptr, output_ptr, m, tiles_n, stream)

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mSA: cute.Tensor,
        mSB: cute.Tensor,
        mC: cute.Tensor,
        mW: cute.Tensor,
        cnt_ptr: cute.Pointer,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        sC_layout: cute.ComposedLayout,
        g2s: cute.TiledCopy,
        s2g: cute.TiledCopy,
        mma: cute.TiledMma,
        raster: cutlass.Int32,
        k_per: cutlass.Int32,
        valid_n: cutlass.Int32,
    ):
        cfg = self.cfg
        even = self.even
        tiler = (cfg.bm, cfg.bn, cfg.bk)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        tile_m = bidx // raster
        tile_n = bidx % raster + bidy * raster
        M = cute.size(mA, mode=[0])
        N = cute.size(mB, mode=[0])
        K = cute.size(mA, mode=[1])
        tiles_n = cute.ceil_div(N, cfg.bn)

        if tile_m * cfg.bm < M and tile_n * cfg.bn < N:
            coord = (tile_m, tile_n, None)
            # 阶段 1：CTA 视图。通用版本把 K 余数放到第一个 k-tile：整体左移 residue，越界列由坐标判定跳过。
            gA = cute.local_tile(mA, tiler, coord, proj=(1, None, 1))  # (BM, BK, k_tiles)
            gB = cute.local_tile(mB, tiler, coord, proj=(None, 1, 1))  # (BN, BK, k_tiles)
            if cutlass.const_expr(self.argmax):
                gC = mC
            else:
                gC = cute.local_tile(mC, tiler, coord, proj=(1, 1, None))  # (BM, BN)
            residue = K - cutlass.Int32(cfg.bk) * cute.size(gA, mode=[2])  # <= 0，且是 16 的倍数
            cA = cute.local_tile(cute.make_identity_tensor(mA.shape), tiler, coord, proj=(1, None, 1))
            cB = cute.local_tile(cute.make_identity_tensor(mB.shape), tiler, coord, proj=(None, 1, 1))
            if cutlass.const_expr(not even):
                gA = cute.domain_offset((0, residue, 0), gA)
                gB = cute.domain_offset((0, residue, 0), gB)
                gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
                gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
                cA = cute.domain_offset((0, residue, 0), cA)
                cB = cute.domain_offset((0, residue, 0), cB)

            # 主循环与 epilogue 复用 smem，避免大 tile 超预算；Align/MemRange 提供 DSL struct 元数据。
            @cute.struct
            class StorageAB:
                __annotations__ = {
                    "a": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cfg.stages * cfg.bm * cfg.bk], 128],
                    "b": cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, cfg.stages * cfg.bn * cfg.bk], 128],
                }

            @cute.struct
            class StorageC:
                __annotations__ = {
                    "c": cute.struct.Align[cute.struct.MemRange[self.out_dtype, cfg.bm * cfg.bn], 128],
                }

            smem = cutlass.utils.SmemAllocator()
            raw = smem.allocate(max(StorageAB.size_in_bytes(), StorageC.size_in_bytes()), byte_alignment=128)
            # scale 不与主循环 buffer 共用：epilogue 写 sC 时仍要读它。
            sSA = smem.allocate_tensor(cutlass.Float32, cute.make_layout(cfg.bm), byte_alignment=16)  # (BM,)
            sSB = smem.allocate_tensor(cutlass.Float32, cute.make_layout(cfg.bn), byte_alignment=16)  # (BN,)
            # 非 split 路径不访问计数器；借用已有 view，不额外分配 smem。
            sArrive = sSA
            if cutlass.const_expr(self.split):
                sArrive = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1), byte_alignment=4)  # (1,)
            sA = StorageAB(raw).a.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)  # (BM, BK, stages)
            sB = StorageAB(raw).b.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)  # (BN, BK, stages)
            sC = StorageC(raw).c.get_tensor(sC_layout.outer, swizzle=sC_layout.inner)  # (BM, BN)

            thr_g2s = g2s.get_slice(tidx)
            tAgA = thr_g2s.partition_S(gA)  # (CPY, CPY_M, CPY_K, k_tiles)
            tAsA = thr_g2s.partition_D(sA)  # (CPY, CPY_M, CPY_K, stages)
            tBgB = thr_g2s.partition_S(gB)
            tBsB = thr_g2s.partition_D(sB)
            tAcA = thr_g2s.partition_S(cA)
            tBcB = thr_g2s.partition_S(cB)
            # split 时本 CTA 只处理全局 k-tile [k_begin, k_begin + k_tiles)；K 余数只落在全局第 0 个 k-tile。
            k_begin = cutlass.Int32(0)
            k_tiles = cute.size(tAgA, mode=[3])
            if cutlass.const_expr(self.split):
                k_begin = bidz * k_per
                k_tiles = cutlass.min(k_per, k_tiles - k_begin)

            # 行越界谓词只算一次、之后不变；整除特化不生成谓词。
            tApA = cute.make_rmem_tensor(
                cute.make_layout(
                    (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                    stride=(cute.size(tAgA, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            tBpB = cute.make_rmem_tensor(
                cute.make_layout(
                    (tBgB.shape[0][1], cute.size(tBgB, mode=[1]), cute.size(tBgB, mode=[2])),
                    stride=(cute.size(tBgB, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            if cutlass.const_expr(not even):
                for v in cutlass.range_constexpr(tApA.shape[0]):
                    for i in cutlass.range_constexpr(tApA.shape[1]):
                        tApA[v, i, 0] = cute.elem_less(tAcA[(0, v), i, 0, 0][0], M)
                for v in cutlass.range_constexpr(tBpB.shape[0]):
                    for i in cutlass.range_constexpr(tBpB.shape[1]):
                        tBpB[v, i, 0] = cute.elem_less(tBcB[(0, v), i, 0, 0][0], N)

            # 阶段 2：预取操作数和 scale；scale 到 epilogue 才消费，越界输出不写回。
            scale_atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS),
                cutlass.Float32,
                num_bits_per_copy=32,
            )
            for i in cutlass.range_constexpr(cute.ceil_div(cfg.bm, cfg.threads)):
                r = tidx + i * cfg.threads
                if r < cfg.bm and tile_m * cfg.bm + r < M:
                    cute.copy(
                        scale_atom,
                        cute.make_tensor(mSA.iterator + (tile_m * cfg.bm + r), cute.make_layout(1)),
                        cute.make_tensor(sSA.iterator + r, cute.make_layout(1)),
                    )
            for i in cutlass.range_constexpr(cute.ceil_div(cfg.bn, cfg.threads)):
                c = tidx + i * cfg.threads
                if c < cfg.bn and tile_n * cfg.bn + c < N:
                    cute.copy(
                        scale_atom,
                        cute.make_tensor(mSB.iterator + (tile_n * cfg.bn + c), cute.make_layout(1)),
                        cute.make_tensor(sSB.iterator + c, cute.make_layout(1)),
                    )

            if cutlass.const_expr(even):
                self._load_tile(g2s, tAgA, tAsA, tApA, tBgB, tBsB, tBpB, k_begin, 0, -1, 1)
            else:
                # K 尾部参与有效点积，stage 0 的越界列必须清零，避免未初始化 FP8/NaN 污染结果。
                # M/N 越界只影响不写回的输出，无需清零。
                if residue != 0 and k_begin == 0:
                    tAsA[None, None, None, 0].fill(0)
                    tBsB[None, None, None, 0].fill(0)
                    cute.arch.sync_threads()
                # 第一个 k-tile 按列坐标判定：全局第 0 个 k-tile 跳过左移出的负列，其余 k-tile 列坐标全非负。
                for kc in cutlass.range_constexpr(tApA.shape[2]):
                    if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, kc, k_begin][1]):
                        cute.copy(
                            g2s, tAgA[None, None, kc, k_begin], tAsA[None, None, kc, 0], pred=tApA[None, None, kc]
                        )
                for kc in cutlass.range_constexpr(tBpB.shape[2]):
                    if cute.elem_less(cutlass.Int32(-1), tBcB[0, 0, kc, k_begin][1]):
                        cute.copy(
                            g2s, tBgB[None, None, kc, k_begin], tBsB[None, None, kc, 0], pred=tBpB[None, None, kc]
                        )
            cute.arch.cp_async_commit_group()
            for s in cutlass.range_constexpr(1, cfg.stages - 1):
                if s < k_tiles:
                    self._load_tile(g2s, tAgA, tAsA, tApA, tBgB, tBsB, tBpB, k_begin + s, s, -1, 1)
                cute.arch.cp_async_commit_group()  # K 比预取深度短时提交空 group，wait_group 计数才对齐

            # 阶段 3：MMA 片段与 ldmatrix 视图。b16 ldmatrix 搬的是位模式，4 B 恰好是 K 连续的 4 个 FP8。
            thr_mma = mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = mma.make_fragment_A(tCsA[None, None, None, 0])  # (MMA, MMA_M, MMA_K)
            tCrB = mma.make_fragment_B(tCsB[None, None, None, 0])  # (MMA, MMA_N, MMA_K)
            if cutlass.const_expr(self.argmax):
                acc = mma.make_fragment_C(thr_mma.partition_C(sC))
            else:
                acc = mma.make_fragment_C(thr_mma.partition_C(gC))  # (MMA, MMA_M, MMA_N)，FP32
            acc.fill(0.0)

            s2r_A = cute.make_tiled_copy_A(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN), mma
            )
            s2r_B = cute.make_tiled_copy_B(
                cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float8E4M3FN), mma
            )
            thr_s2r_A = s2r_A.get_slice(tidx)
            thr_s2r_B = s2r_B.get_slice(tidx)
            tXsA = thr_s2r_A.partition_S(sA)
            tXrA = thr_s2r_A.retile(tCrA)
            tXsB = thr_s2r_B.partition_S(sB)
            tXrB = thr_s2r_B.retile(tCrB)

            k_blocks = cute.size(tCrA, mode=[2])
            cute.arch.cp_async_wait_group(cfg.stages - 2)
            cute.arch.sync_threads()
            cute.copy(s2r_A, tXsA[None, None, 0, 0], tXrA[None, None, 0])
            cute.copy(s2r_B, tXsB[None, None, 0, 0], tXrB[None, None, 0])

            # 阶段 4：环形流水，按 stages 静态展开，固定 smem 地址。
            #   读 kt%stages -> ldmatrix/MMA 与下一 tile 搬运交错 -> commit/wait -> 预取寄存器
            # 写入 (kt-1)%stages；上一轮末尾 barrier 已保证该 stage 读完。
            for kt_outer in range(cute.ceil_div(k_tiles, cfg.stages)):
                kt0 = kt_outer * cfg.stages
                for s in cutlass.range_constexpr(cfg.stages):
                    if kt0 + s < k_tiles:
                        k_load = kt0 + s + cfg.stages - 1
                        write = (s + cfg.stages - 1) % cfg.stages
                        for kb in cutlass.range_constexpr(k_blocks):
                            src = s
                            if cutlass.const_expr(kb == k_blocks - 1):
                                if k_load < k_tiles:
                                    self._load_tile(
                                        g2s, tAgA, tAsA, tApA, tBgB, tBsB, tBpB, k_begin + k_load, write, kb, k_blocks
                                    )
                                cute.arch.cp_async_commit_group()  # 越过 K 末尾也提交空 group，wait_group 计数才对齐
                                src = (s + 1) % cfg.stages
                                cute.arch.cp_async_wait_group(cfg.stages - 2)
                                cute.arch.sync_threads()  # 下一份 cp.async 对全 CTA 可见；上一轮读完的 stage 可被覆盖
                            kb_next = (kb + 1) % k_blocks
                            cute.copy(s2r_A, tXsA[None, None, kb_next, src], tXrA[None, None, kb_next])
                            cute.copy(s2r_B, tXsB[None, None, kb_next, src], tXrB[None, None, kb_next])
                            # 编译期条件与运行期条件分开写：DSL 只在单独的 const_expr 分支上做编译期裁剪。
                            if cutlass.const_expr(kb != k_blocks - 1):  # noqa: SIM102
                                if k_load < k_tiles:
                                    self._load_tile(
                                        g2s, tAgA, tAsA, tApA, tBgB, tBsB, tBpB, k_begin + k_load, write, kb, k_blocks
                                    )
                            cute.gemm(mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()  # scale 可见；之后 sC 会覆盖主循环 smem

            # 阶段 4b：各 split 写 FP32 workspace -> fence -> 计数 -> 最后 CTA 按 0..S-1 求和。
            # 只写有效行，列补齐到 BN；各线程独占片段，无需 shared 交换。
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
                cute.arch.sync_threads()  # 全 CTA 写完再计数
                if tidx == 0:
                    sArrive[0] = cute.arch.atomic_add(cnt_ptr + tile_id, cutlass.Int32(1), sem="acq_rel", scope="gpu")
                cute.arch.sync_threads()
                is_last = sArrive[0] == self.splits - 1
            if is_last:
                if cutlass.const_expr(self.split):
                    cute.arch.fence_acq_rel_gpu()  # 与写方的 fence 配对：之后读到全部 split 的部分和
                    acc.fill(0.0)
                    for z in cutlass.range_constexpr(self.splits):
                        tCgWz = thr_mma.partition_C(
                            cute.local_tile(mW[None, None, z], (cfg.bm, cfg.bn), (tile_m, tile_n))
                        )
                        for i in cutlass.range_constexpr(cute.size(acc)):
                            if cute.elem_less(tCcW[i][0], M):
                                acc[i] = acc[i] + tCgWz[i]
                    if tidx == 0:
                        # 本 launch 内不会再有 CTA 访问这个计数器；复位后同 stream 的下一次 launch 可直接复用。
                        cute.make_tensor(cnt_ptr + tile_id, cute.make_layout(1))[0] = cutlass.Int32(0)
                self._epilogue(acc, mma, sSA, sSB, sC, gC, s2g, tidx, tile_m, tile_n, M, N, valid_n)

    @cute.jit
    def _epilogue(
        self,
        acc: cute.Tensor,
        mma: cute.TiledMma,
        sSA: cute.Tensor,
        sSB: cute.Tensor,
        sC: cute.Tensor,
        gC: cute.Tensor,
        s2g: cute.TiledCopy,
        tidx: cutlass.Int32,
        tile_m: cutlass.Int32,
        tile_n: cutlass.Int32,
        M: cutlass.Int32,
        N: cutlass.Int32,
        valid_n: cutlass.Int32,
    ):
        """融合 scale 后写回 BF16/FP16 或 tile 最大值；split-K 仅由最后到达的 CTA 写。"""
        cfg = self.cfg
        thr_mma = mma.get_slice(tidx)
        even = self.even
        tiler = (cfg.bm, cfg.bn, cfg.bk)
        coord = (tile_m, tile_n, None)
        # 阶段 5：固定顺序 (acc * a_scale) * b_scale；trace 期按行/列去重 scale 读取。
        tCcC_local = thr_mma.partition_C(cute.make_identity_tensor((cfg.bm, cfg.bn)))
        row0, col0 = tCcC_local[0]
        offsets = [tCcC_local.layout(i) for i in range(cute.size(acc))]
        # 标量索引读取 FP32；上游 Tensor 标注还包含切片和坐标张量的返回类型。
        sa = {r: cast(cutlass.Float32, sSA[row0 + r]) for r in sorted({o[0] for o in offsets})}
        sb = {c: cast(cutlass.Float32, sSB[col0 + c]) for c in sorted({o[1] for o in offsets})}
        out = cute.make_fragment_like(acc, self.out_dtype)
        for i in cutlass.range_constexpr(cute.size(acc)):
            value = cast(cutlass.Float32, acc[i])
            out[i] = ((value * sa[offsets[i][0]]) * sb[offsets[i][1]]).to(self.out_dtype)
        cute.autovec_copy(out, thr_mma.partition_C(sC))
        cute.arch.sync_threads()

        if cutlass.const_expr(self.argmax):
            self._store_argmax_tiles(sC, gC, tidx % 32, tidx // 32, tile_m, tile_n, M, valid_n)
        else:
            # N 是 8 的倍数，所以 16 B 向量要么全在界内要么全越界。
            thr_s2g = s2g.get_slice(tidx)
            tDsC = thr_s2g.partition_S(sC)
            tDgC = thr_s2g.partition_D(gC)
            tDrC = cute.make_fragment_like(tDsC, self.out_dtype)
            cute.autovec_copy(tDsC, tDrC)
            if cutlass.const_expr(even):
                cute.copy(s2g, tDrC, tDgC)
            else:
                cC = cute.local_tile(cute.make_identity_tensor((M, N)), tiler, coord, proj=(1, 1, None))
                tDcC = thr_s2g.partition_S(cC)
                for i in cutlass.range_constexpr(cute.size(tDrC, mode=[1])):
                    for j in cutlass.range_constexpr(cute.size(tDrC, mode=[2])):
                        if cute.elem_less(tDcC[0, i, j][0], M) and cute.elem_less(tDcC[0, i, j][1], N):
                            cute.copy(s2g, tDrC[None, i, j], tDgC[None, i, j])

    @cute.jit
    def _store_argmax_tiles(self, sC, pairs, lane, warp, tile_m, tile_n, rows, valid_n):
        cfg = self.cfg
        warps = cfg.threads // 32
        # 共享内存已是 BF16，与未融合写回的舍入点相同；补齐列不参与比较。
        for i in cutlass.range_constexpr(cute.ceil_div(cfg.bm, warps)):
            row = warp + i * warps
            global_row = tile_m * cfg.bm + row
            if (row < cfg.bm) & (global_row < rows):
                packed = cutlass.Uint32(0)
                for j in cutlass.range_constexpr(cfg.bn // 32):
                    col = lane + j * 32
                    if tile_n * cfg.bn + col < valid_n:
                        bits = cutlass.Uint32(sC[row, col].bitcast(cutlass.Uint16))
                        # 高 16 位按 BF16 数值排序，低 16 位按本地列号降序，以一条整数 REDUX 归约。
                        ordered = bits ^ (0x8000 | ((bits >> 15) * 0x7FFF))
                        magnitude = bits & 0x7FFF
                        if magnitude == 0:
                            ordered = cutlass.Uint32(0x8000)  # +0/-0 同分。
                        if magnitude > 0x7F80:
                            ordered = cutlass.Uint32(0xFFFF)  # NaN 优先，与 torch.argmax 一致。
                        key = (ordered << 16) | cutlass.Uint32(0xFFFF - col)
                        packed = cutlass.max(packed, key)
                packed = cute.arch.warp_redux_sync(packed, "umax")
                if lane == 0:
                    best, best_id = cutlass.Float32(float("-inf")), cutlass.Int32(INVALID_INDEX)
                    if packed != 0:  # 整个 tile 都是补齐列时不读 sC。
                        col = cutlass.Int32(0xFFFF - (packed & 0xFFFF))
                        best = cutlass.Float32(sC[row, col])
                        best_id = tile_n * cfg.bn + col
                    pairs[global_row, tile_n, 0] = best.bitcast(cutlass.Int32)
                    pairs[global_row, tile_n, 1] = best_id

    @cute.jit
    def _load_tile(
        self,
        g2s: cute.TiledCopy,
        tAgA: cute.Tensor,
        tAsA: cute.Tensor,
        tApA: cute.Tensor,
        tBgB: cute.Tensor,
        tBsB: cute.Tensor,
        tBpB: cute.Tensor,
        k_load: cutlass.Int32,
        write: cutlass.Constexpr,
        part: cutlass.Constexpr,
        parts: cutlass.Constexpr,
    ):
        """发起 k-tile ``k_load`` 到 stage ``write`` 的搬运；``part >= 0`` 时只发行号 % parts == part 的行。"""
        for i in cutlass.range_constexpr(cute.size(tAgA, mode=[1])):
            if cutlass.const_expr(part < 0 or i % parts == part):
                if cutlass.const_expr(self.even):
                    cute.copy(g2s, tAgA[None, i, None, k_load], tAsA[None, i, None, write])
                else:
                    cute.copy(g2s, tAgA[None, i, None, k_load], tAsA[None, i, None, write], pred=tApA[None, i, None])
        for i in cutlass.range_constexpr(cute.size(tBgB, mode=[1])):
            if cutlass.const_expr(part < 0 or i % parts == part):
                if cutlass.const_expr(self.even):
                    cute.copy(g2s, tBgB[None, i, None, k_load], tBsB[None, i, None, write])
                else:
                    cute.copy(g2s, tBgB[None, i, None, k_load], tBsB[None, i, None, write], pred=tBpB[None, i, None])


def fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    tile: str | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """调用 sm80 版本；不修改输入，在当前 CUDA stream 上执行。

    Args:
        a: [M, K] CUDA E4M3，K 连续且首地址 / 行距 16 B 对齐，K 为正的 16 倍数。
        b: [N, K] 同设备 E4M3，布局与 a 相同，N 为 8 的倍数。
        a_scale: [M] 连续 CUDA FP32 逐行 scale。
        b_scale: [N] 连续 CUDA FP32 逐通道 scale。
        out_dtype: 输出 dtype，仅 BF16 或 FP16。
        tile: kernel.TILE_IDS 中的档位；None 按 kernel.select_tile 分档。
        splits: split-K 段数；None 按 kernel._auto_splits 选择，1 表示不切 K。实际段数会收缩到
            每段非空。

    Returns:
        [M, N] 连续 CUDA 输出；M/N 为零时不编译。

    Raises:
        TypeError: dtype 不符合输入契约。
        ValueError: shape、stride、对齐、tile 或 splits 不合法。
        RuntimeError: 缺 CuTe DSL、设备低于 SM89，或在 graph capture 中首次编译 / 首次分配 split-K
            计数器。使用 CUDA graph 前须在 capture 外预热该档位 / dtype / 整除路径 / 是否切 K。
    """
    from .dispatch import fp8_gemm as dispatch_gemm

    return dispatch_gemm(a, b, a_scale, b_scale, out_dtype, tile, version="sm80", splits=splits)
