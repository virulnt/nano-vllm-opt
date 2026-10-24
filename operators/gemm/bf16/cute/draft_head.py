"""小 batch BF16 draft head 原型：warp MMA 后只输出每 16 个词的局部最大值。"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass.cute.runtime import make_ptr

_BK = 64
_STAGES = 3


@cute.jit
def _load_weight(copy: cute.CopyAtom, weight: cute.Tensor, smem: cute.Tensor, lane: Int32,
                 kt: Int32, stage: Int32):
    k8, start_v = (lane % 8) * 8, lane // 8
    for i in cutlass.range_constexpr(4):
        v = start_v + i * 4
        src = cute.make_tensor((weight.iterator + weight.layout((v, kt * _BK + k8))).align(16), (8,))
        dst = cute.make_tensor(cute.domain_offset((v, k8, stage), smem).iterator.align(16), (8,))
        cute.copy(copy, src, dst)


@cute.kernel
def _mma_argmax_tiles(weight: cute.Pointer, hidden: cute.Pointer, score: cute.Pointer, token: cute.Pointer,
                      batch: Int32, k: Int32):
    tile, _, _ = cute.arch.block_idx()
    lane, _, _ = cute.arch.thread_idx()
    # A=[16 词,K]，B=[最多 8 行,K]；按 K-major 存放供 ldmatrix.x4 读取。
    atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0,
                                     cute.make_layout((8, _BK), stride=(_BK, 1)))
    sm = cutlass.utils.SmemAllocator().allocate_tensor(
        BFloat16, cute.tile_to_shape(atom, (16, _BK, _STAGES), order=(0, 1, 2)), byte_alignment=128,
    )
    g = cute.make_tensor(weight + Int64(tile) * 16 * k, cute.make_layout((16, k), stride=(k, 1)))
    h = cute.make_tensor(hidden, cute.make_layout((batch, k), stride=(k, 1)))
    g2s = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                              BFloat16, num_bits_per_copy=128)
    mma = cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)))
    thread_mma = mma.get_slice(lane)
    ld_a = cute.make_tiled_copy_A(cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16), mma)
    thread_ld = ld_a.get_slice(lane)
    t_src = thread_ld.partition_S(sm)
    r_a = mma.make_fragment_A(thread_mma.partition_A(sm[None, None, 0]))
    t_dst = thread_ld.retile(r_a)
    r_b = cute.make_rmem_tensor((4, 1), BFloat16)
    acc = cute.make_rmem_tensor((4, 1, 1), Float32)
    acc.fill(0)
    k_tiles = k // _BK
    group, pair = lane // 4, lane % 4
    for s in cutlass.range_constexpr(_STAGES - 1):
        if s < k_tiles:
            _load_weight(g2s, g, sm, lane, s, s)
        cute.arch.cp_async_commit_group()
    for kt in range(k_tiles):
        stage = kt % _STAGES
        cute.arch.cp_async_wait_group(_STAGES - 2)
        cute.arch.sync_warp()
        for kb in cutlass.range_constexpr(4):
            cute.copy(ld_a, t_src[None, None, kb, stage], t_dst[None, None, kb])
            r_b.fill(0)
            if group < batch:
                for i in cutlass.range_constexpr(4):
                    r = kt * _BK + kb * 16 + pair * 2 + i % 2 + (i // 2) * 8
                    r_b[i, 0] = h[group, r]
            cute.gemm(mma, acc, r_a[None, None, kb], r_b, acc)
        nxt = kt + _STAGES - 1
        if nxt < k_tiles:
            _load_weight(g2s, g, sm, lane, nxt, nxt % _STAGES)
        cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    partial_score = cute.make_tensor(score + tile * batch, (batch,))
    partial_id = cute.make_tensor(token + tile * batch, (batch,))
    for i in cutlass.range_constexpr(2):
        # argmax 比较 BF16 舍入后的 logits（包括 tie），不把 FP32 排序提前。
        a0 = Float32(BFloat16(acc[i]))
        a8 = Float32(BFloat16(acc[i + 2]))
        best = a0
        index = group
        if a8 > a0:
            best, index = a8, group + 8
        for delta in cutlass.range_constexpr(3):
            other = cute.arch.shuffle_sync_bfly(best, 4 << delta)
            other_index = cute.arch.shuffle_sync_bfly(index, 4 << delta)
            if (other > best) | ((other == best) & (other_index < index)):
                best, index = other, other_index
        if (group == 0) & (pair * 2 + i < batch):
            partial_score[pair * 2 + i] = best
            partial_id[pair * 2 + i] = tile * 16 + index


@cute.jit
def _launch(weight: cute.Pointer, hidden: cute.Pointer, score: cute.Pointer, token: cute.Pointer,
            batch: Int32, vocab: Int32, k: Int32, stream: cuda.CUstream):
    _mma_argmax_tiles(weight, hidden, score, token, batch, k).launch(
        grid=(vocab // 16, 1, 1), block=(32, 1, 1), stream=stream,
    )


@cache
def _compile(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up CuTe draft head before CUDA graph capture")
    ptrs = [make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
            for dtype in (BFloat16, BFloat16, Float32, Int32)]
    return cute.compile(_launch, *ptrs, Int32(1), Int32(16), Int32(2560), cuda.CUstream(0),
                        options="--enable-tvm-ffi")


def bf16_draft_argmax(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16、连续权重，有限输入；B<=8、词表整除 16、K 整除 64。不接入 serving。"""
    if any(t.ndim != 2 or t.dtype != torch.bfloat16 or not t.is_cuda or not t.is_contiguous()
           or t.data_ptr() % 16 for t in (hidden, weight)) or hidden.device != weight.device:
        raise ValueError("expected aligned contiguous CUDA BF16 matrices on the same device")
    batch, k = hidden.shape
    vocab = weight.size(0)
    if not (0 < batch <= 8 and 0 < k < 2**31 and k == weight.size(1) and k % _BK == 0
            and 0 < vocab < 2**31 and vocab % 16 == 0):
        raise ValueError("requires B in [1,8], K divisible by 64 and vocab divisible by 16")
    device = hidden.device
    with torch.cuda.device(device):
        launch = _compile(device)
        scores = torch.empty((vocab // 16, batch), dtype=torch.float32, device=device)
        ids = torch.empty_like(scores, dtype=torch.int32)
        launch(weight.data_ptr(), hidden.data_ptr(), scores.data_ptr(), ids.data_ptr(), batch, vocab, k,
               torch.cuda.current_stream().cuda_stream)
        # 每 tile 内相同分数已取最小 id，跨 tile argmax 取最前的 tile。
        return ids.gather(0, scores.argmax(dim=0, keepdim=True)).squeeze(0).to(torch.int64)
