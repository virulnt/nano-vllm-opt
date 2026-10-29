"""CuTe 词表采样：宽词表 Top-K 与确定性 draft 的拒绝采样。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute
from cutlass.utils import SmemAllocator

from operators.common.cute_support import (
    ARGMAX_THREADS,
    ARGMAX_WARPS,
    INVALID_INDEX,
    argmax_take_other,
    block_argmax,
    launch,
    reduce_argmax_tiles,
)

_TOP_K_TILE = 4096
_TOP_K_TILES_PER_PASS = 4
_TOP_K_THREADS = 128


@cute.kernel
def _encode_top_k(scores: cute.Pointer, keys: cute.Pointer, vocab: Int32, width: Int32, first_col: Int32):
    block, row, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    src = cute.make_tensor(scores + Int64(row) * vocab, (vocab,))
    dst = cute.make_tensor(keys + Int64(row) * width, (width,))
    for i in cutlass.range_constexpr(4):
        local_col = block * (4 * _TOP_K_THREADS) + tid + i * _TOP_K_THREADS
        col = first_col + local_col
        key = Int64(-9223372036854775808)
        if col < vocab:
            bits = src[col].bitcast(Int32)
            mag = bits & Int32(0x7FFFFFFF)
            # 与宽词表 Torch stable radix sort 对齐：±0 同分，NaN 排在 +inf 之前。
            ordered = bits
            if mag == 0:
                ordered = Int32(0)
            elif mag > Int32(0x7F800000):
                ordered = Int32(0x7FFFFFFF)
            elif bits < 0:
                ordered = bits ^ Int32(0x7FFFFFFF)
            key = (Int64(ordered) << 32) | Int64(0xFFFFFFFF - Int64(col))
        dst[local_col] = key


@cute.jit
def _launch_encode(scores: cute.Pointer, keys: cute.Pointer, rows: Int32, vocab: Int32, width: Int32,
                   first_col: Int32, stream: cuda.CUstream):
    _encode_top_k(scores, keys, vocab, width, first_col).launch(
        grid=(width // (4 * _TOP_K_THREADS), rows, 1), block=(_TOP_K_THREADS, 1, 1), stream=stream,
    )


def top_k_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """连续 FP32 [R, V]；返回按分数降序、同分按 ID 升序的 int64 [R, K]。"""
    if scores.ndim != 2 or scores.dtype != torch.float32 or not scores.is_cuda or not scores.is_contiguous():
        raise ValueError("CuTe Top-K 要求连续 CUDA FP32 scores[R,V]")
    rows, vocab = scores.shape
    padded = ((vocab + _TOP_K_TILE - 1) // _TOP_K_TILE) * _TOP_K_TILE
    if not (0 < rows <= 65535 and 0 < k <= min(vocab, 64) and padded < 2**31):
        raise ValueError("CuTe Top-K 只支持非空宽词表和 1..64 个候选")
    tiles = padded // _TOP_K_TILE
    scratch = torch.empty(rows * min(tiles, _TOP_K_TILES_PER_PASS) * _TOP_K_TILE, device=scores.device, dtype=torch.int64)
    candidates = []
    for first_tile in range(0, tiles, _TOP_K_TILES_PER_PASS):
        count = min(_TOP_K_TILES_PER_PASS, tiles - first_tile)
        width = count * _TOP_K_TILE
        keys = scratch[:rows * width].view(rows, count, _TOP_K_TILE)
        launch(_launch_encode, (scores, keys), (Float32, Int64), (Int32(1),) * 4,
               rows, vocab, width, first_tile * _TOP_K_TILE)
        # 全局 top-k 必在各块 top-k 的并集；仅保留这些候选，再复用键缓冲。
        candidates.append(keys.topk(k, dim=-1, sorted=False).values.flatten(1))
    best = torch.cat(candidates, dim=1).topk(k, dim=-1).values
    return 0xFFFFFFFF - (best & 0xFFFFFFFF)


_REJECTION_TILE = 1024


@cute.kernel
def _rejection(
    probs: cute.Pointer, drafts: cute.Pointer, cu: cute.Pointer, uniforms: cute.Pointer, noise: cute.Pointer,
    counts: cute.Pointer, pairs: cute.Pointer, sequences: Int32, num_rows: Int32, vocab: Int32, tiles: Int32,
):
    tile, seq, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    bounds = cute.make_tensor(cu, (sequences + 1,))
    ids = cute.make_tensor(drafts, (num_rows,))
    rnd = cute.make_tensor(uniforms, (num_rows,))
    smem = SmemAllocator()
    selected = smem.allocate_tensor(Int32, cute.make_layout(2))
    scores = smem.allocate_tensor(Float32, cute.make_layout(ARGMAX_WARPS))
    best_ids = smem.allocate_tensor(Int32, cute.make_layout(ARGMAX_WARPS))

    if tid == 0:
        start, end = bounds[seq], bounds[seq + 1]
        row, excluded = end - 1, Int32(-1)
        for r in cutlass.range(start, end - 1):
            if excluded < 0:
                token = ids[r]
                p = cute.make_tensor(probs + Int64(r) * vocab, (vocab,))[token]
                if not (rnd[r] < p):
                    row, excluded = r, token
        selected[0], selected[1] = row, excluded
        # 每个 tile 只重复 K 个标量判定，避免为行选择单独发射 kernel；仅 tile 0 写接受深度。
        if tile == 0:
            cute.make_tensor(counts, (sequences,))[seq] = row - start
    cute.arch.sync_threads()

    row, excluded = selected[0], selected[1]
    p = cute.make_tensor(probs + Int64(row) * vocab, (vocab,))
    q = cute.make_tensor(noise + Int64(seq) * vocab, (vocab,))
    best, best_id = Float32(float("-inf")), Int32(INVALID_INDEX)
    for i in cutlass.range_constexpr(_REJECTION_TILE // ARGMAX_THREADS):
        token = Int64(tile) * _REJECTION_TILE + tid + i * ARGMAX_THREADS
        if (token < vocab) & (token != excluded):
            # 正缩放不影响指数竞争；无需整行残差拷贝或重新归一。噪声下界与 Torch Sampler 一致。
            value = p[token] / cute.arch.fmax(q[token], Float32(1e-10))
            if argmax_take_other(best, best_id, value, Int32(token)):
                best, best_id = value, Int32(token)
    score, index = block_argmax(best, best_id, scores, best_ids, tid)
    if tid == 0:
        pair = cute.make_tensor(pairs + (Int64(seq) * tiles + tile) * 2, (2,))
        pair[0], pair[1] = score.bitcast(Int32), index


@cute.jit
def _launch_rejection(
    probs: cute.Pointer, drafts: cute.Pointer, cu: cute.Pointer, uniforms: cute.Pointer, noise: cute.Pointer,
    counts: cute.Pointer, pairs: cute.Pointer, sequences: Int32, num_rows: Int32, vocab: Int32,
    stream: cuda.CUstream,
):
    tiles = cute.ceil_div(Int64(vocab), _REJECTION_TILE).to(Int32)
    _rejection(probs, drafts, cu, uniforms, noise, counts, pairs, sequences, num_rows, vocab, tiles).launch(
        grid=(tiles, sequences, 1), block=(ARGMAX_THREADS, 1, 1), stream=stream,
    )


def rejection_sample(
    probs: torch.Tensor,
    draft_ids: torch.Tensor,
    cu_rows: torch.Tensor,
    uniforms: torch.Tensor,
    exponential_noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回每序列接受的 draft 个数 (int32) 和 replacement/bonus token (int64)。

    probs 为有限、已归一的 FP32 [R,V]；draft_ids 与 uniforms 为 [R]，每序列末行是 bonus，
    其 draft/id 与 uniform 均不读。调用方保证 cu_rows 为严格递增 int32 [B+1]，覆盖 [0,R]，
    非 bonus 提案 ID 合法、制服随机数在 [0,1)，noise 为与其独立的 Exp(1) FP32 [B,V]。
    核不负责 RNG 或分布过滤；给定相同噪声可对照选中行上的原始 Torch 概率分布。
    """
    if probs.ndim != 2 or cu_rows.ndim != 1 or not probs.is_cuda:
        raise ValueError("需要 CUDA probs[R,V] 和 cu_rows[B+1]")
    rows, vocab = probs.shape
    sequences = cu_rows.numel() - 1
    if not (0 <= sequences <= min(rows, 65535) and rows < 2**31
            and (sequences > 0 or rows == 0) and 0 < vocab < INVALID_INDEX):
        raise ValueError("无效的行数、序列数或词表大小")
    specs = (
        (probs, (rows, vocab), torch.float32),
        (draft_ids, (rows,), torch.int32),
        (cu_rows, (sequences + 1,), torch.int32),
        (uniforms, (rows,), torch.float32),
        (exponential_noise, (sequences, vocab), torch.float32),
    )
    for tensor, shape, dtype in specs:
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != probs.device or not tensor.is_contiguous():
            raise ValueError("rejection sample 要求输入同设备且连续，shape/dtype 与契约匹配")
    accepted = torch.empty(sequences, device=probs.device, dtype=torch.int32)
    tiles = (vocab + _REJECTION_TILE - 1) // _REJECTION_TILE
    pairs = torch.empty((sequences, tiles, 2), device=probs.device, dtype=torch.int32)
    if sequences:
        launch(
            _launch_rejection, (probs, draft_ids, cu_rows, uniforms, exponential_noise, accepted, pairs),
            (Float32, Int32, Int32, Float32, Float32, Int32, Int32),
            (Int32(1), Int32(1), Int32(1)), sequences, rows, vocab,
        )
    return accepted, reduce_argmax_tiles(pairs)
