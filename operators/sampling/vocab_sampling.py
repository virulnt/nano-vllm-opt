"""CuTe 词表采样：宽词表 Top-K。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute

from operators.common.cute_support import launch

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
