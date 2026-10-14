"""宽词表小 top-k：按分数和词表 ID 打包键，分块选候选后只合并候选。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute

from operators.common.cute.ffi import launch

_TILE = 4096
_THREADS = 128


@cute.kernel
def _encode_top_k(scores: cute.Pointer, keys: cute.Pointer, vocab: Int32, padded: Int32):
    block, row, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    src = cute.make_tensor(scores + Int64(row) * vocab, (vocab,))
    dst = cute.make_tensor(keys + Int64(row) * padded, (padded,))
    for i in cutlass.range_constexpr(4):
        col = block * (4 * _THREADS) + tid + i * _THREADS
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
        dst[col] = key


@cute.jit
def _launch_encode(scores: cute.Pointer, keys: cute.Pointer, rows: Int32, vocab: Int32, padded: Int32,
                   stream: cuda.CUstream):
    _encode_top_k(scores, keys, vocab, padded).launch(
        grid=(padded // (4 * _THREADS), rows, 1), block=(_THREADS, 1, 1), stream=stream,
    )


def top_k_indices(scores: torch.Tensor, k: int) -> torch.Tensor:
    """连续 FP32 [R, V]；返回按分数降序、同分按 ID 升序的 int64 [R, K]。"""
    if scores.ndim != 2 or scores.dtype != torch.float32 or not scores.is_cuda or not scores.is_contiguous():
        raise ValueError("CuTe Top-K 要求连续 CUDA FP32 scores[R,V]")
    rows, vocab = scores.shape
    padded = ((vocab + _TILE - 1) // _TILE) * _TILE
    if not (0 < rows <= 65535 and 0 < k <= min(vocab, 64) and padded < 2**31):
        raise ValueError("CuTe Top-K 只支持非空宽词表和 1..64 个候选")
    keys = torch.empty((rows, padded // _TILE, _TILE), device=scores.device, dtype=torch.int64)
    launch(_launch_encode, (scores, keys), (Float32, Int64), (Int32(1),) * 3, rows, vocab, padded)
    # 全局 top-k 必在各块的 top-k 并集。键唯一，集合不受 torch.topk 并列选择影响。
    candidates = keys.topk(k, dim=-1, sorted=False).values.flatten(1)
    best = candidates.topk(k, dim=-1).values
    return 0xFFFFFFFF - (best & 0xFFFFFFFF)
