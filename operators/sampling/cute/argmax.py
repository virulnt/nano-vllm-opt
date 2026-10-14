"""将 tile 局部最大值归约为每行一个 int64 索引，不读取原始 logits。"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute
from cutlass.utils import SmemAllocator

from operators.common.cute.ffi import launch
from operators.common.cute.reduction import INVALID_INDEX, argmax_take_other, warp_argmax

_WARPS = 8
_THREADS = _WARPS * 32


@cute.jit
def block_argmax(value, index, scores, ids, tid):
    lane, warp = tid % 32, tid // 32
    value, index = warp_argmax(value, index)
    if lane == 0:
        scores[warp] = value
        ids[warp] = index
    cute.arch.sync_threads()
    if warp == 0:
        value, index = Float32(float("-inf")), Int32(INVALID_INDEX)
        if lane < _WARPS:
            value, index = scores[lane], ids[lane]
        value, index = warp_argmax(value, index)
    return value, index


@cute.kernel
def _reduce_argmax_tiles(pairs: cute.Pointer, output: cute.Pointer, rows: Int32, tiles: Int32):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    src = cute.make_tensor(pairs + Int64(row) * tiles * 2, cute.make_layout((tiles, 2), stride=(2, 1)))
    out = cute.make_tensor(output, (rows,))
    smem = SmemAllocator()
    scores = smem.allocate_tensor(Float32, cute.make_layout(_WARPS))
    ids = smem.allocate_tensor(Int32, cute.make_layout(_WARPS))
    best, best_id = Float32(float("-inf")), Int32(INVALID_INDEX)
    for tile in cutlass.range(tid, tiles, _THREADS):
        value, index = src[tile, 0].bitcast(Float32), src[tile, 1]
        if argmax_take_other(best, best_id, value, index):
            best, best_id = value, index
    _, best_id = block_argmax(best, best_id, scores, ids, tid)
    if tid == 0:
        out[row] = Int64(best_id)


@cute.jit
def _launch_argmax_tiles(pairs: cute.Pointer, output: cute.Pointer, rows: Int32, tiles: Int32, stream: cuda.CUstream):
    _reduce_argmax_tiles(pairs, output, rows, tiles).launch(
        grid=(rows, 1, 1), block=(_THREADS, 1, 1), stream=stream,
    )


def reduce_argmax_tiles(pairs: torch.Tensor) -> torch.Tensor:
    """归约连续 int32 [M, tiles, 2]：FP32 score 的原始位和 int32 逻辑列号；等分取最小列号。"""
    if (not pairs.is_cuda or pairs.dtype != torch.int32 or pairs.ndim != 3
            or pairs.shape[2] != 2 or not pairs.is_contiguous()):
        raise ValueError("pairs 必须是 CUDA 连续 int32 [M,tiles,2]")
    rows, tiles, _ = pairs.shape
    if rows >= 2**31 or not 0 < tiles < 2**31:
        raise ValueError("rows 和 tiles 必须落在 int32 范围内，且 tiles > 0")
    output = torch.empty(rows, device=pairs.device, dtype=torch.int64)
    if rows:
        launch(_launch_argmax_tiles, (pairs, output), (Int32, Int64), (Int32(1), Int32(1)), rows, tiles)
    return output
