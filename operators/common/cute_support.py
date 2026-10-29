"""CuTe 算子共用的裸指针 JIT 发射与归约；GEMM 和采样复用 tile argmax。"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute
from cutlass.cute.runtime import make_ptr
from cutlass.utils import SmemAllocator

INVALID_INDEX = 0x7FFFFFFF
ARGMAX_WARPS = 8
ARGMAX_THREADS = ARGMAX_WARPS * 32


@cache
def _compile(device, entry, pointer_types, scalars):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("CuTe 算子必须在 CUDA graph capture 前按相同参数预热")
    ptrs = tuple(
        make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=dtype.width // 8)
        for dtype in pointer_types
    )
    return cute.compile(entry, *ptrs, *scalars, cuda.CUstream(0), options="--enable-tvm-ffi")


def launch(entry, tensors, pointer_types, scalars, *args):
    device = tensors[0].device
    with torch.cuda.device(device):
        compiled = _compile(device, entry, pointer_types, scalars)
        compiled(*(t.data_ptr() for t in tensors), *args, torch.cuda.current_stream(device).cuda_stream)


@cute.jit
def argmax_take_other(value, index, other, other_index):
    # 与 torch.argmax 一致：NaN 在普通值之前；多个 NaN 或相等值取第一个。
    value_nan = value != value  # noqa: PLR0124
    other_nan = other != other  # noqa: PLR0124
    return (
        (other_nan & ~value_nan)
        | (other > value)
        | (((value_nan & other_nan) | (other == value)) & (other_index < index))
    )


@cute.jit
def warp_argmax(value, index):
    for step in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_bfly(value, 16 >> step)
        other_index = cute.arch.shuffle_sync_bfly(index, 16 >> step)
        if argmax_take_other(value, index, other, other_index):
            value, index = other, other_index
    return value, index


@cute.jit
def warp_sum(value):
    for step in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_bfly(value, 16 >> step)
    return value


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
        if lane < ARGMAX_WARPS:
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
    scores = smem.allocate_tensor(Float32, cute.make_layout(ARGMAX_WARPS))
    ids = smem.allocate_tensor(Int32, cute.make_layout(ARGMAX_WARPS))
    best, best_id = Float32(float("-inf")), Int32(INVALID_INDEX)
    for tile in cutlass.range(tid, tiles, ARGMAX_THREADS):
        value, index = src[tile, 0].bitcast(Float32), src[tile, 1]
        if argmax_take_other(best, best_id, value, index):
            best, best_id = value, index
    _, best_id = block_argmax(best, best_id, scores, ids, tid)
    if tid == 0:
        out[row] = Int64(best_id)


@cute.jit
def launch_argmax_tiles(pairs: cute.Pointer, output: cute.Pointer, rows: Int32, tiles: Int32, stream: cuda.CUstream):
    _reduce_argmax_tiles(pairs, output, rows, tiles).launch(
        grid=(rows, 1, 1), block=(ARGMAX_THREADS, 1, 1), stream=stream,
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
        launch(launch_argmax_tiles, (pairs, output), (Int32, Int64), (Int32(1), Int32(1)), rows, tiles)
    return output
