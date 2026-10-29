"""SM120 Target Verify：全词表 BF16 TMA GEMM + tile argmax，不物化 logits。"""

from functools import cache

import torch

__all__ = ["MAX_VERIFY_ROWS", "bf16_verify_argmax"]

# 每个 CTA 覆盖全部有效行；M=17..32 也只读一遍该 vocab tile 的权重。
MAX_VERIFY_ROWS = 32
_TILES_N = (64, 128)


def validate_verify_weight(weight: torch.Tensor) -> None:
    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda or not weight.is_contiguous()
            or weight.data_ptr() % 16):
        raise ValueError("CuTe Verify Head 需要同设备连续、16 B 对齐的 CUDA BF16 权重")
    n, k = weight.shape
    if not (0 < n < 2**31 and n % 8 == 0 and 0 < k < 2**31 and k % 16 == 0):
        raise ValueError("CuTe Verify Head 要求 N、K 分别是 8 和 16 的正倍数")
    if torch.cuda.get_device_capability(weight.device) != (12, 0):
        raise ValueError("CuTe Verify Head 只支持 SM120")


@cache
def _compile(device, config, streaming_weights: bool):
    import cuda.bindings.driver as cuda
    from cutlass import BFloat16, Int32, Int64, cute
    from cutlass.cute.runtime import make_ptr

    from .sm120 import Bf16Head

    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CuTe BF16 Head 须在 CUDA graph capture 前预热")
        ptrs = [make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16) for t in (BFloat16, BFloat16, Int32, Int64)]
        return cute.compile(Bf16Head(config, streaming_weights), *ptrs, Int32(1), Int32(128), Int32(64),
                            cuda.CUstream(0), options="--enable-tvm-ffi")


def bf16_verify_argmax(hidden: torch.Tensor, weight: torch.Tensor, *, tile_n: int | None = None,
                       streaming_weights: bool | None = None) -> torch.Tensor:
    """输入均为 BF16；FP32 累加后按 BF16 舍入，等分时取最低 token id。"""
    validate_verify_weight(weight)
    if tile_n is not None and tile_n not in _TILES_N:
        raise ValueError(f"CuTe Verify Head 的 tile_n 必须是 {_TILES_N} 之一")
    n, k = weight.shape
    if (hidden.device != weight.device or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()
            or hidden.data_ptr() % 16 or hidden.ndim != 2 or hidden.size(1) != k
            or not 0 < hidden.size(0) <= MAX_VERIFY_ROWS):
        raise ValueError(f"CuTe Verify Head 需要同设备连续且对齐的 BF16 hidden [1..{MAX_VERIFY_ROWS}, K]")

    tuned = _use_5090_tma(weight.device, n, k)
    return _run_tma(hidden, weight, tuned, tile_n, streaming_weights)


def _use_5090_tma(device, n, k):
    return k == 4096 and n in (16384, 32768, 248320) and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"


def _run_tma(hidden, weight, tuned, tile_n=None, streaming_weights=None):
    rows, k = hidden.shape
    n = weight.size(0)
    device = hidden.device
    if tile_n is None:
        tile_n = 64 if tuned else 128
    if streaming_weights is None:
        streaming_weights = tuned
    if rows <= 16:
        config = (16, tile_n, 64, 4, 1, 4)
    elif tuned and n == 248320 and tile_n == 64:
        config = (32, 64, 128, 3, 2, 2)
    else:
        config = (32, tile_n, 64, 4, 2, 2)
    compiled = _compile(device, config, streaming_weights)
    pairs = torch.empty((rows, (n + tile_n - 1) // tile_n, 2), dtype=torch.int32, device=device)
    output = torch.empty(rows, dtype=torch.int64, device=device)
    with torch.cuda.device(device):
        compiled(hidden.data_ptr(), weight.data_ptr(), pairs.data_ptr(), output.data_ptr(), rows, n, k,
                 torch.cuda.current_stream(device).cuda_stream)
    return output
