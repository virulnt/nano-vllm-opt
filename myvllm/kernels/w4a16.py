"""W4A16 kernel 后端选择。"""

import torch

from myvllm.kernels.triton_w4a16 import w4a16_gemm as triton_w4a16_gemm

_BACKEND = "marlin"


def set_w4a16_backend(backend: str) -> None:
    global _BACKEND
    if backend not in ("triton", "marlin"):
        raise ValueError(f"未知 W4A16 后端：{backend}")
    _BACKEND = backend


def w4a16_gemm(
    x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int
) -> torch.Tensor:
    if _BACKEND == "triton":
        return triton_w4a16_gemm(x, qweight, scales, group_size)
    from myvllm.kernels.marlin_gemm import marlin_gemm

    return marlin_gemm(x, qweight, scales, group_size)
