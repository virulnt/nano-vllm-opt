"""FP8 E4M3 原生 CUDA GEMM backend 的加载与 Python 接口，以 ``__nv_fp8_e4m3`` 解码 payload 并在 kernel 内完成 FP32 累加及逐行/逐通道反量化。

Extension 或 CUDA FP8 支持不可用时显式报错，绝不回退到 Triton 或 ``torch._scaled_mm``。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension

__all__ = ["fp8_gemm", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_gemm_fp8_cuda"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.gemm.fp8.cuda",
    sources=[_NATIVE_DIR / "fp8_gemm.cu"],
    min_capability=(8, 9),
    capability_reason="requires native E4M3 tensor support on sm_89+",
)


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。"""
    return _EXTENSION.load(verbose)


def fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """计算 ``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]``、K 维连续的 CUDA ``float8_e4m3fn`` 激活。
        b: ``[N, K]``、K 维连续的 CUDA ``float8_e4m3fn`` 权重。
        a_scale: ``[M]`` CUDA FP32 per-token 缩放因子。
        b_scale: ``[N]`` CUDA FP32 per-output-channel 缩放因子。
        out_dtype: 输出类型，只能是 ``torch.float16`` 或 ``torch.bfloat16``。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` CUDA tensor。

    Raises:
        RuntimeError: CUDA 不可用或设备低于 sm_89。
        RuntimeError: 输入 device、dtype、shape 或 stride 不满足 ABI。
    """
    return load_extension().fp8_gemm(a, b, a_scale, b_scale, out_dtype)
