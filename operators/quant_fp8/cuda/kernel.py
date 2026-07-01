"""FP8 E4M3 原生 CUDA GEMM backend 的加载与 Python 接口。

这个 backend 用 CUDA 的 ``__nv_fp8_e4m3`` 解码 PyTorch 的
``torch.float8_e4m3fn`` payload，在同一 kernel 里完成 FP32 累加和逐行/逐通道
反量化。它是显式的 correctness/benchmark 对照，不参与 ``auto_probe``，因此
extension 不可用时会直接报错，绝不切换到 Triton 或 ``torch._scaled_mm``。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["fp8_gemm", "load_extension"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXTENSION_NAME = "nano_operators_quant_fp8_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。"""
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if not torch.cuda.is_available():
            raise RuntimeError("operators.quant_fp8.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            raise RuntimeError(
                "operators.quant_fp8.cuda requires native E4M3 tensor support on sm_89+; "
                f"current device is sm_{major}{minor}"
            )
        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_CSRC_DIR / "bindings.cpp"), str(_CSRC_DIR / "fp8_gemm.cu")],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
            ],
            verbose=verbose,
        )
        return _ext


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
