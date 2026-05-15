"""native CUDA producer-fused quantization backend 的加载与包装。

与 `operators.mini_flash_attention.cuda` 同一套约束：import 不编译、缺 CUDA 显式报错、不静默
fallback 到 Triton。区别是这里不依赖 CUTLASS，只用 CUDA runtime 与 ATen，所以构建快得多。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = [
    "quant_per_token",
    "rmsnorm_quantized",
    "silu_and_mul_quantized",
    "load_extension",
]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXTENSION_NAME = "nano_operators_fused_quant_cuda"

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
            raise RuntimeError("operators.fused_quant.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"

        _ext = load(
            name=_EXTENSION_NAME,
            sources=[
                str(_CSRC_DIR / "bindings.cpp"),
                str(_CSRC_DIR / "quant_per_token.cu"),
                str(_CSRC_DIR / "rmsnorm_quant.cu"),
                str(_CSRC_DIR / "silu_mul_quant.cu"),
            ],
            extra_include_paths=[str(_CSRC_DIR)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                # 刻意不开 --use_fast_math：它会把 expf 换成 __expf，SiLU 的精度随之下降，
                # 而这个 backend 的存在意义就是和 Triton / PyTorch 逐位对齐地比较量化结果。
            ],
            verbose=verbose,
        )
        return _ext


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """量化已物化的 FP16/BF16 激活为 per-token 对称 INT8。"""
    return tuple(load_extension().quant_per_token(x))


def rmsnorm_quantized(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 RMSNorm、可选 residual add 与 per-token A8。

    Args:
        x: ``[..., K]`` FP16/BF16 CUDA tensor，最后一维连续。
        weight: ``[K]``，与 ``x`` 同 dtype/device。
        eps: RMSNorm 方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add 并额外返回相加结果。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` int8 与 ``x`` 同形；``scale`` float32，形状为 ``x.shape[:-1]``。
    """
    out = load_extension().rmsnorm_quantized(x, weight, float(eps), residual)
    return tuple(out)


def silu_and_mul_quantized(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 SiLU-and-Mul 与 per-token A8，不物化 FP 激活。

    Args:
        x: ``[..., 2K]`` FP16/BF16 CUDA tensor，最后一维连续。

    Returns:
        ``(q, scale)``：``q`` 为 ``[..., K]`` int8，``scale`` 为 ``x.shape[:-1]`` float32。
    """
    out = load_extension().silu_and_mul_quantized(x)
    return tuple(out)
