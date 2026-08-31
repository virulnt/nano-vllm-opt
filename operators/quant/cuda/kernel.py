"""原生 CUDA producer-fused INT8/FP8 量化 backend 的加载与包装。

导入不构建 extension；CUDA 不可用时显式报错，且不回退到 Triton。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = [
    "attention_gate_quantized",
    "attention_gate_quantized_fp8",
    "fp8_quant_per_token",
    "load_extension",
    "quant_per_token",
    "rmsnorm_quantized",
    "rmsnorm_quantized_fp8",
    "silu_and_mul_quantized",
    "silu_and_mul_quantized_fp8",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_quant_cuda"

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
            raise RuntimeError("operators.quant.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"

        _ext = load(
            name=_EXTENSION_NAME,
            sources=[
                str(_NATIVE_DIR / "quant_per_token.cu"),
                str(_NATIVE_DIR / "quant_per_token_fp8.cu"),
                str(_NATIVE_DIR / "producer_fp8.cu"),
                str(_NATIVE_DIR / "attention_gate_quant.cu"),
                str(_NATIVE_DIR / "attention_gate_quant_int8.cu"),
                str(_NATIVE_DIR / "rmsnorm_quant.cu"),
                str(_NATIVE_DIR / "silu_mul_quant.cu"),
            ],
            extra_include_paths=[str(_NATIVE_DIR)],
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


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """量化已物化的 FP16/BF16 激活为 per-token 对称 FP8 E4M3。

    非有限输入的口径与 Triton backend 一致：+-Inf 饱和到 +-448，NaN 原样透传且不
    污染同行 scale。完整依据见 `operators/quant/triton/per_token_fp8.py`。
    """
    return tuple(load_extension().fp8_quant_per_token(x))


def attention_gate_quantized_fp8(
    x: torch.Tensor, gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 Attention sigmoid gate、乘法与 token-wide FP8 量化。

    Args:
        x: ``[M,H,D]`` FP16/BF16 CUDA readout，末维连续。
        gate: 与 x 同 shape/dtype/device，允许 Q/G split 后带 head/token stride 的 view。

    Returns:
        连续 ``[M,H,D]`` float8_e4m3fn payload 与 ``[M]`` FP32 scale；不修改输入。
        sigmoid 和乘法分别舍回 model dtype，再量化，与 eager 模型一致。

    Raises:
        RuntimeError: dtype/layout/device 或 shared-memory 容量不满足 native 契约。
    """
    return tuple(load_extension().attention_gate_quantized_fp8(x, gate))


def attention_gate_quantized(
    x: torch.Tensor, gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 Attention sigmoid gate、乘法与 token-wide 对称 INT8 量化。

    Args:
        x: ``[M,H,D]`` FP16/BF16 CUDA readout，末维连续。
        gate: 与 x 同 shape/dtype/device，允许 Q/G split 后带 head/token stride 的 view。

    Returns:
        连续 ``[M,H,D]`` int8 payload 与 ``[M]`` FP32 scale；不修改输入。
        sigmoid 和乘法分别舍回 model dtype，再量化，与 eager 模型一致。

    Raises:
        RuntimeError: dtype/layout/device 或 shared-memory 容量不满足 native 契约。
    """
    return tuple(load_extension().attention_gate_quantized(x, gate))


def rmsnorm_quantized(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 RMSNorm、可选 residual add 与 per-token A8。

    Args:
        x: ``[..., K]`` FP16/BF16 CUDA tensor，最后一维连续。
        weight: ``[K]``，与 ``x`` 同 dtype/device。
        eps: RMSNorm 方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add 并额外返回相加结果。
        weight_offset: 在 FP32 里加到每个 weight 上；Qwen3.5 的 1-centered RMSNorm 传 1.0。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` int8 与 ``x`` 同形；``scale`` float32，形状为 ``x.shape[:-1]``。
    """
    out = load_extension().rmsnorm_quantized(x, weight, float(eps), residual, float(weight_offset))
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


def rmsnorm_quantized_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 RMSNorm、可选 residual add 与 per-token FP8 E4M3 A8。

    与 `rmsnorm_quantized` 的唯一差异是量化网格与非有限值口径（见
    `operators/quant/triton/per_token_fp8.py`）；`(normalized * weight)` 先舍回
    模型 dtype 再决定 absmax 这一顺序两者相同，不可省。

    Args:
        x: ``[..., K]`` FP16/BF16 CUDA tensor，最后一维连续。
        weight: ``[K]``，与 ``x`` 同 dtype/device。
        eps: RMSNorm 方差 epsilon。
        residual: 与 ``x`` 同形；给出时先做 residual add 并额外返回相加结果。
        weight_offset: 在 FP32 里加到每个 weight 上；Qwen3.5 的 1-centered RMSNorm 传 1.0。

    Returns:
        ``(q, scale)``，或给了 ``residual`` 时的 ``(q, scale, residual_out)``。
        ``q`` 为 ``float8_e4m3fn`` 与 ``x`` 同形；``scale`` float32，形状 ``x.shape[:-1]``。
    """
    return tuple(load_extension().rmsnorm_quantized_fp8(x, weight, float(eps), residual, float(weight_offset)))


def silu_and_mul_quantized_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 SiLU-and-Mul 与 per-token FP8 E4M3 A8，不物化 FP 激活。

    Args:
        x: ``[..., 2K]`` FP16/BF16 CUDA tensor，最后一维连续。

    Returns:
        ``(q, scale)``：``q`` 为 ``[..., K]`` ``float8_e4m3fn``，``scale`` float32、
        形状 ``x.shape[:-1]``。
    """
    return tuple(load_extension().silu_and_mul_quantized_fp8(x))
