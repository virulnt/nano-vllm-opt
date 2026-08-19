"""原生 CUDA producer-fused FP8 量化 backend 的加载与包装。

导入不构建 extension；CUDA 不可用时显式报错，且不回退到其他实现。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension

__all__ = [
    "attention_gate_quantized_fp8",
    "fp8_quant_per_token",
    "load_extension",
    "qk_rmsnorm_rope",
    "rmsnorm_quantized_fp8",
    "silu_and_mul_quantized_fp8",
]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_quant_cuda"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.quant.cuda",
    sources=[
        _NATIVE_DIR / "per_token_quant.cu",
        _NATIVE_DIR / "producer_fp8.cu",
        _NATIVE_DIR / "qk_norm_rope.cu",
    ],
    include_dirs=[_NATIVE_DIR],
    extra_cuda_cflags=[
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        # qk_rmsnorm_rope 的 RoPE position 越界防护是 device assert，不能被 NDEBUG 删掉。
        "-UNDEBUG",
        # 不开 --use_fast_math：expf 换为 __expf 会改变 SiLU 输出及量化舍入。
    ],
)


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。"""
    return _EXTENSION.load(verbose)


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """量化已物化的 FP16/BF16 激活为 per-token 对称 FP8 E4M3。

    非有限输入中 +-Inf 饱和到 +-448，NaN 原样透传且不污染同行 scale。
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


def rmsnorm_quantized_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 RMSNorm、可选 residual add 与 per-token FP8 E4M3 A8。

    使用 E4M3 量化网格、NaN 保留与 Inf 饱和口径；
    `(normalized * weight)` 先舍回
    模型 dtype 再决定 absmax 这一顺序不可省。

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


def qk_rmsnorm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3.5 attention 的 Q/K 1-centered RMSNorm + 部分 RoPE，一次 launch 输出连续 BF16 Q/K。

    Args:
        query: ``[T, NQ, D]`` BF16，末维连续；允许 q_proj 输出 split gate 后带 stride 的 view。
        key: ``[T, NK, D]`` BF16，约束同 ``query``。
        q_weight / k_weight: ``[D]`` BF16，1-centered（实际乘 ``1 + w``）。
        cos_sin_cache: ``[max_pos, 1, rotary_dim]`` FP32，``RotaryEmbedding.cos_sin_cache``。
        positions: ``[T]`` int64 CUDA；越界由 device assert 拒绝。
        rotary_dim: 前 ``rotary_dim`` 维做 RoPE，其余原样输出。

    norm 结果先舍到 BF16 再旋转，旋转的乘法分别舍入、不收缩为 FMA，与 eager 的
    ``Qwen3_5RMSNorm`` + ``apply_rotary_emb`` 舍入点一致；平方和归约次序不同，norm 输出可差 1 个 BF16 ulp。
    """
    return tuple(load_extension().qk_rmsnorm_rope(
        query, key, q_weight, k_weight, cos_sin_cache, positions, int(rotary_dim), float(eps)))
