"""RMSNorm 与 SiLU-and-mul 的 Triton producer-fused 路径直接产出动态 per-token FP8 E4M3。

输出按忽略 NaN 的 absmax 缩放，零行 scale 为 1.0；NaN 保留、FP8 E4M3 无法表示的最终 ±Inf 在写回前饱和到 ±448。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .kernel import _validate_fp_input, _validate_rmsnorm_weight

__all__ = ["rmsnorm_quantized_fp8", "silu_and_mul_quantized_fp8"]

# torch.finfo(torch.float8_e4m3fn).max，见 per_token_fp8.py 模块 docstring 的实测记录。
_FP8_MAX = 448.0
_FP8_MAX_TL = tl.constexpr(_FP8_MAX)


@triton.jit
def _rmsnorm_quant_fp8_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    residual_out_ptr,
    q_ptr,
    scale_ptr,
    k: tl.constexpr,
    eps: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_rm: tl.constexpr,
    stride_rom: tl.constexpr,
    stride_qm: tl.constexpr,
    weight_offset: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < k
    x = tl.load(x_ptr + row * stride_xm + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_RESIDUAL:
        residual = tl.load(
            residual_ptr + row * stride_rm + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        x += residual
        tl.store(residual_out_ptr + row * stride_rom + offsets, x, mask=mask)

    variance = tl.sum(x * x, axis=0) / k
    normalized = x * tl.extra.cuda.libdevice.rsqrt(variance + eps)
    # weight_offset：1-centered RMSNorm（Qwen3.5）的 (1 + w) 在 FP32 里算，与 CUDA 后端同口径。
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + weight_offset
    # 先舍回模型 dtype 再参与量化——这次舍入属于生产 opmath 契约。
    output = (normalized * weight).to(x_ptr.dtype.element_ty)
    output_f32 = output.to(tl.float32)

    # tl.max 天然忽略 NaN（等价 nanmax）、正确传播 Inf。
    absmax = tl.max(tl.abs(output_f32), axis=0)
    scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    tl.store(scale_ptr + row, scale)

    inv_scale = 1.0 / scale
    # scale 小到 FP32 倒数溢出成 inf 时（BF16 subnormal 行，absmax ~1e-38）：vals*inf 把
    # 小值放大到满幅，0*inf 产生的 NaN 又被 clamp 折成 -448。条件是逐行标量，分支对整个
    # program 一致，正常行不承担除法开销；口径与 CUDA 的 quant_ratio 一致。
    if inv_scale < float("inf"):
        scaled = output_f32 * inv_scale
    else:
        scaled = output_f32 / scale
    # ±Inf：inv_scale 可能已是 0，vals*0 会产生伪 NaN（IEEE inf*0=nan）；显式饱和到
    # ±448（FP8 E4M3 没有 inf 编码），不依赖乘法自然产生的值。
    scaled = tl.where(output_f32 == float("inf"), _FP8_MAX_TL, scaled)
    scaled = tl.where(output_f32 == float("-inf"), -_FP8_MAX_TL, scaled)
    # NaN 必须在 clamp 前绕开：tl.clamp(nan, lo, hi) 会把 NaN 错误折成下界 lo。
    is_nan = output_f32 != output_f32
    clamped = tl.clamp(scaled, -_FP8_MAX_TL, _FP8_MAX_TL)
    q = tl.where(is_nan, output_f32, clamped)
    tl.store(
        q_ptr + row * stride_qm + offsets,
        q.to(tl.float8e4nv),
        mask=mask,
    )


@triton.jit
def _silu_and_mul_quant_fp8_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_qm: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < k
    row_ptr = x_ptr + row * stride_xm
    gate = tl.load(row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(row_ptr + k + offsets, mask=mask, other=0.0)
    up_f32 = up.to(tl.float32)
    output = (
        gate / (1.0 + tl.extra.cuda.libdevice.exp(-gate)) * up_f32
    ).to(x_ptr.dtype.element_ty)
    output_f32 = output.to(tl.float32)

    absmax = tl.max(tl.abs(output_f32), axis=0)
    scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    tl.store(scale_ptr + row, scale)

    inv_scale = 1.0 / scale
    # scale 小到 FP32 倒数溢出成 inf 时（BF16 subnormal 行，absmax ~1e-38）：vals*inf 把
    # 小值放大到满幅，0*inf 产生的 NaN 又被 clamp 折成 -448。条件是逐行标量，分支对整个
    # program 一致，正常行不承担除法开销；口径与 CUDA 的 quant_ratio 一致。
    if inv_scale < float("inf"):
        scaled = output_f32 * inv_scale
    else:
        scaled = output_f32 / scale
    scaled = tl.where(output_f32 == float("inf"), _FP8_MAX_TL, scaled)
    scaled = tl.where(output_f32 == float("-inf"), -_FP8_MAX_TL, scaled)
    is_nan = output_f32 != output_f32
    clamped = tl.clamp(scaled, -_FP8_MAX_TL, _FP8_MAX_TL)
    q = tl.where(is_nan, output_f32, clamped)
    tl.store(
        q_ptr + row * stride_qm + offsets,
        q.to(tl.float8e4nv),
        mask=mask,
    )


def rmsnorm_quantized_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[
    torch.Tensor, torch.Tensor, torch.Tensor
]:
    """融合 RMSNorm、可选 residual add 与 per-token FP8 E4M3 A8；``weight_offset`` 见 CUDA 后端。"""
    _validate_fp_input(x, "x")
    k = x.shape[-1]
    _validate_rmsnorm_weight(weight, x, k)
    if residual is not None and (
        residual.device != x.device
        or residual.dtype != x.dtype
        or residual.shape != x.shape
        or residual.stride(-1) != 1
    ):
        raise ValueError("residual 必须与 x 的 device/dtype/shape 一致且最后一维连续")

    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    q = torch.empty_like(x_2d, dtype=torch.float8_e4m3fn)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)
    residual_out = torch.empty_like(x_2d) if residual is not None else None
    if m:
        block_k = triton.next_power_of_2(k)
        residual_2d = residual.reshape(-1, k) if residual is not None else x_2d
        _rmsnorm_quant_fp8_kernel[(m,)](
            x_2d,
            weight,
            residual_2d,
            residual_out if residual_out is not None else x_2d,
            q,
            scale,
            k=k,
            eps=eps,
            stride_xm=x_2d.stride(0),
            stride_rm=residual_2d.stride(0),
            stride_rom=(
                residual_out.stride(0) if residual_out is not None else x_2d.stride(0)
            ),
            stride_qm=q.stride(0),
            weight_offset=float(weight_offset),
            HAS_RESIDUAL=residual is not None,
            BLOCK_K=block_k,
            num_warps=8,
        )
    q = q.reshape(x.shape)
    scale = scale.reshape(x.shape[:-1])
    if residual_out is None:
        return q, scale
    return q, scale, residual_out.reshape(x.shape)


def silu_and_mul_quantized_fp8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 SiluAndMul 与 per-token FP8 E4M3 A8，不写 FP 激活中间张量。"""
    _validate_fp_input(x, "x")
    if x.shape[-1] % 2:
        raise ValueError("SiluAndMul 输入最后一维必须是偶数")
    k = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * k)
    m = x_2d.shape[0]
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)
    if m:
        _silu_and_mul_quant_fp8_kernel[(m,)](
            x_2d,
            q,
            scale,
            k=k,
            stride_xm=x_2d.stride(0),
            stride_qm=q.stride(0),
            BLOCK_K=triton.next_power_of_2(k),
            num_warps=8,
        )
    return q.reshape(*x.shape[:-1], k), scale.reshape(x.shape[:-1])
