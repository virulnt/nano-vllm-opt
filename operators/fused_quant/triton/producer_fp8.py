"""producer fusion 的 FP8 版本：RMSNorm / SiluAndMul 直接产出动态 per-token FP8 E4M3。

结构与 `kernel.py` 的 INT8 版本逐条对齐：单 block 整行加载（不做两遍分块归约）、
第二遍（这里退化为单遍）乘 scale 倒数而非除法、全零行 scale 取 1.0。量化网格与
边界策略换成 `per_token_fp8.py` 已经用真实 GPU 探针钉死的那一套（448 上限无 inf
编码、cast 本身不自动饱和、`tl.clamp` 对 NaN 会错误折成下界、`tl.max` 天然忽略
NaN 但正确传播 Inf），不重新推导，直接复用同一策略。

与 `per_token_fp8.py` 的一处有意差异：这里不做两遍分块归约，沿用 INT8 融合核
既有的单 block 整行加载（`BLOCK_K = triton.next_power_of_2(k)`）——RMSNorm/SiLU
融合路径已经用这个结构量产 INT8 W8A8，Commit 5 只把量化目标从 INT8 网格换成
FP8 网格，不改变这个已验证的执行结构。

**RMSNorm 与 SiLU 两个融合核在 NaN/Inf 传播上并不对称，用真实 GPU 探针钉死**（不是
从 `per_token_fp8.py` 的结论照搬）：

* SiLU 是逐元素运算，与 `per_token_fp8.py` 的隔离策略完全一致：单个 NaN/Inf 只污染
  它自己那个输出位置，同行其它元素与 scale 不受影响（Inf 正确饱和到 ±448）。
* RMSNorm 的 ``variance`` 是**求和归约**而不是 max 归约：raw 输入里单个 NaN 会让
  ``variance`` 整体变成 NaN，进而通过 ``normalized = x * rsqrt(variance)`` 让**整行**
  输出都变成 NaN（实测：256 个元素全部 NaN，而非只污染那一个位置）；单个 Inf 会让
  ``variance=Inf``、``rsqrt(inf)=0``，于是该行大多数元素退化成带符号的 ``0``（``0*x``），
  Inf 元素自己因 ``inf*0=nan``（IEEE 语义）反而变成 NaN——不会触发本文件下面那条
  "Inf 饱和到 ±448" 的分支，因为它在乘以 ``rsqrt`` 之前就已经不是字面 Inf 了。
  也就是说，本文件的 Inf 饱和分支对"raw 输入含 Inf"这条路径是死代码；它真正生效的
  场景是 ``(normalized * weight).to(x_ptr.dtype.element_ty)`` 在窄 dtype（如 FP16，
  上限 65504）下发生**转换溢出**产生的字面 Inf——这时 ``variance`` 本身仍是有限值，
  Inf 只出现在乘完 weight 之后的单个位置，走的正是下面这条分支（已用
  ``weight=60000`` 量级的 FP16 探针复现：该位置正确饱和到 448，不产生 NaN）。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .kernel import _validate_fp_input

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
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # 先舍回模型 dtype 再参与量化——这次舍入属于生产 opmath 契约，与 INT8 版一致。
    output = (normalized * weight).to(x_ptr.dtype.element_ty)
    output_f32 = output.to(tl.float32)

    # tl.max 天然忽略 NaN（等价 nanmax）、正确传播 Inf，策略与 per_token_fp8.py 一致。
    absmax = tl.max(tl.abs(output_f32), axis=0)
    scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    tl.store(scale_ptr + row, scale)

    inv_scale = 1.0 / scale
    scaled = output_f32 * inv_scale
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
    scaled = output_f32 * inv_scale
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
) -> tuple[torch.Tensor, torch.Tensor] | tuple[
    torch.Tensor, torch.Tensor, torch.Tensor
]:
    """融合 RMSNorm、可选 residual add 与 per-token FP8 E4M3 A8。"""
    _validate_fp_input(x, "x")
    k = x.shape[-1]
    if (
        weight.device != x.device
        or weight.dtype != x.dtype
        or tuple(weight.shape) != (k,)
    ):
        raise ValueError("RMSNorm weight 必须与 x 同 device/dtype 且 shape=[K]")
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
