"""producer fusion：RMSNorm / SiluAndMul 直接产生动态 per-token INT8 或 FP8 E4M3。

INT8 与 FP8 共用 producer 主体与 absmax/scale/reciprocal 口径，只有量化尾段由 ``QUANT_FP8``
constexpr 选择，两者各自编译，互不作为对方的 fallback：

- INT8：round-half-to-even 后限制到 [-127, 127]。
- FP8：scale 忽略 NaN；NaN 保留、±Inf 饱和到 ±448，其余值 cast 前限制到 [-448, 448]。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_SYM_MAX = 127.0
_SYM_MAX_TL = tl.constexpr(_SYM_MAX)
# torch.finfo(torch.float8_e4m3fn).max，与 per_token.py 的 _FP8_MAX 同值。
_FP8_MAX = 448.0
_FP8_MAX_TL = tl.constexpr(_FP8_MAX)


@triton.jit
def _store_quantized_row(output_f32, q_ptrs, scale_ptr, row, mask, QUANT_FP8: tl.constexpr):
    """把一行已舍回模型 dtype 的 FP32 输出量化写入 ``q_ptrs``，并写该行 scale。"""
    # tl.max 天然忽略 NaN（等价 nanmax）、正确传播 Inf；全零行 scale 取 1.0。
    absmax = tl.max(tl.abs(output_f32), axis=0)
    if QUANT_FP8:
        scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    else:
        scale = tl.where(absmax == 0.0, 1.0, absmax / _SYM_MAX_TL)
    tl.store(scale_ptr + row, scale)

    inv_scale = 1.0 / scale
    # scale 小到 FP32 倒数溢出成 inf 时（BF16 subnormal 行，absmax ~1e-38）：vals*inf 把
    # 小值放大到满幅，0*inf 产生的 NaN 又被 clamp 折成下界。条件是逐行标量，分支对整个
    # program 一致，正常行不承担除法开销；口径与 CUDA 的 quant_ratio 一致。
    if inv_scale < float("inf"):
        ratio = output_f32 * inv_scale
    else:
        ratio = output_f32 / scale

    if QUANT_FP8:
        # ±Inf：inv_scale 可能已是 0，vals*0 会产生伪 NaN（IEEE inf*0=nan）；显式饱和到
        # ±448（FP8 E4M3 没有 inf 编码），不依赖乘法自然产生的值。
        ratio = tl.where(output_f32 == float("inf"), _FP8_MAX_TL, ratio)
        ratio = tl.where(output_f32 == float("-inf"), -_FP8_MAX_TL, ratio)
        # NaN 必须在 clamp 前绕开：tl.clamp(nan, lo, hi) 会把 NaN 错误折成下界 lo。
        is_nan = output_f32 != output_f32
        clamped = tl.clamp(ratio, -_FP8_MAX_TL, _FP8_MAX_TL)
        q = tl.where(is_nan, output_f32, clamped)
        tl.store(q_ptrs, q.to(tl.float8e4nv), mask=mask)
    else:
        quantized = tl.extra.cuda.libdevice.rint(ratio)
        quantized = tl.clamp(quantized, -_SYM_MAX_TL, _SYM_MAX_TL)
        tl.store(q_ptrs, quantized.to(tl.int8), mask=mask)


@triton.jit
def _rmsnorm_quant_kernel(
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
    QUANT_FP8: tl.constexpr,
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
    # torch.compile 会把 `to(orig_dtype).mul_(weight)` 融为 FP32 opmath，只在最终
    # store 时回到 BF16/FP16；这里遵循实际引擎路径，而不是禁用 compile 的 eager 细节。
    # weight_offset：1-centered RMSNorm（Qwen3.5）的 (1 + w) 在 FP32 里算，与 CUDA 后端同口径。
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + weight_offset
    # 先舍回模型 dtype 再参与量化——这次舍入属于生产 opmath 契约。
    output = (normalized * weight).to(x_ptr.dtype.element_ty)
    _store_quantized_row(
        output.to(tl.float32), q_ptr + row * stride_qm + offsets, scale_ptr, row, mask, QUANT_FP8
    )


@triton.jit
def _silu_and_mul_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_qm: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < k
    row_ptr = x_ptr + row * stride_xm
    gate = tl.load(row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(row_ptr + k + offsets, mask=mask, other=0.0)
    # `SiluAndMul.forward` 由 torch.compile 融成单 kernel：SiLU 与 mul 使用 FP32 opmath，
    # 只在最终输出处回到输入 dtype，不能人为插入一次 BF16/FP16 中间舍入。
    up_f32 = up.to(tl.float32)
    output = (
        gate / (1.0 + tl.extra.cuda.libdevice.exp(-gate)) * up_f32
    ).to(x_ptr.dtype.element_ty)
    _store_quantized_row(
        output.to(tl.float32), q_ptr + row * stride_qm + offsets, scale_ptr, row, mask, QUANT_FP8
    )


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    residual_out_ptr,
    out_ptr,
    k: tl.constexpr,
    eps: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_rm: tl.constexpr,
    stride_rom: tl.constexpr,
    stride_om: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < k
    x = tl.load(x_ptr + row * stride_xm + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        residual = tl.load(residual_ptr + row * stride_rm + offsets, mask=mask, other=0.0).to(tl.float32)
        x += residual
        tl.store(residual_out_ptr + row * stride_rom + offsets, x, mask=mask)
    variance = tl.sum(x * x, axis=0) / k
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out = (x * tl.extra.cuda.libdevice.rsqrt(variance + eps) * weight).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_om + offsets, out, mask=mask)


@triton.jit
def _silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    k: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_om: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < k
    row_ptr = x_ptr + row * stride_xm
    gate = tl.load(row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(row_ptr + k + offsets, mask=mask, other=0.0).to(tl.float32)
    out = (gate / (1.0 + tl.extra.cuda.libdevice.exp(-gate)) * up).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_om + offsets, out, mask=mask)


def _validate_rmsnorm_weight(weight: torch.Tensor, x: torch.Tensor, k: int) -> None:
    """校验 RMSNorm weight 与 ``x`` 同 device/dtype、shape=[K] 且连续。

    kernel 按元素序读 ``weight_ptr + offsets``（不传 weight stride），非连续视图会静默
    读到相邻元素，输出错得没有任何运行期迹象；这里拒绝而不是支持任意 stride。
    """
    if (
        weight.device != x.device
        or weight.dtype != x.dtype
        or tuple(weight.shape) != (k,)
        or weight.stride(0) != 1
    ):
        raise ValueError("RMSNorm weight 必须与 x 同 device/dtype、shape=[K] 且连续")


def _validate_fp_input(x: torch.Tensor, name: str) -> None:
    if not x.is_cuda:
        raise ValueError(f"{name} 必须位于 CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"{name} 只支持 FP16/BF16，实际为 {x.dtype}")
    if x.ndim < 2 or x.stride(-1) != 1:
        raise ValueError(f"{name} 必须至少二维且最后一维连续")


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Standalone optimized RMSNorm for the fair two-kernel fusion baseline."""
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
    out = torch.empty_like(x_2d)
    residual_out = torch.empty_like(x_2d) if residual is not None else None
    if m:
        residual_2d = residual.reshape(-1, k) if residual is not None else x_2d
        _rmsnorm_kernel[(m,)](
            x_2d, weight, residual_2d,
            residual_out if residual_out is not None else x_2d, out,
            k=k, eps=eps,
            stride_xm=x_2d.stride(0), stride_rm=residual_2d.stride(0),
            stride_rom=residual_out.stride(0) if residual_out is not None else x_2d.stride(0),
            stride_om=out.stride(0), HAS_RESIDUAL=residual is not None,
            BLOCK_K=triton.next_power_of_2(k), num_warps=8,
        )
    out = out.reshape(x.shape)
    return (out, residual_out.reshape(x.shape)) if residual_out is not None else out


def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """Standalone optimized SiLU-and-Mul for the fair two-kernel baseline."""
    _validate_fp_input(x, "x")
    if x.shape[-1] % 2:
        raise ValueError("SiluAndMul 输入最后一维必须是偶数")
    k = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * k)
    out = torch.empty((x_2d.shape[0], k), dtype=x.dtype, device=x.device)
    if x_2d.shape[0]:
        _silu_and_mul_kernel[(x_2d.shape[0],)](
            x_2d, out, k=k, stride_xm=x_2d.stride(0), stride_om=out.stride(0),
            BLOCK_K=triton.next_power_of_2(k), num_warps=8,
        )
    return out.reshape(*x.shape[:-1], k)


def _rmsnorm_quantized(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None,
    weight_offset: float,
    payload_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """INT8/FP8 RMSNorm 量化入口共用的校验、展平与 launch；``payload_dtype`` 决定量化尾段。"""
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

    x_2d = x.reshape(-1, k)                                                   # (M, K)
    m = x_2d.shape[0]
    q = torch.empty_like(x_2d, dtype=payload_dtype)                           # (M, K)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)              # (M,)
    residual_out = torch.empty_like(x_2d) if residual is not None else None   # (M, K)
    if m:
        block_k = triton.next_power_of_2(k)
        residual_2d = residual.reshape(-1, k) if residual is not None else x_2d
        _rmsnorm_quant_kernel[(m,)](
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
            QUANT_FP8=payload_dtype == torch.float8_e4m3fn,
            BLOCK_K=block_k,
            num_warps=8,
        )
    q = q.reshape(x.shape)
    scale = scale.reshape(x.shape[:-1])
    if residual_out is None:
        return q, scale
    return q, scale, residual_out.reshape(x.shape)


def _silu_and_mul_quantized(x: torch.Tensor, payload_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """INT8/FP8 SiluAndMul 量化入口共用的校验、展平与 launch；``payload_dtype`` 决定量化尾段。"""
    _validate_fp_input(x, "x")
    if x.shape[-1] % 2:
        raise ValueError("SiluAndMul 输入最后一维必须是偶数")
    k = x.shape[-1] // 2
    x_2d = x.reshape(-1, 2 * k)                                               # (M, 2K)
    m = x_2d.shape[0]
    q = torch.empty((m, k), device=x.device, dtype=payload_dtype)             # (M, K)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)              # (M,)
    if m:
        _silu_and_mul_quant_kernel[(m,)](
            x_2d,
            q,
            scale,
            k=k,
            stride_xm=x_2d.stride(0),
            stride_qm=q.stride(0),
            QUANT_FP8=payload_dtype == torch.float8_e4m3fn,
            BLOCK_K=triton.next_power_of_2(k),
            num_warps=8,
        )
    return q.reshape(*x.shape[:-1], k), scale.reshape(x.shape[:-1])


def rmsnorm_quantized(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 RMSNorm、可选 residual add 与 per-token INT8 A8；``weight_offset`` 见 CUDA 后端。"""
    return _rmsnorm_quantized(x, weight, eps, residual, weight_offset, torch.int8)


def rmsnorm_quantized_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 RMSNorm、可选 residual add 与 per-token FP8 E4M3 A8；``weight_offset`` 见 CUDA 后端。"""
    return _rmsnorm_quantized(x, weight, eps, residual, weight_offset, torch.float8_e4m3fn)


def silu_and_mul_quantized(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 SiluAndMul 与 per-token INT8 A8，不写 FP 激活中间张量。"""
    return _silu_and_mul_quantized(x, torch.int8)


def silu_and_mul_quantized_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 SiluAndMul 与 per-token FP8 E4M3 A8，不写 FP 激活中间张量。"""
    return _silu_and_mul_quantized(x, torch.float8_e4m3fn)
