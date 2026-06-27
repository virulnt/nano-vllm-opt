"""per-token-per-KV-head 融合量化与分页 scatter 写入。"""

import torch
import triton
import triton.language as tl

# 驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的分母下限，核与 oracle 必须共用同一常量。
SCORE_EPS = 1e-6
# Triton 核内只能访问 constexpr 形式的全局量。
_SCORE_EPS = tl.constexpr(SCORE_EPS)


@triton.jit
def _div_rn_f32(numerator, denominator):
    # Triton 的普通除法允许近似倒数，恰好落在 n+0.5 时会改变量化结果。
    return tl.inline_asm_elementwise(
        asm="div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[numerator, denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _quantize_asymmetric_uint8(
    values,
    mask,
    qparam_dtype: tl.constexpr,
    QPARAM_MAX: tl.constexpr,
):
    minimum = tl.min(tl.where(mask, values, float("inf")), axis=0)
    maximum = tl.max(tl.where(mask, values, -float("inf")), axis=0)
    dynamic = maximum != minimum
    scale_fp32 = maximum / 255.0 - minimum / 255.0
    safe_scale = tl.where(dynamic, scale_fp32, 1.0)
    zero_fp32 = -minimum / safe_scale
    stored_scale = safe_scale.to(qparam_dtype).to(tl.float32)
    stored_zero = zero_fp32.to(qparam_dtype).to(tl.float32)
    invalid = (
        (~dynamic)
        | (stored_scale == 0.0)
        | (stored_scale != stored_scale)
        | (stored_zero != stored_zero)
        | (tl.abs(stored_scale) > QPARAM_MAX)
        | (tl.abs(stored_zero) > QPARAM_MAX)
    )
    stored_scale = tl.where(invalid, 1.0, stored_scale)
    stored_zero = tl.where(invalid, -minimum, stored_zero)
    payload = tl.clamp(
        tl.floor(_div_rn_f32(values, stored_scale) + stored_zero + 0.5),
        0.0,
        255.0,
    )
    payload = tl.where(invalid, 0.0, payload)
    return payload, stored_scale, stored_zero


@triton.jit
def _quantize_and_scatter_int8_kernel(
    key_ptr,
    value_ptr,
    slot_mapping_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_qparams_ptr,
    v_qparams_ptr,
    score_sum_ptr,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    QPARAM_MAX: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    HAS_SCORE: tl.constexpr,
):
    token = tl.program_id(0)
    kv_head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + token)
    if slot == -1:
        return

    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < head_dim
    key = tl.load(
        key_ptr + token * stride_kt + kv_head * stride_kh + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    value = tl.load(
        value_ptr + token * stride_vt + kv_head * stride_vh + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    if HAS_SCORE:
        # 驱逐分数取量化前 BF16/FP16 的范数比；padding 位为 0 不影响平方和。
        # 每个 (token, kv_head) 贡献一次，块分数即跨层跨头跨 token 的原子累加总和。
        key_norm = tl.sqrt(tl.sum(key * key, axis=0))
        value_norm = tl.sqrt(tl.sum(value * value, axis=0))
        tl.atomic_add(
            score_sum_ptr + slot // CACHE_BLOCK,
            value_norm / (key_norm + _SCORE_EPS),
        )

    quantized_key, key_scale, key_zero = _quantize_asymmetric_uint8(
        key,
        mask,
        key_ptr.dtype.element_ty,
        QPARAM_MAX,
    )
    quantized_value, value_scale, value_zero = _quantize_asymmetric_uint8(
        value,
        mask,
        value_ptr.dtype.element_ty,
        QPARAM_MAX,
    )

    payload_base = (slot * num_kv_heads + kv_head) * head_dim
    qparams_base = (slot * num_kv_heads + kv_head) * 2
    tl.store(
        k_cache_ptr + payload_base + offsets,
        quantized_key.to(tl.uint8),
        mask=mask,
    )
    tl.store(
        v_cache_ptr + payload_base + offsets,
        quantized_value.to(tl.uint8),
        mask=mask,
    )
    tl.store(k_qparams_ptr + qparams_base, key_scale)
    tl.store(k_qparams_ptr + qparams_base + 1, key_zero)
    tl.store(v_qparams_ptr + qparams_base, value_scale)
    tl.store(v_qparams_ptr + qparams_base + 1, value_zero)


def quantize_and_scatter_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    score_sum: torch.Tensor | None = None,
) -> None:
    """融合量化 K/V 并写入共享 physical slot 的 payload 与 qparams 页。

    score_sum 非 None 时顺带把每个 (token, kv_head) 的 ‖V‖₂/(‖K‖₂+ε)
    原子累加到对应物理块（slot // block_size），供块级驱逐排序。"""
    if not key.is_cuda or any(
        tensor.device != key.device
        for tensor in (
            value,
            slot_mapping,
            k_cache,
            v_cache,
            k_qparams,
            v_qparams,
        )
    ):
        raise ValueError("输入与 INT8 KV storage 必须位于同一 CUDA device")
    if key.dtype not in (torch.float16, torch.bfloat16) or value.dtype != key.dtype:
        raise TypeError("key/value 必须同为 FP16 或 BF16")
    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("key/value 必须同 shape 且为 [tokens, heads, dim]")
    if key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("key/value 最后一维必须连续")
    if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
        raise TypeError("INT8 KV payload 必须为 torch.uint8，拒绝 signed torch.int8")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为四维")
    if tuple(k_cache.shape[2:]) != tuple(key.shape[1:]):
        raise ValueError("key/value 的 heads、dim 必须匹配 payload")
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("INT8 KV payload 必须连续")
    expected_qparams_shape = tuple(k_cache.shape[:-1]) + (2,)
    if (
        tuple(k_qparams.shape) != expected_qparams_shape
        or tuple(v_qparams.shape) != expected_qparams_shape
    ):
        raise ValueError("K/V qparams shape 必须等于 payload.shape[:-1] + (2,)")
    if (
        k_qparams.dtype != key.dtype
        or v_qparams.dtype != value.dtype
        or not k_qparams.is_contiguous()
        or not v_qparams.is_contiguous()
    ):
        raise TypeError("K/V qparams 必须连续且 dtype 跟随 key/value")
    if slot_mapping.dtype != torch.int32 or slot_mapping.numel() != key.shape[0]:
        raise ValueError("slot_mapping 必须为长度等于 token 数的 int32 tensor")
    if score_sum is not None:
        if score_sum.dtype != torch.float32:
            raise TypeError("score_sum 必须为 float32")
        if (
            score_sum.ndim != 1
            or not score_sum.is_contiguous()
            or score_sum.numel() != k_cache.shape[0]
        ):
            raise ValueError("score_sum 必须为长度等于物理块数的一维连续 tensor")
        if score_sum.device != key.device:
            raise ValueError("score_sum 必须与输入位于同一 CUDA device")

    num_tokens, num_kv_heads, head_dim = key.shape
    if not num_tokens:
        return
    block_d = triton.next_power_of_2(head_dim)
    _quantize_and_scatter_int8_kernel[(num_tokens, num_kv_heads)](
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        score_sum if score_sum is not None else k_cache,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        BLOCK_D=block_d,
        QPARAM_MAX=torch.finfo(key.dtype).max,
        CACHE_BLOCK=k_cache.shape[1],
        HAS_SCORE=score_sum is not None,
        num_warps=4,
    )
