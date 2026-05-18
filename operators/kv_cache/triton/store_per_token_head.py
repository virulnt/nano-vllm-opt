"""per-token-per-KV-head 融合量化与分页 scatter 写入。

两档共用 scale-only 对称契约：payload 为 signed `torch.int8` 或
`torch.float8_e4m3fn`，缩放页是每个 (token, kv_head) 一个 `float32`，没有零点。
缩放页与 payload 共用 slot 与 kv_head 索引，同分配同回收。

INT8 使用 round-half-up，必须与 PyTorch oracle 逐位一致；FP8 E4M3 的转换在
Triton 与 PyTorch 中点舍入方向不同，测试改为反量化容差 + payload 一 ULP / 比例上限。
两档都走 `div.rn.f32`，FP8 在转换前必须 clamp 到 ±finfo.max（448），否则 E4M3FN
没有 Inf 编码、超界转换会写出 NaN 并污染整个 KV 页。
"""

import torch
import triton
import triton.language as tl

# 驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的分母下限，核与 oracle 必须共用同一常量。
SCORE_EPS = 1e-6
# 缩放因子下限。amax 量级远小于此值的向量本就只承载噪声，钳位后 payload 恒为 0，
# 代价是有界的绝对误差，换来的是除法不会在极小 amax 上放大舍入。
KV_SCALE_MIN = 1e-6
# Triton 核内只能访问 constexpr 形式的全局量。
_SCORE_EPS = tl.constexpr(SCORE_EPS)
_KV_SCALE_MIN = tl.constexpr(KV_SCALE_MIN)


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
def _quantize_symmetric(
    values,
    mask,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    INTEGER_PAYLOAD: tl.constexpr,
):
    # padding 位取 |0|，不影响 absmax 归约。
    amax = tl.max(tl.where(mask, tl.abs(values), 0.0), axis=0)
    scale = tl.maximum(_div_rn_f32(amax, QMAX), _KV_SCALE_MIN)
    # 非有限输入不得把 NaN scale 写进缩放页——那会污染该物理块之后的每一次回读。
    invalid = (amax != amax) | (amax == float("inf"))
    scale = tl.where(invalid, 1.0, scale)
    normalized = _div_rn_f32(values, scale)
    if INTEGER_PAYLOAD:
        # INT8：round-half-up，而不是 `.to(tl.int8)` 的截断。
        normalized = tl.floor(normalized + 0.5)
    # FP8 E4M3FN 没有 Inf；此钳位是防 NaN 污染缩放页绑定物理块的必要条件。
    payload = tl.clamp(normalized, QMIN, QMAX)
    payload = tl.where(invalid, 0.0, payload)
    return payload, scale


@triton.jit
def _quantize_and_scatter_per_token_head_kernel(
    key_ptr,                    # (tokens, kv_heads, head_dim) fp16/bf16
    value_ptr,                  # (tokens, kv_heads, head_dim) fp16/bf16
    slot_mapping_ptr,           # (tokens,) int32
    k_cache_ptr,                # (num_blocks, block_size, kv_heads, head_dim) int8
    v_cache_ptr,                # 同 k_cache
    k_scales_ptr,               # (num_blocks, block_size, kv_heads) fp32
    v_scales_ptr,               # 同 k_scales
    score_sum_ptr,              # (num_blocks,) fp32，HAS_SCORE=False 时不解引用
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,      # head_dim 向上取整到 2 的幂
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    HAS_SCORE: tl.constexpr,
    INTEGER_PAYLOAD: tl.constexpr,
):
    token = tl.program_id(0)
    kv_head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + token)
    if slot == -1:
        return

    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < head_dim
    # other=0.0：padding 位既不进 absmax（见 _quantize_symmetric），也不会被 store。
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

    quantized_key, key_scale = _quantize_symmetric(
        key, mask, QMIN, QMAX, INTEGER_PAYLOAD
    )
    quantized_value, value_scale = _quantize_symmetric(
        value, mask, QMIN, QMAX, INTEGER_PAYLOAD
    )

    payload_base = (slot * num_kv_heads + kv_head) * head_dim
    scale_offset = slot * num_kv_heads + kv_head
    tl.store(
        k_cache_ptr + payload_base + offsets,
        quantized_key.to(k_cache_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        v_cache_ptr + payload_base + offsets,
        quantized_value.to(v_cache_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(k_scales_ptr + scale_offset, key_scale)
    tl.store(v_scales_ptr + scale_offset, value_scale)


def quantize_and_scatter_per_token_head(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
) -> None:
    """融合量化 K/V 并写入共享 physical slot 的 8-bit payload 与缩放页。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` fp16/bf16，最后一维连续。
        slot_mapping: ``(tokens,)`` int32，``-1`` 表示该 token 不落盘。
        k_cache/v_cache: ``(num_blocks, block_size, kv_heads, head_dim)``，dtype 同为
            signed int8 或 FP8 E4M3FN。
        k_scales/v_scales: ``payload.shape[:-1]`` 的 float32 缩放页。
        score_sum: ``(num_blocks,)`` float32；非 None 时旁挂驱逐分数；None 时
            ``HAS_SCORE=False``，省掉两次范数归约与一次 atomic_add。

    Raises:
        TypeError: dtype 不满足 scale-only 对称 8-bit 契约。
        ValueError: shape、连续性、device 或 slot_mapping 不满足契约。
    """
    if not key.is_cuda or any(
        tensor.device != key.device
        for tensor in (
            value,
            slot_mapping,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        )
    ):
        raise ValueError("输入与 8-bit KV storage 必须位于同一 CUDA device")
    if key.dtype not in (torch.float16, torch.bfloat16) or value.dtype != key.dtype:
        raise TypeError("key/value 必须同为 FP16 或 BF16")
    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("key/value 必须同 shape 且为 [tokens, heads, dim]")
    if key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("key/value 最后一维必须连续")
    if k_cache.dtype != v_cache.dtype:
        raise TypeError("K/V payload dtype 必须相同")
    if k_cache.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise TypeError("K/V payload 必须为 signed torch.int8 或 torch.float8_e4m3fn")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为四维")
    if tuple(k_cache.shape[2:]) != tuple(key.shape[1:]):
        raise ValueError("key/value 的 heads、dim 必须匹配 payload")
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("8-bit KV payload 必须连续")
    expected_scale_shape = tuple(k_cache.shape[:-1])
    if (
        tuple(k_scales.shape) != expected_scale_shape
        or tuple(v_scales.shape) != expected_scale_shape
    ):
        raise ValueError("K/V 缩放页 shape 必须等于 payload.shape[:-1]")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("K/V 缩放页必须为 float32")
    if not k_scales.is_contiguous() or not v_scales.is_contiguous():
        raise ValueError("K/V 缩放页必须连续")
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
    if k_cache.dtype == torch.int8:
        payload_info = torch.iinfo(k_cache.dtype)
        qmin, qmax, integer_payload = float(payload_info.min), float(payload_info.max), True
    else:
        payload_info = torch.finfo(k_cache.dtype)
        qmin, qmax, integer_payload = -float(payload_info.max), float(payload_info.max), False
    _quantize_and_scatter_per_token_head_kernel[(num_tokens, num_kv_heads)](
        key,
        value,
        slot_mapping,
        k_cache,
        v_cache,
        k_scales,
        v_scales,
        score_sum if score_sum is not None else k_scales,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        BLOCK_D=block_d,
        QMIN=qmin,
        QMAX=qmax,
        CACHE_BLOCK=k_cache.shape[1],
        HAS_SCORE=score_sum is not None,
        INTEGER_PAYLOAD=integer_payload,
        num_warps=4,
    )


def quantize_and_scatter_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
) -> None:
    """INT8 兼容入口；新调用方应使用泛化的 per-token-head 写入函数。"""
    if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise TypeError("INT8 兼容入口只接受 signed torch.int8 payload")
    quantize_and_scatter_per_token_head(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, score_sum
    )
