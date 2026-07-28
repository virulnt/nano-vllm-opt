"""scale-only INT8 / FP8 KV cache 的独立 PyTorch oracle。
Payload 为 ``torch.int8`` 或 ``torch.float8_e4m3fn``，每个 ``(token, kv_head)`` 配一个无零点 FP32 scale；
实现不复用 kernel 的 tile 或寻址逻辑。任一 (token, kv_head) 向量含 NaN/Inf 时整体收敛到
``scale=1, payload=0``，与写核同一定义（主机侧拒绝会阻断 CUDA graph capture，故不在这里报错）。"""

import torch

from operators.kv.contracts import KV_SCALE_MIN, KVQuantMode, quant_bounds

_PAYLOAD_MODES = {
    torch.int8: KVQuantMode.INT8_PER_TOKEN_HEAD,
    torch.float8_e4m3fn: KVQuantMode.FP8_PER_TOKEN_HEAD,
}
_MODE_PAYLOADS = {mode: dtype for dtype, mode in _PAYLOAD_MODES.items()}


def _quantize_symmetric(x: torch.Tensor, mode: KVQuantMode) -> tuple[torch.Tensor, torch.Tensor]:
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x 只支持 FP16/BF16，实际为 {x.dtype}")
    if x.ndim == 0:
        raise ValueError("x 必须至少有一个 head_dim 维度")

    qmin, qmax = quant_bounds(mode)
    values = x.float()
    # torch.amax 对 NaN 是传播语义，invalid 直接由 amax 判出，不需要写核那样的 isfinite 门控归约。
    amax = values.abs().amax(dim=-1)
    invalid = ~torch.isfinite(amax)
    # 除数必须是张量：CUDA 上 `tensor / python_float` 走倒数乘，与 kernel 的
    # `div.rn.f32` 会差 1 ULP，逐位对拍会红；张量除法才是正确舍入的。
    scales = (amax / torch.full_like(amax, qmax)).clamp_min(KV_SCALE_MIN)
    scales = torch.where(invalid, torch.ones_like(scales), scales)
    normalized = values / scales.unsqueeze(-1)
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        # floor(x+0.5) 是 round-half-up，与写入核逐位一致；torch.round 的 half-even 不是本契约。
        normalized = torch.floor(normalized + 0.5)
    # FP8：E4M3FN 没有 Inf 编码，PyTorch 对严重超界值会返回 NaN，转换前的钳位不可省略；
    # 缩放后的舍入差异由 FP8 kernel 测试的 ULP 门禁覆盖，不声称逐位一致。
    payload = normalized.clamp_(qmin, qmax)
    payload = torch.where(invalid.unsqueeze(-1), torch.zeros_like(payload), payload)
    return payload.to(_MODE_PAYLOADS[mode]), scales


def quantize_symmetric_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维执行 per-token-per-head 对称 INT8 量化。

    Args:
        x: ``(..., head_dim)`` FP16/BF16。

    Returns:
        ``(payload, scales)``：payload 为 ``torch.int8``，scales 为 ``x.shape[:-1]`` 的 ``float32``。

    Raises:
        TypeError: x 不是 FP16/BF16。
        ValueError: x 是标量。
    """
    return _quantize_symmetric(x, KVQuantMode.INT8_PER_TOKEN_HEAD)


def quantize_symmetric_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维执行 per-token-per-head 的 FP8 E4M3FN 量化；参数与异常同 ``quantize_symmetric_int8``。"""
    return _quantize_symmetric(x, KVQuantMode.FP8_PER_TOKEN_HEAD)


def dequantize_symmetric(payload: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """按 ``payload * scale`` 反量化 INT8 或 FP8 E4M3FN payload；参数与异常同 ``dequantize_symmetric_int8``。"""
    if payload.dtype not in _PAYLOAD_MODES:
        raise TypeError(f"payload 必须为 signed int8 或 float8_e4m3fn，实际为 {payload.dtype}")
    expected_scale_shape = tuple(payload.shape[:-1])
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            f"scales shape 必须为 payload.shape[:-1]，实际为 {tuple(scales.shape)} 与 {expected_scale_shape}"
        )
    if scales.dtype != torch.float32:
        raise TypeError(f"scales 必须为 float32，实际为 {scales.dtype}")
    if scales.device != payload.device:
        raise ValueError("payload/scales 必须位于同一 device")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("scales 不允许包含 NaN/Inf")
    return (payload.float() * scales.unsqueeze(-1)).to(out_dtype)


def dequantize_symmetric_int8(payload: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """按 ``payload * scale`` 反量化 INT8 payload。

    Args:
        payload: ``(..., head_dim)`` int8。
        scales: ``payload.shape[:-1]`` float32。
        out_dtype: 输出 dtype，缩放页是 FP32 而模型走 FP16/BF16，必须显式给出。

    Raises:
        TypeError: payload/scales dtype 不符合契约。
        ValueError: scales 的 shape、device 不符，或含 NaN/Inf。
    """
    if payload.dtype != torch.int8:
        raise TypeError(f"payload 必须为 signed int8，实际为 {payload.dtype}")
    return dequantize_symmetric(payload, scales, out_dtype)


def dequantize_symmetric_fp8(payload: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """按 ``payload * scale`` 反量化 FP8 E4M3FN payload；参数与异常同 ``dequantize_symmetric_int8``。"""
    if payload.dtype != torch.float8_e4m3fn:
        raise TypeError(f"payload 必须为 float8_e4m3fn，实际为 {payload.dtype}")
    return dequantize_symmetric(payload, scales, out_dtype)


def _validate_storage(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    payload_dtypes: tuple[torch.dtype, ...],
) -> None:
    if k_cache.dtype not in payload_dtypes or v_cache.dtype != k_cache.dtype:
        raise TypeError(f"K/V payload 必须同为 {payload_dtypes} 之一")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为 [blocks, block, heads, dim]")
    expected_scale_shape = tuple(k_cache.shape[:-1])
    if tuple(k_scales.shape) != expected_scale_shape or tuple(v_scales.shape) != expected_scale_shape:
        raise ValueError("K/V 缩放页必须为 payload.shape[:-1]")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("K/V 缩放页必须为 float32")
    if any(tensor.device != k_cache.device for tensor in (v_cache, k_scales, v_scales)):
        raise ValueError("K/V payload/缩放页必须位于同一 device")


def _scatter_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    mode: KVQuantMode,
) -> None:
    _validate_storage(k_cache, v_cache, k_scales, v_scales, (_MODE_PAYLOADS[mode],))
    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("key/value 必须同 shape 且为 [tokens, heads, dim]")
    if tuple(key.shape[1:]) != tuple(k_cache.shape[2:]):
        raise ValueError("key/value 的 heads、dim 必须匹配 cache")
    if key.dtype != value.dtype or key.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("key/value 必须同为模型 FP16/BF16 dtype")
    if key.device != k_cache.device or value.device != v_cache.device:
        raise ValueError("key/value 必须与 storage 位于同一 device")
    if slot_mapping.dtype != torch.int32 or slot_mapping.ndim != 1 or slot_mapping.numel() != key.shape[0]:
        raise ValueError("slot_mapping 必须为长度等于 token 数的一维 int32 tensor")
    if slot_mapping.device != k_cache.device:
        raise ValueError("slot_mapping 必须与 storage 位于同一 device")

    flat_k = k_cache.view(-1, *k_cache.shape[2:])
    flat_v = v_cache.view(-1, *v_cache.shape[2:])
    flat_ks = k_scales.view(-1, k_scales.shape[2])
    flat_vs = v_scales.view(-1, v_scales.shape[2])
    slots = slot_mapping.to(dtype=torch.long)
    valid = slots != -1
    valid_slots = slots[valid]
    if valid_slots.numel() and (valid_slots.min().item() < 0 or valid_slots.max().item() >= flat_k.shape[0]):
        raise IndexError("slot_mapping 包含越界 physical slot")

    quantized_k, key_scales = _quantize_symmetric(key, mode)
    quantized_v, value_scales = _quantize_symmetric(value, mode)
    flat_k[valid_slots] = quantized_k[valid]
    flat_v[valid_slots] = quantized_v[valid]
    flat_ks[valid_slots] = key_scales[valid]
    flat_vs[valid_slots] = value_scales[valid]


def scatter_int8_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
) -> None:
    """参考量化并按扁平 slot 同步写入 payload 与缩放页；驱逐分数见 ``operators.kv_scoring.pytorch``。"""
    _scatter_reference(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, KVQuantMode.INT8_PER_TOKEN_HEAD
    )


def scatter_fp8_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
) -> None:
    """参考 FP8 E4M3FN 量化并按扁平 slot 写入 payload 与缩放页；驱逐分数见 ``operators.kv_scoring.pytorch``。"""
    _scatter_reference(
        key, value, slot_mapping, k_cache, v_cache, k_scales, v_scales, KVQuantMode.FP8_PER_TOKEN_HEAD
    )


def gather_paged_int8_reference(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """只 gather 当前 batch 每条序列的有效上下文并反量化为打包 K/V。

    payload 接受 INT8 或 FP8 E4M3FN（函数名保留 INT8 以兼容调用方）。``out_dtype`` 必须显式给出：
    缩放页是 FP32，模型 dtype 无法再从它推出来。
    """
    _validate_storage(k_cache, v_cache, k_scales, v_scales, tuple(_PAYLOAD_MODES))
    if block_tables.ndim != 2 or context_lens.ndim != 1:
        raise ValueError("block_tables/context_lens 必须分别为二维/一维")
    if block_tables.shape[0] != context_lens.numel():
        raise ValueError("block_tables batch 必须等于 context_lens 长度")
    block_size = k_cache.shape[1]
    lengths = [int(length) for length in context_lens.tolist()]
    packed_k = []
    packed_v = []
    cu_seqlens = [0]
    for sequence, length in enumerate(lengths):
        if length < 0:
            raise ValueError("context length 不得为负")
        num_blocks = (length + block_size - 1) // block_size
        if num_blocks > block_tables.shape[1]:
            raise IndexError("block table 不足以覆盖 context length")
        block_ids = block_tables[sequence, :num_blocks].to(device=k_cache.device, dtype=torch.long)
        if block_ids.numel() and (block_ids.min().item() < 0 or block_ids.max().item() >= k_cache.shape[0]):
            raise IndexError("block table 包含越界 physical block")
        quantized_k = k_cache[block_ids].reshape(-1, k_cache.shape[2], k_cache.shape[3])[:length]
        quantized_v = v_cache[block_ids].reshape(-1, v_cache.shape[2], v_cache.shape[3])[:length]
        key_scales = k_scales[block_ids].reshape(-1, k_scales.shape[2])[:length]
        value_scales = v_scales[block_ids].reshape(-1, v_scales.shape[2])[:length]
        packed_k.append(dequantize_symmetric(quantized_k, key_scales, out_dtype))
        packed_v.append(dequantize_symmetric(quantized_v, value_scales, out_dtype))
        cu_seqlens.append(cu_seqlens[-1] + length)

    empty_shape = (0, k_cache.shape[2], k_cache.shape[3])
    keys = torch.cat(packed_k) if packed_k else torch.empty(empty_shape, dtype=out_dtype, device=k_cache.device)
    values = torch.cat(packed_v) if packed_v else torch.empty(empty_shape, dtype=out_dtype, device=v_cache.device)
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=k_cache.device)
    return keys, values, cu
