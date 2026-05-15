"""INT8 KV Cache 的纯 PyTorch correctness oracle。"""

import torch

from operators.kv_cache.triton.store_int8 import SCORE_EPS

# attention 公式的唯一事实源在 operators；这里只负责 INT8 KV 的量化/gather 语义，
# 不复制一份 softmax 实现（spec §8.2）。
from operators.mini_flash_attention.pytorch import decode_attention_ref, varlen_attention_ref


def quantize_asymmetric_uint8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维执行 per-token-per-head asymmetric uint8 量化。

    qparams 最后一维固定为 [scale, zero]。量化消费实际存储后的模型 dtype
    qparams；无法表达的向量使用 unit-scale、零 payload 的确定性退化编码。
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x 只支持 FP16/BF16，实际为 {x.dtype}")
    if x.ndim == 0:
        raise ValueError("x 必须至少有一个 head_dim 维度")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("x 不允许包含 NaN/Inf")

    values = x.float()
    xmin = values.amin(dim=-1)
    xmax = values.amax(dim=-1)
    dynamic = xmax != xmin
    # 先除后减避免 BF16 正负极值直接相减时溢出 FP32。
    scale_fp32 = xmax / 255.0 - xmin / 255.0
    safe_scale = torch.where(dynamic, scale_fp32, torch.ones_like(scale_fp32))
    zero_fp32 = -xmin / safe_scale
    scale = safe_scale.to(x.dtype)
    zero = zero_fp32.to(x.dtype)
    invalid = (~dynamic) | (scale == 0) | ~torch.isfinite(scale) | ~torch.isfinite(zero)
    scale = torch.where(invalid, torch.ones_like(scale), scale)
    zero = torch.where(invalid, -xmin.to(x.dtype), zero)
    qparams = torch.stack((scale, zero), dim=-1)

    y = values / scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    payload = torch.floor(y + 0.5).clamp_(0, 255).to(torch.uint8)
    payload = torch.where(invalid.unsqueeze(-1), torch.zeros_like(payload), payload)
    return payload, qparams


def dequantize_asymmetric_uint8(
    payload: torch.Tensor,
    qparams: torch.Tensor,
) -> torch.Tensor:
    """按 ``(payload-zero)*scale`` 反量化，输出 dtype 跟随 qparams。"""
    if payload.dtype != torch.uint8:
        raise TypeError(f"payload 必须为 uint8，实际为 {payload.dtype}")
    expected_qparams_shape = tuple(payload.shape[:-1]) + (2,)
    if tuple(qparams.shape) != expected_qparams_shape:
        raise ValueError(
            "qparams shape 必须为 payload.shape[:-1] + (2,)，"
            f"实际为 {tuple(qparams.shape)} 与 {expected_qparams_shape}"
        )
    if qparams.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"qparams 只支持 FP16/BF16，实际为 {qparams.dtype}")
    if qparams.device != payload.device:
        raise ValueError("payload/qparams 必须位于同一 device")
    if not bool(torch.isfinite(qparams).all()):
        raise ValueError("qparams 不允许包含 NaN/Inf")
    scale = qparams[..., 0].float()
    zero = qparams[..., 1].float()
    restored = (payload.float() - zero.unsqueeze(-1)) * scale.unsqueeze(-1)
    return restored.to(qparams.dtype)


def _validate_storage(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
) -> None:
    if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
        raise TypeError("INT8 KV payload 必须为 torch.uint8")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为 [blocks, block, heads, dim]")
    expected_qparams_shape = k_cache.shape[:-1] + (2,)
    if (
        tuple(k_qparams.shape) != expected_qparams_shape
        or tuple(v_qparams.shape) != expected_qparams_shape
    ):
        raise ValueError("K/V qparams 必须为 payload.shape[:-1] + (2,)")
    if k_qparams.dtype != v_qparams.dtype or k_qparams.dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise TypeError("K/V qparams 必须同为模型 FP16/BF16 dtype")
    tensors = (v_cache, k_qparams, v_qparams)
    if any(tensor.device != k_cache.device for tensor in tensors):
        raise ValueError("INT8 KV payload/qparams 必须位于同一 device")


def scatter_int8_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    score_sum: torch.Tensor | None = None,
) -> None:
    """参考量化并按扁平 slot 同步写入 payload/qparams 页。

    score_sum 非 None 时与融合核同语义：把量化前的 ‖V‖₂/(‖K‖₂+ε)
    按 (token, kv_head) 累加到 slot 所在物理块。"""
    _validate_storage(k_cache, v_cache, k_qparams, v_qparams)
    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("key/value 必须同 shape 且为 [tokens, heads, dim]")
    if tuple(key.shape[1:]) != tuple(k_cache.shape[2:]):
        raise ValueError("key/value 的 heads、dim 必须匹配 cache")
    if key.dtype != k_qparams.dtype or value.dtype != v_qparams.dtype:
        raise TypeError("key/value dtype 必须分别匹配 K/V qparams")
    if key.device != k_cache.device or value.device != v_cache.device:
        raise ValueError("key/value 必须与 storage 位于同一 device")
    if (
        slot_mapping.dtype != torch.int32
        or slot_mapping.ndim != 1
        or slot_mapping.numel() != key.shape[0]
    ):
        raise ValueError("slot_mapping 必须为长度等于 token 数的一维 int32 tensor")
    if slot_mapping.device != k_cache.device:
        raise ValueError("slot_mapping 必须与 storage 位于同一 device")
    if score_sum is not None:
        if score_sum.dtype != torch.float32:
            raise TypeError("score_sum 必须为 float32")
        if score_sum.ndim != 1 or score_sum.numel() != k_cache.shape[0]:
            raise ValueError("score_sum 必须为长度等于物理块数的一维 tensor")
        if score_sum.device != k_cache.device:
            raise ValueError("score_sum 必须与 storage 位于同一 device")

    flat_k = k_cache.view(-1, *k_cache.shape[2:])
    flat_v = v_cache.view(-1, *v_cache.shape[2:])
    flat_kq = k_qparams.view(-1, k_qparams.shape[2], 2)
    flat_vq = v_qparams.view(-1, v_qparams.shape[2], 2)
    slots = slot_mapping.to(dtype=torch.long)
    valid = slots != -1
    valid_slots = slots[valid]
    if valid_slots.numel() and (
        valid_slots.min().item() < 0 or valid_slots.max().item() >= flat_k.shape[0]
    ):
        raise IndexError("slot_mapping 包含越界 physical slot")

    quantized_k, key_qparams = quantize_asymmetric_uint8(key)
    quantized_v, value_qparams = quantize_asymmetric_uint8(value)
    flat_k[valid_slots] = quantized_k[valid]
    flat_v[valid_slots] = quantized_v[valid]
    flat_kq[valid_slots] = key_qparams[valid]
    flat_vq[valid_slots] = value_qparams[valid]

    if score_sum is not None and valid_slots.numel():
        block_size = k_cache.shape[1]
        key_norm = key.float().norm(dim=-1)  # [tokens, heads]
        value_norm = value.float().norm(dim=-1)
        ratio = value_norm / (key_norm + SCORE_EPS)
        num_heads = key.shape[1]
        block_ids = (valid_slots // block_size).repeat_interleave(num_heads)
        score_sum.index_add_(0, block_ids, ratio[valid].reshape(-1))


def gather_paged_int8_reference(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """只 gather 当前 batch 每条序列的有效上下文并反量化为打包 K/V。"""
    _validate_storage(k_cache, v_cache, k_qparams, v_qparams)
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
        block_ids = block_tables[sequence, :num_blocks].to(
            device=k_cache.device, dtype=torch.long
        )
        if block_ids.numel() and (
            block_ids.min().item() < 0 or block_ids.max().item() >= k_cache.shape[0]
        ):
            raise IndexError("block table 包含越界 physical block")
        quantized_k = k_cache[block_ids].reshape(
            -1, k_cache.shape[2], k_cache.shape[3]
        )[:length]
        quantized_v = v_cache[block_ids].reshape(
            -1, v_cache.shape[2], v_cache.shape[3]
        )[:length]
        key_qparams = k_qparams[block_ids].reshape(-1, k_qparams.shape[2], 2)[:length]
        value_qparams = v_qparams[block_ids].reshape(-1, v_qparams.shape[2], 2)[:length]
        packed_k.append(dequantize_asymmetric_uint8(quantized_k, key_qparams))
        packed_v.append(dequantize_asymmetric_uint8(quantized_v, value_qparams))
        cu_seqlens.append(cu_seqlens[-1] + length)

    empty_shape = (0, k_cache.shape[2], k_cache.shape[3])
    keys = (
        torch.cat(packed_k)
        if packed_k
        else torch.empty(empty_shape, dtype=k_qparams.dtype, device=k_cache.device)
    )
    values = (
        torch.cat(packed_v)
        if packed_v
        else torch.empty(empty_shape, dtype=v_qparams.dtype, device=v_cache.device)
    )
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=k_cache.device)
    return keys, values, cu


def paged_attention_int8_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """分页 INT8 decode oracle；逐序列只物化其有效上下文。"""
    if q.shape[0] != context_lens.numel():
        raise ValueError("q batch 必须等于 context_lens 长度")
    keys, values, cu = gather_paged_int8_reference(
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        block_tables,
        context_lens,
    )
    rows = []
    for sequence in range(q.shape[0]):
        start = int(cu[sequence].item())
        end = int(cu[sequence + 1].item())
        rows.append(
            decode_attention_ref(
                q[sequence : sequence + 1].unsqueeze(1),
                keys[start:end].unsqueeze(0),
                values[start:end].unsqueeze(0),
                scale=scale,
            ).squeeze(1)
        )
    return torch.cat(rows) if rows else torch.empty_like(q)


def paged_prefill_attention_int8_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """prefix/chunked prefill oracle；只物化当前 batch 的完整上下文。"""
    context_lens = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
    keys, values, gathered_cu = gather_paged_int8_reference(
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        block_tables,
        context_lens,
    )
    return varlen_attention_ref(
        q,
        keys,
        values,
        cu_seqlens_q,
        gathered_cu,
        scale=scale,
    )
