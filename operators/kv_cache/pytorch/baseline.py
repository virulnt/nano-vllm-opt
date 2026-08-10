"""INT8 KV Cache 的纯 PyTorch correctness oracle。

契约是 scale-only 对称 INT8：payload 为 `torch.int8`，缩放页是每个 (token, kv_head)
一个 `float32`，没有零点。融合 kernel 的判据以本模块为准，因此这里只写最直白的
张量表达式，不做任何 tile 化或 kernel 侧的地址假设。
"""

import functools

import torch

from operators.kv_cache.triton.store_per_token_head import KV_SCALE_MIN, SCORE_EPS

# attention 公式的唯一事实源在 operators；这里只负责 INT8 KV 的量化/gather 语义，
# 不复制一份 softmax 实现。
from operators.mini_flash_attention.pytorch import decode_attention_ref, varlen_attention_ref


@functools.lru_cache(maxsize=1)
def _int8_quant_bounds() -> tuple[float, float]:
    """逻辑量化区间的单一事实源是 `myvllm.engine.kv_quant.quant_bounds`。

    延迟到调用期才导入：`operators/` 是 `myvllm/` 的下层依赖，若在模块顶层导入
    `myvllm`，会在 `myvllm.engine.kv_backend` 反向 import
    `operators.kv_cache.pytorch`（本包）时形成循环 import。
    """
    from myvllm.engine.kv_quant import KVQuantMode, quant_bounds

    return quant_bounds(KVQuantMode.INT8_PER_TOKEN_HEAD)


def quantize_symmetric_int8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维执行 per-token-per-head 对称 INT8 量化。

    Args:
        x: ``(..., head_dim)`` FP16/BF16。

    Returns:
        ``(payload, scales)``：payload 为 ``torch.int8``，scales 为
        ``x.shape[:-1]`` 的 ``float32``。任一 (token, kv_head) 向量含 NaN/Inf 时，
        该向量整体收敛到 ``scale=1, payload=0``（§2.2）——不再由本函数拒绝，
        写核与 oracle 对非有限输入的定义必须一致，主机侧拒绝会阻断 CUDA graph capture。

    Raises:
        TypeError: x 不是 FP16/BF16。
        ValueError: x 是标量。
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x 只支持 FP16/BF16，实际为 {x.dtype}")
    if x.ndim == 0:
        raise ValueError("x 必须至少有一个 head_dim 维度")

    qmin, qmax = _int8_quant_bounds()
    values = x.float()
    # 缩放页是 FP32，不再经模型 dtype 舍入，因此不需要旧非对称契约里的"存储后回读"步骤。
    # 除数必须是张量：CUDA 上 `tensor / python_float` 走倒数乘，与 kernel 的
    # `div.rn.f32` 会差 1 ULP，逐位对拍会红；张量除法才是正确舍入的。
    # torch.amax 对 NaN 是传播语义（不同于 CUDA fmaxf 的 ignore-NaN），因此这里
    # 不需要像原生 CUDA 写核那样手动做 isfinite 门控的逐元素归约。
    amax = values.abs().amax(dim=-1)
    invalid = ~torch.isfinite(amax)
    scales = (amax / torch.full_like(amax, qmax)).clamp_min(KV_SCALE_MIN)
    # invalid 向量的中间结果（NaN 或 Inf）被下面的 where 整体替换，不影响最终值。
    scales = torch.where(invalid, torch.ones_like(scales), scales)
    # floor(x+0.5) 是 round-half-up，与写入核逐位一致；torch.round 的 half-even 不是本契约。
    payload = torch.floor(values / scales.unsqueeze(-1) + 0.5)
    payload = payload.clamp_(qmin, qmax)
    payload = torch.where(invalid.unsqueeze(-1), torch.zeros_like(payload), payload)
    payload = payload.to(torch.int8)
    return payload, scales


def dequantize_symmetric_int8(
    payload: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """按 ``payload * scale`` 反量化。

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
    expected_scale_shape = tuple(payload.shape[:-1])
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            "scales shape 必须为 payload.shape[:-1]，"
            f"实际为 {tuple(scales.shape)} 与 {expected_scale_shape}"
        )
    if scales.dtype != torch.float32:
        raise TypeError(f"scales 必须为 float32，实际为 {scales.dtype}")
    if scales.device != payload.device:
        raise ValueError("payload/scales 必须位于同一 device")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("scales 不允许包含 NaN/Inf")
    return (payload.float() * scales.unsqueeze(-1)).to(out_dtype)


def _validate_storage(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    payload_dtype: torch.dtype = torch.int8,
) -> None:
    if k_cache.dtype != payload_dtype or v_cache.dtype != payload_dtype:
        raise TypeError(f"K/V payload 必须为 {payload_dtype}")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为 [blocks, block, heads, dim]")
    expected_scale_shape = tuple(k_cache.shape[:-1])
    if (
        tuple(k_scales.shape) != expected_scale_shape
        or tuple(v_scales.shape) != expected_scale_shape
    ):
        raise ValueError("K/V 缩放页必须为 payload.shape[:-1]")
    if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
        raise TypeError("K/V 缩放页必须为 float32")
    tensors = (v_cache, k_scales, v_scales)
    if any(tensor.device != k_cache.device for tensor in tensors):
        raise ValueError("K/V payload/缩放页必须位于同一 device")


def quantize_symmetric_fp8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维执行 per-token-per-head 的 FP8 E4M3FN 量化。

    转换前的显式钳位不可省略：E4M3FN 没有 Inf 编码，PyTorch 对严重超界值会返回
    NaN；缩放后的舍入差异由 FP8 kernel 测试的 ULP 门禁覆盖，不声称逐位一致。
    """
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x 只支持 FP16/BF16，实际为 {x.dtype}")
    if x.ndim == 0:
        raise ValueError("x 必须至少有一个 head_dim 维度")

    values = x.float()
    qmax = float(torch.finfo(torch.float8_e4m3fn).max)
    amax = values.abs().amax(dim=-1)
    invalid = ~torch.isfinite(amax)
    scales = (amax / torch.full_like(amax, qmax)).clamp_min(KV_SCALE_MIN)
    scales = torch.where(invalid, torch.ones_like(scales), scales)
    normalized = values / scales.unsqueeze(-1)
    normalized = torch.where(
        invalid.unsqueeze(-1), torch.zeros_like(normalized), normalized
    )
    payload = normalized.clamp_(-qmax, qmax).to(torch.float8_e4m3fn)
    return payload, scales


def dequantize_symmetric_fp8(
    payload: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """按 ``payload * scale`` 反量化 FP8 E4M3FN payload。"""
    if payload.dtype != torch.float8_e4m3fn:
        raise TypeError(f"payload 必须为 float8_e4m3fn，实际为 {payload.dtype}")
    expected_scale_shape = tuple(payload.shape[:-1])
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError("scales shape 必须为 payload.shape[:-1]")
    if scales.dtype != torch.float32:
        raise TypeError(f"scales 必须为 float32，实际为 {scales.dtype}")
    if scales.device != payload.device:
        raise ValueError("payload/scales 必须位于同一 device")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("scales 不允许包含 NaN/Inf")
    return (payload.float() * scales.unsqueeze(-1)).to(out_dtype)


def _validate_score_sum(
    score_sum: torch.Tensor | None,
    *,
    expected_shape: tuple[int, int, int],
    device: torch.device,
    layer_id: int,
) -> None:
    if score_sum is None:
        return
    if score_sum.dtype != torch.float32:
        raise TypeError("score_sum 必须为 float32")
    if tuple(score_sum.shape) != expected_shape or not score_sum.is_contiguous():
        raise ValueError("score_sum 必须为连续 [num_blocks, block_size, kv_heads]")
    if score_sum.device != device:
        raise ValueError("score_sum 必须与 storage 位于同一 device")
    if type(layer_id) is not int or layer_id < 0:
        raise ValueError("启用 score_sum 时 layer_id 必须是非负 int")


def _accumulate_scores(
    key: torch.Tensor,
    value: torch.Tensor,
    slots: torch.Tensor,
    valid: torch.Tensor,
    score_sum: torch.Tensor | None,
    *,
    layer_id: int,
) -> None:
    if score_sum is None or not bool(valid.any()):
        return
    key_f = key.float()
    value_f = value.float()
    finite = torch.isfinite(key_f).all(dim=-1) & torch.isfinite(value_f).all(dim=-1)

    def absmax_rms(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cleaned = torch.where(finite[..., None], vectors, torch.zeros_like(vectors))
        absmax = cleaned.abs().amax(dim=-1)
        divisor = torch.where(absmax > 0.0, absmax, torch.ones_like(absmax))
        rms = (cleaned / divisor[..., None]).square().sum(dim=-1).sqrt()  # 恒 >= 1（absmax>0 时）
        return absmax, rms

    key_absmax, key_rms = absmax_rms(key_f)
    value_absmax, value_rms = absmax_rms(value_f)
    # ratio = value_norm/(key_norm+eps)，norm = absmax*rms。按 key_absmax 单边
    # 归一（(value_absmax/key_absmax)*rms 之比）在 key_absmax 极小时会把
    # value_absmax/key_absmax 和 eps/key_absmax 本身推出 fp32 值域，把一个
    # 真实有限值（如 key=1e-38, value=1.0，真值约 1.13e7）算成 inf——
    # 这是比 bf16 极值 NaN 更隐蔽的回归，同一 head_dim=128 实测触发。
    # 改为按两个 absmax 中较大者 m 归一：两个比值 absmax/m 都落在 [0,1]，
    # 不会反向放大。key_absmax==0（key 恒零）时 m=value_absmax，
    # key_absmax/m=0，与旧的 zero_key 分支代数等价，因此不再需要单独分支；
    # 真值超出 FP32 值域时饱和到 finfo.max：score 页是持久排序元数据，
    # 有限模型输入和跨层累加都不能把 inf 留给 eviction。
    m = torch.maximum(key_absmax, value_absmax)
    m_safe = torch.where(m > 0.0, m, torch.ones_like(m))
    key_ratio = key_absmax / m_safe
    value_ratio = value_absmax / m_safe
    scaled_ratio = (value_ratio * value_rms) / (key_ratio * key_rms + SCORE_EPS / m_safe)
    scaled_ratio = scaled_ratio.clamp_max(torch.finfo(torch.float32).max)
    ratio = torch.where(m > 0.0, scaled_ratio, torch.zeros_like(scaled_ratio))
    ratio = torch.where(finite, ratio, torch.zeros_like(ratio))
    flat_score = score_sum.view(-1, key.shape[1])
    valid_slots = slots[valid]
    if layer_id == 0:
        flat_score[valid_slots] = ratio[valid]
    else:
        flat_score.index_add_(0, valid_slots, ratio[valid])
        flat_score.clamp_max_(torch.finfo(torch.float32).max)


def scatter_int8_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int = 0,
) -> None:
    """参考量化并按扁平 slot 同步写入 payload、缩放页与可选分数。

    layer 0 按物理 slot/head 覆盖量化前范数比，后续层只累加本轮贡献。
    """
    _validate_storage(k_cache, v_cache, k_scales, v_scales)
    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("key/value 必须同 shape 且为 [tokens, heads, dim]")
    if tuple(key.shape[1:]) != tuple(k_cache.shape[2:]):
        raise ValueError("key/value 的 heads、dim 必须匹配 cache")
    if key.dtype != value.dtype or key.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("key/value 必须同为模型 FP16/BF16 dtype")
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
    _validate_score_sum(
        score_sum,
        expected_shape=tuple(k_cache.shape[:-1]),
        device=k_cache.device,
        layer_id=layer_id,
    )

    flat_k = k_cache.view(-1, *k_cache.shape[2:])
    flat_v = v_cache.view(-1, *v_cache.shape[2:])
    flat_ks = k_scales.view(-1, k_scales.shape[2])
    flat_vs = v_scales.view(-1, v_scales.shape[2])
    slots = slot_mapping.to(dtype=torch.long)
    valid = slots != -1
    valid_slots = slots[valid]
    if valid_slots.numel() and (
        valid_slots.min().item() < 0 or valid_slots.max().item() >= flat_k.shape[0]
    ):
        raise IndexError("slot_mapping 包含越界 physical slot")

    quantized_k, key_scales = quantize_symmetric_int8(key)
    quantized_v, value_scales = quantize_symmetric_int8(value)
    flat_k[valid_slots] = quantized_k[valid]
    flat_v[valid_slots] = quantized_v[valid]
    flat_ks[valid_slots] = key_scales[valid]
    flat_vs[valid_slots] = value_scales[valid]

    _accumulate_scores(
        key,
        value,
        slots,
        valid,
        score_sum,
        layer_id=layer_id,
    )


def scatter_fp8_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int = 0,
) -> None:
    """参考 FP8 E4M3FN 量化并按扁平 slot 写入 payload、缩放页与可选分数。"""
    _validate_storage(
        k_cache, v_cache, k_scales, v_scales, payload_dtype=torch.float8_e4m3fn
    )
    if key.shape != value.shape or key.ndim != 3:
        raise ValueError("key/value 必须同 shape 且为 [tokens, heads, dim]")
    if tuple(key.shape[1:]) != tuple(k_cache.shape[2:]):
        raise ValueError("key/value 的 heads、dim 必须匹配 cache")
    if key.dtype != value.dtype or key.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("key/value 必须同为模型 FP16/BF16 dtype")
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
    _validate_score_sum(
        score_sum,
        expected_shape=tuple(k_cache.shape[:-1]),
        device=k_cache.device,
        layer_id=layer_id,
    )

    flat_k = k_cache.view(-1, *k_cache.shape[2:])
    flat_v = v_cache.view(-1, *v_cache.shape[2:])
    flat_ks = k_scales.view(-1, k_scales.shape[2])
    flat_vs = v_scales.view(-1, v_scales.shape[2])
    slots = slot_mapping.to(dtype=torch.long)
    valid = slots != -1
    valid_slots = slots[valid]
    if valid_slots.numel() and (
        valid_slots.min().item() < 0 or valid_slots.max().item() >= flat_k.shape[0]
    ):
        raise IndexError("slot_mapping 包含越界 physical slot")

    quantized_k, key_scales = quantize_symmetric_fp8(key)
    quantized_v, value_scales = quantize_symmetric_fp8(value)
    flat_k[valid_slots] = quantized_k[valid]
    flat_v[valid_slots] = quantized_v[valid]
    flat_ks[valid_slots] = key_scales[valid]
    flat_vs[valid_slots] = value_scales[valid]

    _accumulate_scores(
        key,
        value,
        slots,
        valid,
        score_sum,
        layer_id=layer_id,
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

    ``out_dtype`` 必须显式给出：缩放页是 FP32，模型 dtype 无法再从它推出来。
    """
    _validate_storage(k_cache, v_cache, k_scales, v_scales)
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
        key_scales = k_scales[block_ids].reshape(-1, k_scales.shape[2])[:length]
        value_scales = v_scales[block_ids].reshape(-1, v_scales.shape[2])[:length]
        packed_k.append(dequantize_symmetric_int8(quantized_k, key_scales, out_dtype))
        packed_v.append(dequantize_symmetric_int8(quantized_v, value_scales, out_dtype))
        cu_seqlens.append(cu_seqlens[-1] + length)

    empty_shape = (0, k_cache.shape[2], k_cache.shape[3])
    keys = (
        torch.cat(packed_k)
        if packed_k
        else torch.empty(empty_shape, dtype=out_dtype, device=k_cache.device)
    )
    values = (
        torch.cat(packed_v)
        if packed_v
        else torch.empty(empty_shape, dtype=out_dtype, device=v_cache.device)
    )
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=k_cache.device)
    return keys, values, cu


def paged_attention_int8_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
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
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        q.dtype,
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
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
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
        k_scales,
        v_scales,
        block_tables,
        context_lens,
        q.dtype,
    )
    return varlen_attention_ref(
        q,
        keys,
        values,
        cu_seqlens_q,
        gathered_cu,
        scale=scale,
    )
