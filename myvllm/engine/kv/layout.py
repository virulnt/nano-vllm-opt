"""分页 KV cache 的布局、分配与 attention 绑定。"""

import torch

from myvllm.engine.kv.quant import (
    KVQuantMode,
    get_kv_quant_mode,
    has_scale_cache,
    payload_dtype,
)


def _kv_dims(hf_config) -> tuple[int, int, int]:
    """返回 KV layer 数、KV heads 和 head_dim。"""
    num_kv_heads = hf_config.num_key_value_heads
    head_dim = getattr(
        hf_config,
        "head_dim",
        hf_config.hidden_size // hf_config.num_attention_heads,
    )

    layer_types = getattr(hf_config, "layer_types", None)
    num_layers = (
        sum(layer_type == "full_attention" for layer_type in layer_types)
        if layer_types is not None
        else hf_config.num_hidden_layers
    )
    # MTP draft 的注意力层排在主模型之后，由 preflight 按投机配置写入。
    num_layers += getattr(hf_config, "mtp_kv_layers", 0)
    return num_layers, num_kv_heads, head_dim


def kv_block_bytes(
    hf_config,
    block_size: int,
    kvcache_dtype: str,
    enable_eviction_score: bool = True,
) -> int:
    """返回单个物理 KV block 的总字节数。"""
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config)
    # K/V 两路。
    slots = 2 * num_layers * block_size * num_kv_heads
    mode = get_kv_quant_mode(kvcache_dtype)

    # eviction score 独立于 KV payload dtype。
    score = block_size * num_kv_heads * torch.float32.itemsize if enable_eviction_score else 0

    if mode is KVQuantMode.NONE:
        return slots * head_dim * hf_config.dtype.itemsize + score

    payload = slots * head_dim * payload_dtype(mode, hf_config.dtype).itemsize
    scales = slots * torch.float32.itemsize
    return payload + scales + score


def build_kv_cache(
    hf_config,
    num_blocks: int,
    block_size: int,
    kvcache_dtype: str,
    device,
    enable_eviction_score: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """构造 KV payload、可选 scale cache 和 eviction score。"""
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config)
    payload_shape = (
        2,
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
    )
    mode = get_kv_quant_mode(kvcache_dtype)

    # score 生命周期独立于 payload 是否量化。
    score_sum = (
        torch.zeros(
            num_blocks,
            block_size,
            num_kv_heads,
            dtype=torch.float32,
            device=device,
        )
        if enable_eviction_score
        else None
    )

    if mode is KVQuantMode.NONE:
        payload = torch.empty(
            *payload_shape,
            dtype=hf_config.dtype,
            device=device,
        )
        return payload, None, score_sum

    payload = torch.empty(
        *payload_shape,
        dtype=payload_dtype(mode, hf_config.dtype),
        device=device,
    )

    assert has_scale_cache(mode)
    scale_cache = torch.empty(
        2,
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads,
        dtype=torch.float32,
        device=device,
    )
    return payload, scale_cache, score_sum


def bind_kv_cache_to_modules(
    model,
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    score_sum: torch.Tensor | None = None,
    start_layer: int = 0,
) -> int:
    """按执行顺序将 KV cache 绑定到 attention modules，返回绑定后的下一个层号。

    MTP draft 是独立模块，在主模型之后以 ``start_layer`` 接续绑定。
    """
    layer_id = start_layer

    for module in model.modules():
        if not (hasattr(module, "k_cache") and hasattr(module, "v_cache")):
            continue

        module.layer_id = layer_id
        module.k_cache = payload[0, layer_id]
        module.v_cache = payload[1, layer_id]

        if scale_cache is not None:
            module.k_scale_cache = scale_cache[0, layer_id]
            module.v_scale_cache = scale_cache[1, layer_id]

        # 所有 attention layer 共享 token-head score 表。
        if score_sum is not None:
            module.kv_score_sum = score_sum

        layer_id += 1

    return layer_id
