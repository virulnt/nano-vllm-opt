"""分页 KV cache 的布局、分配与 attention 绑定。"""

import torch

from myvllm.config import normalize_kvcache_dtype


def kv_payload_dtype(kvcache_dtype: str, model_dtype: torch.dtype) -> torch.dtype:
    return torch.float8_e4m3fn if normalize_kvcache_dtype(kvcache_dtype) == "fp8" else model_dtype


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
) -> int:
    """返回单个物理 KV block 的总字节数。"""
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config)
    # K/V 两路。
    slots = 2 * num_layers * block_size * num_kv_heads
    dtype = kv_payload_dtype(kvcache_dtype, hf_config.dtype)
    scale_bytes = torch.float32.itemsize if dtype == torch.float8_e4m3fn else 0
    return slots * (head_dim * dtype.itemsize + scale_bytes)


def build_kv_cache(
    hf_config,
    num_blocks: int,
    block_size: int,
    kvcache_dtype: str,
    device,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
]:
    """构造 KV payload、可选 scale cache。"""
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config)
    payload_shape = (
        2,
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
    )
    dtype = kv_payload_dtype(kvcache_dtype, hf_config.dtype)
    payload = torch.empty(payload_shape, dtype=dtype, device=device)
    scale_cache = None
    if dtype == torch.float8_e4m3fn:
        scale_cache = torch.empty(payload_shape[:-1], dtype=torch.float32, device=device)
    return payload, scale_cache


def bind_kv_cache_to_modules(
    model,
    payload: torch.Tensor,
    scale_cache: torch.Tensor | None,
    start_layer: int = 0,
) -> int:
    """按执行顺序将 KV cache 绑定到 attention modules，返回绑定后的下一个层号。

    MTP draft 是独立模块，在主模型之后以 ``start_layer`` 接续绑定。
    """
    layer_id = start_layer

    for module in model.modules():
        storage = getattr(module, "kv_storage", None)
        if storage is None:
            continue

        storage.k_cache = payload[0, layer_id]
        storage.v_cache = payload[1, layer_id]
        storage.k_scale_cache = None if scale_cache is None else scale_cache[0, layer_id]
        storage.v_scale_cache = None if scale_cache is None else scale_cache[1, layer_id]

        layer_id += 1

    return layer_id
