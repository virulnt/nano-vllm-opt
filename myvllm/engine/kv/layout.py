"""分页 KV cache 的物理布局、分配和 attention 绑定。

8-bit KV 按 token/KV head 保存 FP32 scale；驱逐分数页按需独立分配。
"""

import torch

from myvllm.engine.kv.quant import (
    KVQuantMode,
    get_kv_quant_mode,
    has_scale_cache,
    payload_dtype,
)


def _kv_dims(hf_config, world_size: int) -> tuple[int, int, int]:
    """解出需要 paged KV 的层数、每卡 KV heads 与 head_dim。

    Hybrid 模型只有 ``full_attention`` 层拥有 K/V payload；linear-attention
    recurrent state 由独立 state pool 管理，不能伪装成 KV layer。
    """
    num_kv_heads = hf_config.num_key_value_heads // world_size
    head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
    layer_types = getattr(hf_config, "layer_types", None)
    num_layers = (
        sum(layer_type == "full_attention" for layer_type in layer_types)
        if layer_types is not None
        else hf_config.num_hidden_layers
    )
    return num_layers, num_kv_heads, head_dim


def kv_block_bytes(
    hf_config,
    block_size: int,
    kvcache_dtype: str,
    world_size: int = 1,
    enable_eviction_score: bool = True,
) -> int:
    """单个物理 block 的字节数（含缩放页），用于反推 cache block 数。

    `enable_eviction_score` 必须与 `build_kv_cache` 的同名参数取同一个值，否则
    预算除法与真实分配对不上。默认 True 是为了让既有调用点（benchmark 的字节账）
    保持原口径；引擎侧由 `GPUWorker` 显式按驱逐开关传入。
    """
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config, world_size)
    # 2 = K/V 两路；每层每 block 有 block_size*num_kv_heads 个 token-head 向量
    slots = 2 * num_layers * block_size * num_kv_heads
    mode = get_kv_quant_mode(kvcache_dtype)
    # 每物理槽、每 KV head 一个 float32 驱逐分数；它独立于 payload dtype。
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
    world_size: int = 1,
    enable_eviction_score: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """构造 payload、可选缩放页与可选驱逐分数张量。

    原精度与 8-bit KV 共用独立的 ``score_sum`` 生命周期；只有 scale 页随量化
    payload 缺席。`enable_eviction_score=False` 时分数表为 None，KV backend 据此只调
    主线 store 入口而不进入 ``operators.kv_scoring``，跳过
    每个 (token, kv_head) 的范数归约与写回。
    """
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config, world_size)
    payload_shape = (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)
    mode = get_kv_quant_mode(kvcache_dtype)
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
        payload = torch.empty(*payload_shape, dtype=hf_config.dtype, device=device)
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
) -> int:
    """把每层 payload/缩放页切片挂到 attention 模块，返回绑定层数。

    识别条件与既有逻辑一致：模块同时有 k_cache/v_cache 属性即视为 attention 层。
    缩放页存在时同步绑定 K/V 缩放页，索引与 payload 完全一致。
    各 attention 模块同时绑定稳定的执行层号；score_sum 存在时各层共享同一
    token-head 表，layer 0 覆盖、后续层累加。
    """
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
            module.layer_id = layer_id
            module.k_cache = payload[0, layer_id]
            module.v_cache = payload[1, layer_id]
            if scale_cache is not None:
                module.k_scale_cache = scale_cache[0, layer_id]
                module.v_scale_cache = scale_cache[1, layer_id]
            if score_sum is not None:
                module.kv_score_sum = score_sum
            layer_id += 1
    return layer_id
