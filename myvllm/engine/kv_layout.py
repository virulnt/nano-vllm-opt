"""INT8/FP16 分页 KV Cache 的物理布局纯函数层。

只负责三件事：按 dtype 计算每个 block 的字节数（供显存预算除法）、
构造 payload 与 qparams 物理张量、把两者按同一 (layer, block) 索引绑定到
attention 模块。block table、slot mapping、allocate/free 与本层无关。

布局约定（设计文档四章）：
    payload: [2, L, num_blocks, block_size, num_kv_heads, head_dim]
    qparams: [2, L, num_blocks, block_size, num_kv_heads, 2]  # int8 才有
    score_sum: [num_blocks] float32                            # int8 才有
    第 0 维 2 = K/V 两路；qparams 末维固定为 [scale, zero]。
    payload 与 qparams 共用 phys_block、块内偏移、kv_head 索引，保证同生共死。
    score_sum 按物理块号旁挂驱逐分数，跨层、K/V 两路共用同一条目
    （单块表跨层共享决定驱逐必须全层同步，见 stage4 设计 3.2）。
"""

import torch


def _kv_dims(hf_config, world_size: int) -> tuple[int, int, int]:
    """从 hf_config 解出 (num_layers, num_kv_heads_本卡, head_dim)。"""
    num_kv_heads = hf_config.num_key_value_heads // world_size
    head_dim = getattr(
        hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads
    )
    return hf_config.num_hidden_layers, num_kv_heads, head_dim


def kv_block_bytes(
    hf_config, block_size: int, kvcache_dtype: str, world_size: int = 1
) -> int:
    """单个物理 block 的字节数（含 qparams），用于反推 cache block 数。"""
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config, world_size)
    # 2 = K/V 两路；每层每 block 有 block_size*num_kv_heads 个 token-head 向量
    slots = 2 * num_layers * block_size * num_kv_heads
    if kvcache_dtype == "int8":
        payload = slots * head_dim
        qparams = slots * 2 * hf_config.dtype.itemsize
        score = 4  # 每物理块 1 个 float32 驱逐分数，跨层共用
        return payload + qparams + score
    if kvcache_dtype == "fp16":
        return (
            slots * head_dim * hf_config.dtype.itemsize
        )  # 模型 dtype payload，无 scale
    raise ValueError(f"未知 kvcache_dtype: {kvcache_dtype!r}（应为 'fp16' 或 'int8'）")


def build_kv_cache(
    hf_config,
    num_blocks: int,
    block_size: int,
    kvcache_dtype: str,
    device,
    world_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """构造 payload、可选 qparams 与可选驱逐分数张量。FP16 时后两者为 None。"""
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config, world_size)
    payload_shape = (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)
    if kvcache_dtype == "int8":
        payload = torch.empty(*payload_shape, dtype=torch.uint8, device=device)
        qparams = torch.empty(
            2,
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            2,
            dtype=hf_config.dtype,
            device=device,
        )
        score_sum = torch.zeros(num_blocks, dtype=torch.float32, device=device)
        return payload, qparams, score_sum
    if kvcache_dtype == "fp16":
        payload = torch.empty(*payload_shape, dtype=hf_config.dtype, device=device)
        return payload, None, None
    raise ValueError(f"未知 kvcache_dtype: {kvcache_dtype!r}（应为 'fp16' 或 'int8'）")


def bind_kv_cache_to_modules(
    model,
    payload: torch.Tensor,
    qparams: torch.Tensor | None,
    score_sum: torch.Tensor | None = None,
) -> int:
    """把每层 payload/qparams 切片挂到 attention 模块，返回绑定层数。

    识别条件与既有逻辑一致：模块同时有 k_cache/v_cache 属性即视为 attention 层。
    qparams 存在时同步绑定 K/V qparams，索引与 payload 完全一致。
    score_sum 存在时各层绑定同一张量：各层写入向同一物理块条目累加。
    """
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
            module.k_cache = payload[0, layer_id]
            module.v_cache = payload[1, layer_id]
            if qparams is not None:
                module.k_qparams = qparams[0, layer_id]
                module.v_qparams = qparams[1, layer_id]
            if score_sum is not None:
                module.kv_score_sum = score_sum
            layer_id += 1
    return layer_id
