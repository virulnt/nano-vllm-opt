"""FP16、INT8 与 FP8 分页 KV Cache 的显存与压缩比报告（纯计算，可单测）。

由 kv_layout 的物理布局纯函数直接推导每 token 字节数与实际压缩比。scale-only
对称 INT8 与 FP8 E4M3FN 都有每 token-head 一个 FP32 缩放因子，故两档逐字节等大；
实际压缩比必然小于「理论减半」，本报告如实计入，不写 2.0。
"""

from myvllm.engine.kv_layout import _kv_dims, kv_block_bytes


def kv_cache_memory_report(
    hf_config,
    block_size: int,
    world_size: int = 1,
    *,
    enable_eviction_score: bool = True,
) -> dict:
    """返回 FP16、INT8、FP8 KV 的 bytes/token 分解与实际压缩比。

    口径：bytes/token 覆盖全部层、K 与 V 两路（与 kv_block_bytes 一致），
    即单个 token 在整份 KV Cache 中的总占用。
    """
    num_layers, num_kv_heads, head_dim = _kv_dims(hf_config, world_size)
    itemsize = hf_config.dtype.itemsize
    slots = 2 * num_layers * block_size * num_kv_heads  # 2 = K/V 两路
    payload_bytes = slots * head_dim  # int8 每元素 1 字节
    # 每 token-head 一个 FP32 scale；BF16 模型下与旧非对称契约的 [scale, zero]
    # 同为 4 B，因此本表的字节数与重构前逐字节相同（spec §2.1）。
    scale_bytes = slots * 4
    # 每物理 slot、每 KV head 一个 FP32 分数；跨层聚合，不再乘 num_layers。
    score_bytes = block_size * num_kv_heads * 4 if enable_eviction_score else 0

    fp16_block = kv_block_bytes(
        hf_config, block_size, "fp16", world_size, enable_eviction_score
    )
    int8_block = kv_block_bytes(
        hf_config, block_size, "int8", world_size, enable_eviction_score
    )
    fp8_block = kv_block_bytes(
        hf_config, block_size, "fp8_per_token_head", world_size, enable_eviction_score
    )
    return {
        "fp16_bytes_per_token": fp16_block / block_size,
        "int8_bytes_per_token": int8_block / block_size,
        "fp8_bytes_per_token": fp8_block / block_size,
        "int8_payload_bytes_per_token": payload_bytes / block_size,
        "int8_scale_bytes_per_token": scale_bytes / block_size,
        "int8_score_bytes_per_token": score_bytes / block_size,
        "compression_ratio": fp16_block / int8_block,
        "fp8_compression_ratio": fp16_block / fp8_block,
    }
