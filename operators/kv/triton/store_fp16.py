"""FP16/BF16 分页 KV scatter：每个 Triton program 写入一个逻辑 token 的连续 ``D = kv_heads * head_dim`` 行。
``slot_mapping[token] == -1`` 不写 cache；本核只修改 payload，不分配 scale 页或管理 block 所有权。
驱逐分数页由 ``operators.kv_scoring.triton`` 独立归约，本模块不接受 ``score_sum``。"""

import torch
import triton
import triton.language as tl


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)  # ()：一个 program 对应一个逻辑 token
    slot = tl.load(slot_mapping_ptr + idx)  # ()：-1 是 padding，不得写 cache
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)  # (D,)：展平的 K 行
    value_offsets = idx * value_stride + tl.arange(0, D)  # (D,)：展平的 V 行
    key = tl.load(key_ptr + key_offsets)  # (D,)：FP16/BF16 K payload
    value = tl.load(value_ptr + value_offsets)  # (D,)：FP16/BF16 V payload
    cache_offsets = slot * D + tl.arange(0, D)  # (D,)：同一物理槽位
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """将打包 token 的 K/V 按 slot mapping 原地写入模型 dtype 分页 cache。

    Args:
        key: ``(tokens, kv_heads, head_dim)`` CUDA tensor，末维连续。
        value: 与 ``key`` 同 shape、dtype 和行布局的 CUDA tensor。
        k_cache: K payload 分页存储；每行连续宽度为 ``kv_heads * head_dim``。
        v_cache: 与 ``k_cache`` 匹配的 V payload 分页存储。
        slot_mapping: ``(tokens,)`` 槽位；-1 表示 padding，不产生写入。

    Raises:
        AssertionError: 输入行布局、cache 行宽或槽位数量不匹配时。
    """
    num_tokens, num_heads, head_dim = key.shape
    row_width = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == row_width and v_cache.stride(1) == row_width
    # kernel 按元素序读 slot_mapping_ptr + token（不传 stride）。
    assert slot_mapping.numel() == num_tokens
    assert slot_mapping.ndim == 1 and slot_mapping.stride(0) == 1, "slot_mapping 必须连续"
    store_kvcache_kernel[(num_tokens,)](
        key,
        key.stride(0),
        value,
        value.stride(0),
        k_cache,
        v_cache,
        slot_mapping,
        row_width,
    )
