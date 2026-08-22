"""FP16/BF16 分页 KV scatter：每个 Triton program 写入一个逻辑 token 的连续 ``D = kv_heads * head_dim`` 行。
``slot_mapping[token] == -1`` 不写 cache；本核只修改 payload，不分配 scale 页或管理 block 所有权。"""

import torch
import triton
import triton.language as tl

from operators.kv_cache.contracts import SCORE_EPS

_SCORE_EPS = tl.constexpr(SCORE_EPS)
_FP32_MAX = tl.constexpr(torch.finfo(torch.float32).max)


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


@triton.jit
def _store_score_kernel(
    key_ptr,
    value_ptr,
    slot_mapping_ptr,
    score_sum_ptr,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_FIRST_LAYER: tl.constexpr,
):
    token = tl.program_id(0)
    kv_head = tl.program_id(1)
    slot = tl.load(slot_mapping_ptr + token)
    if slot == -1:
        return

    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < head_dim
    key = tl.load(key_ptr + token * stride_kt + kv_head * stride_kh + offsets, mask=mask, other=0.0).to(tl.float32)
    value = tl.load(value_ptr + token * stride_vt + kv_head * stride_vh + offsets, mask=mask, other=0.0).to(tl.float32)
    key_abs = tl.abs(key)
    value_abs = tl.abs(value)
    key_invalid = (key != key) | (key_abs == float("inf"))
    value_invalid = (value != value) | (value_abs == float("inf"))
    key_amax = tl.max(tl.where(mask, tl.where(key_invalid, float("inf"), key_abs), 0.0), axis=0)
    value_amax = tl.max(tl.where(mask, tl.where(value_invalid, float("inf"), value_abs), 0.0), axis=0)
    valid = (key_amax != float("inf")) & (value_amax != float("inf"))
    m = tl.maximum(key_amax, value_amax)
    m_safe = tl.where(m > 0.0, m, 1.0)
    key_scaled = key / tl.where(key_amax > 0.0, key_amax, 1.0)
    value_scaled = value / tl.where(value_amax > 0.0, value_amax, 1.0)
    key_norm = (key_amax / m_safe) * tl.sqrt(tl.sum(key_scaled * key_scaled, axis=0))
    value_norm = (value_amax / m_safe) * tl.sqrt(tl.sum(value_scaled * value_scaled, axis=0))
    score = tl.where(valid & (m > 0.0), value_norm / (key_norm + _SCORE_EPS / m_safe), 0.0)
    score = tl.minimum(score, _FP32_MAX)
    index = slot * num_kv_heads + kv_head
    if IS_FIRST_LAYER:
        tl.store(score_sum_ptr + index, score)
    else:
        # 单层 score 已饱和到 FLT_MAX，但跨层累加仍会溢出成 inf，污染持久化的驱逐分数页
        # （PagedEviction 的 argsort 因此失去排序语义）。add 后再 atomic_min 收回上界，
        # 与 store_per_token_head.py 同一写法、与 CUDA 的 atomic_add_score 同一契约。
        tl.atomic_add(score_sum_ptr + index, score)
        tl.atomic_min(score_sum_ptr + index, _FP32_MAX)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    score_sum: torch.Tensor | None = None,
    *,
    layer_id: int = 0,
) -> None:
    """将打包 token 的 K/V 按 slot mapping 原地写入模型 dtype 分页 cache。

    Args:
        key: ``(tokens, kv_heads, head_dim)`` CUDA tensor，末维连续。
        value: 与 ``key`` 同 shape、dtype 和行布局的 CUDA tensor。
        k_cache: K payload 分页存储；每行连续宽度为 ``kv_heads * head_dim``。
        v_cache: 与 ``k_cache`` 匹配的 V payload 分页存储。
        slot_mapping: ``(tokens,)`` 槽位；-1 表示 padding，不产生写入。
        score_sum: 可选连续 FP32 ``(blocks, block_size, kv_heads)`` 分数页。
        layer_id: 当前 attention 层号；0 覆盖本物理槽，后续层累加。

    Raises:
        AssertionError: 输入行布局、cache 行宽或槽位数量不匹配时。
        ValueError: 分数页与 payload 的物理槽布局不一致时。
    """
    num_tokens, num_heads, head_dim = key.shape
    row_width = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == row_width and v_cache.stride(1) == row_width
    # 两个 kernel 都按元素序读 slot_mapping_ptr + token（不传 stride）。
    assert slot_mapping.numel() == num_tokens
    assert slot_mapping.ndim == 1 and slot_mapping.stride(0) == 1, "slot_mapping 必须连续"
    if score_sum is not None:
        if (
            score_sum.dtype != torch.float32
            or tuple(score_sum.shape) != tuple(k_cache.shape[:-1])
            or not score_sum.is_contiguous()
            or score_sum.device != key.device
        ):
            raise ValueError("score_sum 必须为同设备连续 [num_blocks, block_size, kv_heads] float32")
        if type(layer_id) is not int or layer_id < 0:
            raise ValueError("启用 score_sum 时 layer_id 必须是非负 int")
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
    if score_sum is not None and num_tokens:
        _store_score_kernel[(num_tokens, num_heads)](
            key,
            value,
            slot_mapping,
            score_sum,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            num_kv_heads=num_heads,
            head_dim=head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            IS_FIRST_LAYER=layer_id == 0,
            num_warps=4,
        )
