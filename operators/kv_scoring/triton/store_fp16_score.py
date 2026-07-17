"""原精度 FP16/BF16 K/V 的驱逐分数 ‖V‖₂/(‖K‖₂+ε)：每个 Triton program 归约一个 (token, kv_head) 并写入 FP32 分数页。
读的是写入前的 K/V，与 ``operators.kv.triton.store_kvcache`` 的 payload scatter 顺序无关；layer 0 覆盖、后续层饱和累加。"""

import torch
import triton
import triton.language as tl

from operators.kv_scoring.contracts import SCORE_EPS, validate_score_sum

_SCORE_EPS = tl.constexpr(SCORE_EPS)
_FP32_MAX = tl.constexpr(torch.finfo(torch.float32).max)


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


def store_fp16_score(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    score_sum: torch.Tensor,
    *,
    layer_id: int,
) -> None:
    """按 (token, kv_head) 归约写入前 K/V 的驱逐分数到分数页。

    Args:
        key/value: ``(tokens, kv_heads, head_dim)`` FP16/BF16 CUDA tensor，末维连续。
        slot_mapping: ``(tokens,)`` 连续 int32；-1 表示 padding，不写分数。
        k_cache: 只用来核对分数页 layout ``payload.shape[:-1]``，不读写。
        score_sum: 连续 FP32 ``(blocks, block_size, kv_heads)`` 分数页。
        layer_id: 当前 attention 层号；0 覆盖本物理槽，后续层累加。

    Raises:
        TypeError / ValueError: 分数页 layout、device 或 layer_id 不满足契约。
    """
    validate_score_sum(score_sum, k_cache=k_cache, device=key.device, layer_id=layer_id)
    num_tokens, num_heads, head_dim = key.shape
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert slot_mapping.numel() == num_tokens
    assert slot_mapping.ndim == 1 and slot_mapping.stride(0) == 1, "slot_mapping 必须连续"
    if not num_tokens:
        return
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
