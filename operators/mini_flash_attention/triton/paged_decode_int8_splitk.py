"""Split-K implementation for fused asymmetric-uint8 paged decode.

The first phase keeps each split's online-softmax state entirely on chip.  Only
``[partial_out, partial_lse]`` are materialized, so this path never creates a
dense FP16 KV cache.  The caller owns input validation and chooses a fixed
split count before launch; in particular, it must not synchronize on
``context_lens`` while CUDA graph capture is active.
"""

from __future__ import annotations

import functools
import math

import torch
import triton
import triton.language as tl

from .paged_decode_int8 import DECODE_NUM_WARPS

# A second launch plus workspace is not worthwhile below this context length.
# This is a policy threshold, not an implicit fallback: callers can pass an
# explicit ``num_splits`` to benchmark or force either implementation.
SPLIT_K_MIN_CONTEXT = 2048
MAX_SPLITS = 8


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def auto_int8_decode_num_splits(
    max_context_len: int,
    num_q_heads: int,
    batch: int,
    *,
    sm_count: int | None = None,
) -> int:
    """Return a bounded, inspectable split count for an eager decode batch.

    The target is one CTA per SM for under-filled long-context decode.  It is
    deliberately based only on host-side scheduling metadata, never a device
    ``.item()`` read; CUDA graph callers therefore pass an explicit split count
    or retain the single-kernel route captured with their graph.
    """
    if max_context_len < SPLIT_K_MIN_CONTEXT or batch <= 0 or num_q_heads <= 0:
        return 1
    if sm_count is None:
        sm_count = _sm_count(torch.cuda.current_device())
    target = math.ceil(sm_count / (batch * num_q_heads))
    # Keep at least 256 tokens in a split: smaller partitions pay the reduction
    # launch/workspace cost without enough independent KV work to amortize it.
    max_by_context = max(1, max_context_len // 256)
    return max(1, min(target, max_by_context, MAX_SPLITS))


@triton.jit
def _paged_decode_int8_split_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_qparams_ptr,
    v_qparams_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    block_table_ptr,
    context_lens_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vd,
    stride_kqb,
    stride_kqn,
    stride_kqh,
    stride_kqp,
    stride_vqb,
    stride_vqn,
    stride_vqh,
    stride_vqp,
    stride_pob,
    stride_pos,
    stride_poh,
    stride_pod,
    stride_plb,
    stride_pls,
    stride_plh,
    stride_btb,
    kv_per_split,
    num_kv_heads,
    num_q_heads,
    softmax_scale,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)
    split_idx = tl.program_id(2)
    kv_head_idx = q_head_idx * num_kv_heads // num_q_heads
    context_len = tl.load(context_lens_ptr + batch_idx)

    split_start = split_idx * kv_per_split
    split_end = tl.minimum(split_start + kv_per_split, context_len)
    offsets_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr + batch_idx * stride_qb + q_head_idx * stride_qh + offsets_d * stride_qd
    ).to(tl.float32)
    running_max = tl.full([1], -1e38, dtype=tl.float32)
    running_sum = tl.zeros([1], dtype=tl.float32)
    accumulator = tl.zeros([HEAD_DIM], dtype=tl.float32)
    table_base = block_table_ptr + batch_idx * stride_btb

    # ``kv_per_split`` is aligned to BLOCK_SIZE, therefore all BLOCK_N tiles
    # begin in a single physical page and retain the paged-kernel invariant.
    for block_start in range(split_start, split_end, BLOCK_N):
        physical_block = tl.load(table_base + block_start // BLOCK_SIZE).to(tl.int64)
        offsets_n = block_start + tl.arange(0, BLOCK_N)
        in_block_offsets = block_start % BLOCK_SIZE + tl.arange(0, BLOCK_N)
        mask_n = offsets_n < split_end

        key_ptrs = (
            k_cache_ptr
            + physical_block * stride_kb
            + in_block_offsets[:, None] * stride_kn
            + kv_head_idx * stride_kh
            + offsets_d[None, :] * stride_kd
        )
        key_qparams = (
            k_qparams_ptr
            + physical_block * stride_kqb
            + in_block_offsets * stride_kqn
            + kv_head_idx * stride_kqh
        )
        key_scales = tl.load(key_qparams, mask=mask_n, other=0.0).to(tl.float32)
        key_zeros = tl.load(key_qparams + stride_kqp, mask=mask_n, other=0.0).to(tl.float32)
        key_block = tl.load(key_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
        key_block = (key_block - key_zeros[:, None]) * key_scales[:, None]

        scores = tl.sum(q[None, :] * key_block, axis=1) * softmax_scale
        scores = tl.where(mask_n, scores, -1e38)
        block_max = tl.max(scores[None, :], axis=1)
        new_max = tl.maximum(running_max, block_max)
        probabilities = tl.exp(scores - new_max)
        correction = tl.exp(running_max - new_max)
        new_sum = running_sum * correction + tl.sum(probabilities[None, :], axis=1)
        accumulator *= correction

        value_ptrs = (
            v_cache_ptr
            + physical_block * stride_vb
            + in_block_offsets[:, None] * stride_vn
            + kv_head_idx * stride_vh
            + offsets_d[None, :] * stride_vd
        )
        value_qparams = (
            v_qparams_ptr
            + physical_block * stride_vqb
            + in_block_offsets * stride_vqn
            + kv_head_idx * stride_vqh
        )
        value_scales = tl.load(value_qparams, mask=mask_n, other=0.0).to(tl.float32)
        value_zeros = tl.load(value_qparams + stride_vqp, mask=mask_n, other=0.0).to(tl.float32)
        value_block = tl.load(value_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
        value_block = (value_block - value_zeros[:, None]) * value_scales[:, None]
        accumulator += tl.sum(probabilities[:, None] * value_block, axis=0)
        running_max = new_max
        running_sum = new_sum

    lse = running_max + tl.log(running_sum)
    lse = tl.where(running_sum > 0.0, lse, tl.full([1], -1e38, dtype=tl.float32))
    safe_sum = tl.where(running_sum > 0.0, running_sum, 1.0)
    partial_out = accumulator / safe_sum

    po_base = (
        partial_out_ptr
        + batch_idx * stride_pob
        + split_idx * stride_pos
        + q_head_idx * stride_poh
    )
    tl.store(po_base + offsets_d * stride_pod, partial_out.to(partial_out_ptr.dtype.element_ty))
    pl_base = (
        partial_lse_ptr
        + batch_idx * stride_plb
        + split_idx * stride_pls
        + q_head_idx * stride_plh
    )
    tl.store(pl_base + tl.arange(0, 1), lse)


def paged_decode_int8_splitk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    max_context_len: int,
    num_splits: int,
    scale: float,
) -> torch.Tensor:
    """Run the two-phase split-K path after ``paged_decode_int8`` validates inputs."""
    batch, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    block_n = min(64, block_size)
    # Align the split boundary to pages so a tile cannot index two physical blocks.
    kv_per_split = math.ceil(max_context_len / num_splits / block_size) * block_size
    num_splits = math.ceil(max_context_len / kv_per_split)

    partial_out = torch.empty(
        batch, num_splits, num_q_heads, head_dim, dtype=q.dtype, device=q.device
    )
    partial_lse = torch.empty(
        batch, num_splits, num_q_heads, dtype=torch.float32, device=q.device
    )
    _paged_decode_int8_split_kernel[(batch, num_q_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        partial_out,
        partial_lse,
        block_tables,
        context_lens,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        k_qparams.stride(0), k_qparams.stride(1), k_qparams.stride(2), k_qparams.stride(3),
        v_qparams.stride(0), v_qparams.stride(1), v_qparams.stride(2), v_qparams.stride(3),
        partial_out.stride(0), partial_out.stride(1), partial_out.stride(2), partial_out.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        block_tables.stride(0),
        kv_per_split,
        num_kv_heads,
        num_q_heads,
        scale,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=DECODE_NUM_WARPS,
    )

    # Log-sum-exp is the independently reduced softmax state.  Empty splits use
    # -inf LSE and therefore receive zero weight without a special host branch.
    max_lse = partial_lse.max(dim=1, keepdim=True).values
    weights = torch.exp(partial_lse - max_lse)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return (weights.unsqueeze(-1) * partial_out.float()).sum(dim=1).to(q.dtype)
