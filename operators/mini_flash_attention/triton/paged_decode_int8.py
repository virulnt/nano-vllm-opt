"""融合 asymmetric-uint8 paged decode attention，含显式 split-K 路由。"""

import torch
import triton
import triton.language as tl

# 启动 warps 数。提出为常量而非写死在 launch 处：预填充侧就是因为 num_warps 被当成
# 跟着别处走的常数、从未单独扫过，导致 query_len≥128 时白白慢 1.5 倍
# （见 triton_prefill.INT8_NUM_WARPS 的注释）。本值的扫描结果记在
# tests/kernels/test_paged_decode_int8.py::test_decode_num_warps_is_tuned 的注释里。
DECODE_NUM_WARPS = 4

# 延迟到常量定义之后导入，split-K 模块复用同一 launch 配置而不形成循环初始化。
from .paged_decode_int8_splitk import (  # noqa: E402
    auto_int8_decode_num_splits,
    paged_decode_int8_splitk,
)


@triton.jit
def _paged_decode_int8_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_qparams_ptr,
    v_qparams_ptr,
    out_ptr,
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
    stride_ob,
    stride_oh,
    stride_od,
    stride_btb,
    num_kv_heads,
    num_q_heads,
    softmax_scale,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)
    kv_head_idx = q_head_idx * num_kv_heads // num_q_heads
    context_len = tl.load(context_lens_ptr + batch_idx)

    offsets_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr + batch_idx * stride_qb + q_head_idx * stride_qh + offsets_d * stride_qd
    ).to(tl.float32)
    running_max = tl.full([1], -1e38, dtype=tl.float32)
    running_sum = tl.zeros([1], dtype=tl.float32)
    accumulator = tl.zeros([HEAD_DIM], dtype=tl.float32)
    table_base = block_table_ptr + batch_idx * stride_btb

    for block_start in range(0, context_len, BLOCK_N):
        physical_block = tl.load(table_base + block_start // BLOCK_SIZE).to(tl.int64)
        offsets_n = block_start + tl.arange(0, BLOCK_N)
        in_block_offsets = block_start % BLOCK_SIZE + tl.arange(0, BLOCK_N)
        mask_n = offsets_n < context_len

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
        key_scales = tl.load(
            key_qparams,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        key_zeros = tl.load(
            key_qparams + stride_kqp,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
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
        value_scales = tl.load(
            value_qparams,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        value_zeros = tl.load(
            value_qparams + stride_vqp,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        value_block = tl.load(value_ptrs, mask=mask_n[:, None], other=0).to(tl.float32)
        value_block = (value_block - value_zeros[:, None]) * value_scales[:, None]
        accumulator += tl.sum(probabilities[:, None] * value_block, axis=0)
        running_max = new_max
        running_sum = new_sum

    safe_sum = tl.where(running_sum > 0.0, running_sum, 1.0)
    output = accumulator / safe_sum
    output_ptrs = (
        out_ptr + batch_idx * stride_ob + q_head_idx * stride_oh + offsets_d * stride_od
    )
    tl.store(output_ptrs, output.to(out_ptr.dtype.element_ty))


def paged_decode_int8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_qparams: torch.Tensor,
    v_qparams: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
    *,
    max_context_len: int | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """在 tile 内反量化 INT8 K/V 并完成 paged decode。

    ``max_context_len`` 是 runner 已知的 host-side batch 元数据。提供它时，默认
    路由会在长上下文、CTA 数不足的 eager decode 上选择 split-K；不提供时固定
    single-kernel，避免为设备 ``context_lens`` 做 host 同步。传入
    ``num_splits`` 可强制某一路径用于可复现 benchmark 或 CUDA graph capture。
    """
    tensors = (
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        block_tables,
        context_lens,
    )
    if not q.is_cuda or any(tensor.device != q.device for tensor in tensors):
        raise ValueError("paged INT8 decode 的全部输入必须位于同一 CUDA device")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("q 只支持 FP16/BF16")
    if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
        raise TypeError("K/V payload 必须为 torch.uint8，拒绝 signed torch.int8")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("K/V payload 必须同 shape 且为四维")
    expected_qparams_shape = tuple(k_cache.shape[:-1]) + (2,)
    if (
        tuple(k_qparams.shape) != expected_qparams_shape
        or tuple(v_qparams.shape) != expected_qparams_shape
    ):
        raise ValueError("K/V qparams shape 必须等于 payload.shape[:-1] + (2,)")
    if k_qparams.dtype != q.dtype or v_qparams.dtype != q.dtype:
        raise TypeError("K/V qparams dtype 必须跟随 q")
    if (
        not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
        or not k_qparams.is_contiguous()
        or not v_qparams.is_contiguous()
    ):
        raise ValueError("K/V payload 与 qparams 必须连续")
    if q.ndim != 3 or q.shape[-1] != k_cache.shape[-1]:
        raise ValueError("q 必须为 [batch, q_heads, head_dim] 并匹配 cache")

    batch, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim 必须是 2 的幂")
    if num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads 必须是 num_kv_heads 的整数倍")
    if (
        block_tables.dtype != torch.int32
        or block_tables.ndim != 2
        or block_tables.shape[0] != batch
        or block_tables.stride(1) != 1
    ):
        raise ValueError("block_tables 必须为按行连续的 [batch, max_blocks] int32")
    if (
        context_lens.dtype != torch.int32
        or context_lens.ndim != 1
        or context_lens.numel() != batch
    ):
        raise ValueError("context_lens 必须为 [batch] int32")

    block_n = min(64, block_size)
    if block_size % block_n:
        raise ValueError("block_size 必须能被 decode tile 整除")
    if max_context_len is not None and max_context_len < 1:
        raise ValueError("max_context_len 必须为正整数")
    if num_splits is not None and num_splits < 1:
        raise ValueError("num_splits 必须 >= 1")
    if scale is None:
        scale = head_dim**-0.5

    # Never derive this from context_lens.max().item(): that would synchronize
    # every layer and is illegal while CUDA graph capture is active.
    if num_splits is None:
        num_splits = (
            auto_int8_decode_num_splits(max_context_len, num_q_heads, batch)
            if max_context_len is not None
            else 1
        )
    if num_splits > 1:
        if max_context_len is None:
            raise ValueError("split-K decode 需要 runner 提供 max_context_len")
        return paged_decode_int8_splitk(
            q,
            k_cache,
            v_cache,
            k_qparams,
            v_qparams,
            block_tables,
            context_lens,
            max_context_len=max_context_len,
            num_splits=num_splits,
            scale=scale,
        )

    output = torch.empty_like(q)
    _paged_decode_int8_kernel[(batch, num_q_heads)](
        q,
        k_cache,
        v_cache,
        k_qparams,
        v_qparams,
        output,
        block_tables,
        context_lens,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        k_qparams.stride(0),
        k_qparams.stride(1),
        k_qparams.stride(2),
        k_qparams.stride(3),
        v_qparams.stride(0),
        v_qparams.stride(1),
        v_qparams.stride(2),
        v_qparams.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_tables.stride(0),
        num_kv_heads,
        num_q_heads,
        scale,
        BLOCK_SIZE=block_size,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=DECODE_NUM_WARPS,
    )
    return output
