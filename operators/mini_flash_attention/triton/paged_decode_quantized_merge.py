"""Split-K 部分结果的单核 log-sum-exp 归并。

```text
partial_out [batch, splits, q_heads, head_dim]  q.dtype
partial_lse [batch, splits, q_heads]            float32
        |  一个 Triton kernel，grid = (batch, q_heads)
out         [batch, q_heads, head_dim]          q.dtype
```

数学与 `paged_decode_quantized_splitk.py` 里此前的 PyTorch 归并逐式等价：

```text
m = max_s L_s
w_s = exp(L_s - m)          非空 split 之间正常竞争
O = sum_s w_s O_s / sum_s w_s
```

`splits <= MAX_SPLITS`（复用 `paged_decode_quantized.MAX_SPLITS`，定义在那里而非
`paged_decode_quantized_splitk.py` 是为了避免两个 split-K 相关模块间的循环
import——`splitk.py` 要导入本模块的归并函数，本模块与它又都要用这个常量）、
`head_dim` 是 2 的幂，因此单 program 一次性 `tl.load` 全部 `[MAX_SPLITS, HEAD_DIM]`，
不需要循环或第二次归约。

空 split 的哨兵沿用 `paged_decode_quantized_splitk.py` 写出的 **`-1e38`**（有限值，
不是 `-inf`）：`partial_lse` 里这些槽位已经是真实数据，本核按普通值参与
`tl.max`/`exp`，不做特殊分支。全部 split 皆空时 `m=-1e38`，各权重
`exp(0)=1`，归一化后每个 split 权重 `1/num_splits`、`partial_out` 全 0，
故整体输出为 0——与改前的 PyTorch 归并行为相同（不是新增语义，是回归保护）。

`MAX_SPLITS` 与 `num_splits` 之间的 padding（`split_offsets >= num_splits` 的槽位）
用 `-inf` 屏蔽——这是"这个 split 槽位不存在"的数组填充手法，与上面"这个 split
存在但为空"的 `-1e38` 业务哨兵是两回事，不冲突。
"""

import torch
import triton
import triton.language as tl

from .paged_decode_quantized import MAX_SPLITS


@triton.jit
def _merge_splits_kernel(
    partial_out_ptr,  # (batch, splits, q_heads, head_dim) q.dtype
    partial_lse_ptr,  # (batch, splits, q_heads) fp32
    out_ptr,  # (batch, q_heads, head_dim) q.dtype
    stride_pob,
    stride_pos,
    stride_poh,
    stride_pod,
    stride_plb,
    stride_pls,
    stride_plh,
    stride_ob,
    stride_oh,
    stride_od,
    num_splits,
    HEAD_DIM: tl.constexpr,
    MAX_SPLITS_PADDED: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)

    split_offsets = tl.arange(0, MAX_SPLITS_PADDED)
    split_mask = split_offsets < num_splits

    lse_ptrs = (
        partial_lse_ptr
        + batch_idx * stride_plb
        + split_offsets * stride_pls
        + q_head_idx * stride_plh
    )
    # other=-inf：填充「这个 split 槽位不存在」（num_splits 以外），与业务哨兵
    # -1e38（真实写出的空 split LSE，见模块 docstring）是两个层面。
    lse = tl.load(lse_ptrs, mask=split_mask, other=float("-inf"))

    m = tl.max(lse, axis=0)
    weights = tl.where(split_mask, tl.exp(lse - m), 0.0)
    denom = tl.sum(weights, axis=0)

    offsets_d = tl.arange(0, HEAD_DIM)
    out_ptrs = (
        partial_out_ptr
        + batch_idx * stride_pob
        + split_offsets[:, None] * stride_pos
        + q_head_idx * stride_poh
        + offsets_d[None, :] * stride_pod
    )
    partial = tl.load(out_ptrs, mask=split_mask[:, None], other=0.0).to(tl.float32)
    accumulator = tl.sum(weights[:, None] * partial, axis=0)
    output = accumulator / denom

    dst_ptrs = (
        out_ptr + batch_idx * stride_ob + q_head_idx * stride_oh + offsets_d * stride_od
    )
    tl.store(dst_ptrs, output.to(out_ptr.dtype.element_ty))


def merge_paged_decode_quantized_splits(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
) -> torch.Tensor:
    """单核归并 split-K 的部分输出，替代 PyTorch 侧的多次 ATen launch。

    Args:
        partial_out: ``(batch, splits, q_heads, head_dim)``，q 的 dtype。
        partial_lse: ``(batch, splits, q_heads)``，float32。

    Returns:
        ``(batch, q_heads, head_dim)``，与 ``partial_out`` 同 dtype。

    Raises:
        ValueError: shape 不匹配，或 ``splits`` 超出 ``MAX_SPLITS``（该场景本核
            未覆盖，不做静默截断，调用方应改用单核路径或提高 ``MAX_SPLITS``）。
    """
    if partial_out.ndim != 4 or partial_lse.ndim != 3:
        raise ValueError("partial_out 必须为 4 维、partial_lse 必须为 3 维")
    batch, num_splits, num_q_heads, head_dim = partial_out.shape
    if tuple(partial_lse.shape) != (batch, num_splits, num_q_heads):
        raise ValueError("partial_lse shape 必须为 (batch, splits, q_heads)")
    if partial_lse.dtype != torch.float32:
        raise TypeError("partial_lse 必须为 float32")
    if head_dim & (head_dim - 1):
        raise ValueError("head_dim 必须是 2 的幂")
    if num_splits > MAX_SPLITS:
        raise ValueError(
            f"num_splits={num_splits} 超出 MAX_SPLITS={MAX_SPLITS}，本归并核未覆盖"
        )
    if not partial_out.is_cuda or partial_lse.device != partial_out.device:
        raise ValueError("partial_out/partial_lse 必须位于同一 CUDA device")

    out = torch.empty(
        batch, num_q_heads, head_dim, dtype=partial_out.dtype, device=partial_out.device
    )
    if batch == 0 or num_q_heads == 0:
        return out

    _merge_splits_kernel[(batch, num_q_heads)](
        partial_out,
        partial_lse,
        out,
        partial_out.stride(0), partial_out.stride(1), partial_out.stride(2), partial_out.stride(3),
        partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        num_splits,
        HEAD_DIM=head_dim,
        MAX_SPLITS_PADDED=triton.next_power_of_2(MAX_SPLITS),
        num_warps=4,
    )
    return out
