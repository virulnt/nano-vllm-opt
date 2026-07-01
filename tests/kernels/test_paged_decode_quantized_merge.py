"""split-K 部分结果单核归并的数值测试（T6，spec §3.5）。

oracle 是本文件独立写的 PyTorch log-sum-exp 归并公式，不复用
`paged_decode_quantized_merge.py` 的 Triton kernel，也不复用改前那份已被替换掉的
PyTorch 实现字面代码（`.claude/rules/kernels.md` 的 oracle 独立性）。
"""

import pytest
import torch

from operators.mini_flash_attention.triton.paged_decode_quantized import MAX_SPLITS
from operators.mini_flash_attention.triton.paged_decode_quantized_merge import (
    merge_paged_decode_quantized_splits,
)

pytestmark = pytest.mark.gpu


def _reference_merge(partial_out: torch.Tensor, partial_lse: torch.Tensor) -> torch.Tensor:
    """独立写的 log-sum-exp 归并：m = max_s L_s；w_s = exp(L_s - m)；O = sum w_s O_s / sum w_s。"""
    m = partial_lse.amax(dim=1, keepdim=True)  # (batch, 1, heads)
    weights = torch.exp(partial_lse - m)  # (batch, splits, heads)
    denom = weights.sum(dim=1)  # (batch, heads)
    weighted = (weights.unsqueeze(-1) * partial_out.float()).sum(dim=1)  # (batch, heads, head_dim)
    return (weighted / denom.unsqueeze(-1)).to(partial_out.dtype)


def _make_inputs(batch, splits, num_q_heads, head_dim, dtype, seed, empty_ratio=0.0):
    torch.manual_seed(seed)
    partial_out = torch.randn(
        batch, splits, num_q_heads, head_dim, dtype=dtype, device="cuda"
    )
    partial_lse = torch.randn(batch, splits, num_q_heads, device="cuda") * 4.0
    if empty_ratio > 0:
        empty_mask = torch.rand(batch, splits, num_q_heads, device="cuda") < empty_ratio
        partial_lse = torch.where(
            empty_mask, torch.full_like(partial_lse, -1e38), partial_lse
        )
        partial_out = torch.where(empty_mask.unsqueeze(-1), torch.zeros_like(partial_out), partial_out)
    return partial_out, partial_lse


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [2, 4, 8])
@pytest.mark.parametrize("batch", [1, 4, 8, 16])
def test_merge_matches_reference_across_batch_and_splits(dtype, splits, batch):
    """splits∈{2,4,8}×batch∈{1,4,8,16}：覆盖 §7 T6 验收矩阵的 batch/splits 维。"""
    num_q_heads, head_dim = 8, 64
    partial_out, partial_lse = _make_inputs(
        batch, splits, num_q_heads, head_dim, dtype, seed=batch * 100 + splits
    )

    expected = _reference_merge(partial_out, partial_lse)
    actual = merge_paged_decode_quantized_splits(partial_out, partial_lse)

    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    error = (actual.float() - expected.float()).abs().max().item()
    assert error < tolerance
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("splits", [2, 4, 8])
def test_merge_all_empty_splits_output_zero_no_nan(splits):
    """全部 split 皆空（-1e38 哨兵）：m=-1e38，各权重 exp(0)=1，输出恒为 0。

    这是回归保护（锁住改前 PyTorch 归并的既有行为），不是新增语义——初稿曾误判
    改前会产出 NaN，v2 已订正（spec §3.5）。哨兵必须仍是 -1e38（有限值），若被
    误改成真 -inf 会在这里产出 NaN，触发失败。
    """
    batch, num_q_heads, head_dim = 3, 4, 64
    partial_out = torch.zeros(batch, splits, num_q_heads, head_dim, device="cuda", dtype=torch.float16)
    partial_lse = torch.full((batch, splits, num_q_heads), -1e38, device="cuda")

    actual = merge_paged_decode_quantized_splits(partial_out, partial_lse)

    assert torch.isfinite(actual).all()
    assert torch.equal(actual, torch.zeros_like(actual))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_merge_partial_empty_splits_matches_reference(dtype):
    """部分 split 为空（真实 -1e38 哨兵与正常值混合），其余仍正常参与归并。"""
    batch, splits, num_q_heads, head_dim = 6, 8, 4, 64
    partial_out, partial_lse = _make_inputs(
        batch, splits, num_q_heads, head_dim, dtype, seed=17, empty_ratio=0.4
    )

    expected = _reference_merge(partial_out, partial_lse)
    actual = merge_paged_decode_quantized_splits(partial_out, partial_lse)

    tolerance = 8e-3 if dtype == torch.float16 else 4e-2
    error = (actual.float() - expected.float()).abs().max().item()
    assert error < tolerance
    assert torch.isfinite(actual).all()


def test_merge_rejects_splits_beyond_max_splits():
    """本核未覆盖 splits > MAX_SPLITS：显式报错，不做静默截断。"""
    batch, num_q_heads, head_dim = 2, 4, 64
    partial_out = torch.zeros(
        batch, MAX_SPLITS + 1, num_q_heads, head_dim, device="cuda", dtype=torch.float16
    )
    partial_lse = torch.zeros(batch, MAX_SPLITS + 1, num_q_heads, device="cuda")

    with pytest.raises(ValueError, match="MAX_SPLITS"):
        merge_paged_decode_quantized_splits(partial_out, partial_lse)


def test_merge_rejects_mismatched_shapes_and_dtype():
    partial_out = torch.zeros(2, 4, 4, 64, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="partial_lse"):
        merge_paged_decode_quantized_splits(
            partial_out, torch.zeros(2, 3, 4, device="cuda")
        )
    with pytest.raises(TypeError, match="float32"):
        merge_paged_decode_quantized_splits(
            partial_out, torch.zeros(2, 4, 4, device="cuda", dtype=torch.float16)
        )
