"""极小 scale 与跨层分数累加的数值边界。

两条都不是舍入误差，而是溢出后再 clamp 造成的定性错误：``1/scale`` 溢出成 Inf 时
非零小值被推到满幅、``0 * Inf`` 的 NaN 被 clamp 折成负满幅；跨层 ``atomic_add``
溢出成 Inf 后，PagedEviction 用来排序的分数页整块失去序关系。
"""

import pytest
import torch

from operators.fused_quant.cuda import fp8_quant_per_token as cuda_fp8_quant
from operators.fused_quant.cuda import quant_per_token as cuda_int8_quant
from operators.fused_quant.pytorch.baseline import quantize_per_token_ref
from operators.fused_quant.triton import fp8_quant_per_token as triton_fp8_quant
from operators.fused_quant.triton import quant_per_token as triton_int8_quant
from operators.kv_cache.triton import store_kvcache

pytestmark = pytest.mark.gpu

_SYM_MAX = 127.0
_FP8_MAX = 448.0

# BF16 的 subnormal 区间：absmax ~1e-38 时 scale ~7.9e-41，FP32 倒数 ~1.3e40 溢出成 Inf。
_SUBNORMAL_ROW = [0.0, 1e-38, 1e-40, -1e-39]


def _row(dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor([_SUBNORMAL_ROW], device="cuda", dtype=dtype)


@pytest.mark.parametrize("quant", [triton_int8_quant, cuda_int8_quant, quantize_per_token_ref])
def test_int8_per_token_survives_subnormal_scale(quant) -> None:
    """三条 INT8 路径在 subnormal 行上都必须等于 ``round(127 * x / absmax)``。

    期望值直接由定义算出（不复用任一 backend 的 helper）：绝对值最大的元素落在满幅，
    比它小两个数量级的元素只能占几个 LSB，零元素必须仍是零。
    """
    row = _row(torch.bfloat16)
    values = row.float()
    absmax = values.abs().amax()
    expected = torch.round(values / absmax * _SYM_MAX).to(torch.int8)
    assert expected.flatten().tolist() == [0, 127, 1, -13], expected

    q, scale = quant(row)

    assert q.flatten().tolist() == expected.flatten().tolist(), (
        f"倒数溢出被 clamp 掩盖：实际 {q.flatten().tolist()}，期望 {expected.flatten().tolist()}"
    )
    torch.testing.assert_close(scale.float(), (absmax / _SYM_MAX).reshape(1))


@pytest.mark.parametrize("quant", [triton_fp8_quant, cuda_fp8_quant])
def test_fp8_per_token_survives_subnormal_scale(quant) -> None:
    """FP8 路径同理；判据放在 FP8 网格上，只要求量化前的比值正确。"""
    row = _row(torch.bfloat16)
    values = row.float()
    absmax = values.abs().amax()
    target = values / absmax * _FP8_MAX

    q, scale = quant(row)
    got = q.float()

    assert got.flatten()[0].item() == 0.0, f"零元素被 0*Inf 的 NaN 折成 {got.flatten()[0].item()}"
    assert got.flatten()[1].item() == _FP8_MAX
    # 其余元素只允许 FP8 E4M3 的网格误差（相对步长 1/16），不允许被推到满幅。
    torch.testing.assert_close(got, target, rtol=0.07, atol=0.0)
    torch.testing.assert_close(scale.float(), (absmax / _FP8_MAX).reshape(1))


def test_cross_layer_score_sum_saturates_instead_of_overflowing() -> None:
    """单层分数已饱和到 FLT_MAX 时，跨层累加必须停在 FLT_MAX 而不是变成 Inf。

    key 全零、value 取 BF16 最大值构造出分母趋零的分数；这是有限输入，累加结果
    却会越过 FP32 上界。分数页是持久化的驱逐依据，Inf 会让 argsort 失去序关系。
    """
    blocks, block_size, heads, dim = 2, 16, 2, 8
    dtype = torch.bfloat16
    key = torch.zeros(1, heads, dim, device="cuda", dtype=dtype)
    value = torch.full((1, heads, dim), torch.finfo(dtype).max, device="cuda", dtype=dtype)
    k_cache = torch.zeros(blocks, block_size, heads, dim, device="cuda", dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    slots = torch.tensor([0], device="cuda", dtype=torch.int32)
    score_sum = torch.zeros(blocks, block_size, heads, device="cuda", dtype=torch.float32)

    fp32_max = torch.finfo(torch.float32).max
    for layer_id in range(4):
        store_kvcache(key, value, k_cache, v_cache, slots, score_sum, layer_id=layer_id)
        observed = score_sum[0, 0]
        assert torch.isfinite(observed).all(), f"layer {layer_id} 后分数页出现 Inf：{observed.tolist()}"
        torch.testing.assert_close(
            observed, torch.full_like(observed, fp32_max), rtol=0.0, atol=0.0
        )
