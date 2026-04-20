"""SmoothQuant 纯函数层：scale 公式、RMSNorm→Linear 折叠等价性与校准 manifest。

全部在 CPU 上跑。折叠等价性是整个 Task 3 的地基：只要
`(RMSNorm(x)·gamma) @ W.T` 在折叠前后不等，后面所有 PPL 数字都失去意义，
所以这里用手算参考和端到端数值对照两种方式各钉一遍。

运行: pytest tests/test_smoothquant.py -v
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from myvllm.quant.artifact import (
    CalibrationManifest,
    QuantConfigError,
)
from myvllm.quant.smoothquant import (
    QUANTIZED_LINEARS,
    SMOOTH_GROUPS,
    build_calibration_manifest,
    compute_group_weight_absmax,
    compute_smooth_scale,
    fold_rmsnorm_linears,
    quantize_weight_per_channel,
)


def _rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Qwen3 的 RMSNorm 语义，写在测试里做独立参照，不引用被测代码路径。"""
    x32 = x.float()
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    return (x32 * torch.rsqrt(var + eps)).to(x.dtype) * gamma


def test_standard_smooth_groups_exclude_output_projections():
    """标准离线 fold 只允许有前置 RMSNorm 的 QKV 与 FFN 第一层。"""
    assert tuple(SMOOTH_GROUPS) == ("attn", "mlp")
    assert "mlp.down_proj" in QUANTIZED_LINEARS


def test_recover_reference_scale_reproduces_reference_norm():
    """参考 checkpoint 的 norm 比值应能让我们的 fold 逐位复现其 norm。"""
    from scripts.quantize_w8a8 import recover_reference_scale

    source = torch.tensor([1.0, 1.5, 0.75], dtype=torch.bfloat16)
    reference = torch.tensor([0.5, 3.0, 0.25], dtype=torch.bfloat16)
    scale = recover_reference_scale(source, reference)
    weight = torch.ones(2, 3, dtype=torch.bfloat16)

    fold_rmsnorm_linears(source, [weight], scale)

    assert torch.equal(source, reference)


def test_recover_reference_scale_rejects_invalid_norms():
    from scripts.quantize_w8a8 import recover_reference_scale

    with pytest.raises(ValueError):
        recover_reference_scale(torch.ones(3), torch.ones(2))
    with pytest.raises(ValueError):
        recover_reference_scale(torch.ones(3), torch.tensor([1.0, 0.0, 1.0]))


# --- compute_smooth_scale ------------------------------------------------------


def test_compute_smooth_scale_matches_hand_reference():
    """s_j = act_j^alpha / weight_j^(1-alpha)，逐元素手算对照。"""
    act = torch.tensor([4.0, 1.0, 16.0])
    weight = torch.tensor([2.0, 8.0, 1.0])
    scale = compute_smooth_scale(act, weight, alpha=0.5)

    expected = act.pow(0.5) / weight.pow(0.5)
    assert torch.allclose(scale, expected, rtol=1e-6)


def test_compute_smooth_scale_alpha_zero_and_one_are_the_documented_extremes():
    """alpha=0 -> s=1/w（难度全留给激活）；alpha=1 -> s=act（难度全推给权重）。"""
    act = torch.tensor([4.0, 9.0])
    weight = torch.tensor([2.0, 3.0])

    assert torch.allclose(compute_smooth_scale(act, weight, alpha=0.0), 1.0 / weight)
    assert torch.allclose(compute_smooth_scale(act, weight, alpha=1.0), act)


def test_compute_smooth_scale_uses_llmcompressor_exponents():
    """非 0.5 点锁定 llm-compressor 的 ``x^alpha / w^(1-alpha)`` 指数。"""
    torch.manual_seed(0)
    act = torch.rand(64) * 10 + 0.1
    weight = torch.rand(64) * 10 + 0.1

    expected = (act.pow(0.75) / weight.pow(0.25)).clamp(min=1e-5)
    assert torch.allclose(
        compute_smooth_scale(act, weight, alpha=0.75), expected, rtol=1e-6
    )


def test_compute_smooth_scale_clamps_degenerate_inputs():
    """零激活/零权重通道不能产生 0、inf 或 NaN——它会直接毁掉整列。"""
    act = torch.tensor([0.0, 1.0, 0.0])
    weight = torch.tensor([1.0, 0.0, 0.0])
    scale = compute_smooth_scale(act, weight, alpha=0.5, eps=1e-5)

    assert torch.isfinite(scale).all()
    assert bool((scale > 0).all())


def test_compute_smooth_scale_is_float32_regardless_of_input_dtype():
    """scale 一律在 FP32 上算：BF16 只有 8 位尾数，幂运算会把误差放大回权重里。"""
    act = torch.tensor([4.0, 9.0], dtype=torch.bfloat16)
    weight = torch.tensor([2.0, 3.0], dtype=torch.bfloat16)
    assert compute_smooth_scale(act, weight, alpha=0.5).dtype == torch.float32


@pytest.mark.parametrize("alpha", [-0.01, 1.01, float("nan")])
def test_compute_smooth_scale_rejects_alpha_out_of_range(alpha):
    act = torch.ones(3)
    with pytest.raises(QuantConfigError):
        compute_smooth_scale(act, act, alpha=alpha)


def test_compute_smooth_scale_rejects_shape_mismatch():
    with pytest.raises(QuantConfigError):
        compute_smooth_scale(torch.ones(4), torch.ones(5), alpha=0.5)


def test_compute_smooth_scale_rejects_non_1d():
    with pytest.raises(QuantConfigError):
        compute_smooth_scale(torch.ones(2, 3), torch.ones(2, 3), alpha=0.5)


def test_compute_smooth_scale_rejects_non_finite_stats():
    """校准统计里混进 inf/NaN 说明前面的 hook 已经坏了，不能顺着往下算。"""
    act = torch.tensor([1.0, float("inf")])
    with pytest.raises(QuantConfigError):
        compute_smooth_scale(act, torch.ones(2), alpha=0.5)


# --- compute_group_weight_absmax ----------------------------------------------


def test_compute_group_weight_absmax_takes_max_over_whole_group():
    """q/k/v 共享输入，必须先合并再取列 absmax，否则三者会得到不同 scale。"""
    a = torch.tensor([[1.0, -5.0], [2.0, 0.0]])
    b = torch.tensor([[-9.0, 1.0]])
    absmax = compute_group_weight_absmax([a, b])
    assert torch.allclose(absmax, torch.tensor([9.0, 5.0]))


def test_compute_group_weight_absmax_rejects_mismatched_input_dim():
    with pytest.raises(QuantConfigError):
        compute_group_weight_absmax([torch.ones(2, 3), torch.ones(2, 4)])


def test_compute_group_weight_absmax_rejects_empty_group():
    with pytest.raises(QuantConfigError):
        compute_group_weight_absmax([])


# --- fold_rmsnorm_linears ------------------------------------------------------


def test_fold_preserves_layer_output():
    """折叠等价性：`(RMSNorm(x)·gamma) @ W.T` 在折叠前后必须一致。

    这是 Task 3 的地基。折叠只是把同一个对角矩阵在 norm 与 Linear 之间搬家，
    数学上恒等；这里允许的只有浮点舍入级别的偏差。
    """
    torch.manual_seed(0)
    k, n = 64, 32
    x = torch.randn(8, k)
    gamma = torch.rand(k) + 0.5
    w1 = torch.randn(n, k) * 0.2
    w2 = torch.randn(n, k) * 0.2

    before1 = _rms_norm(x, gamma) @ w1.T
    before2 = _rms_norm(x, gamma) @ w2.T

    scale = torch.rand(k) * 3 + 0.25
    fold_rmsnorm_linears(gamma, [w1, w2], scale)

    after1 = _rms_norm(x, gamma) @ w1.T
    after2 = _rms_norm(x, gamma) @ w2.T

    assert torch.allclose(before1, after1, rtol=1e-5, atol=1e-5)
    assert torch.allclose(before2, after2, rtol=1e-5, atol=1e-5)


def test_fold_applies_the_documented_transform():
    """gamma' = gamma / s；W'[:, j] = W[:, j] * s[j]。"""
    gamma = torch.tensor([2.0, 4.0])
    w = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    scale = torch.tensor([2.0, 0.5])

    fold_rmsnorm_linears(gamma, [w], scale)

    assert torch.allclose(gamma, torch.tensor([1.0, 8.0]))
    assert torch.allclose(w, torch.tensor([[2.0, 0.5], [4.0, 1.0]]))


def test_fold_is_in_place_and_keeps_dtype():
    """就地改写且保持 checkpoint dtype：导出侧靠这一点避免多留一份 FP32 副本。"""
    gamma = torch.ones(4, dtype=torch.bfloat16)
    w = torch.ones(3, 4, dtype=torch.bfloat16)
    gamma_ref, w_ref = gamma, w

    fold_rmsnorm_linears(gamma, [w], torch.rand(4) + 0.5)

    assert gamma is gamma_ref and w is w_ref
    assert gamma.dtype == torch.bfloat16 and w.dtype == torch.bfloat16


def test_fold_reduces_activation_dynamic_range():
    """折叠的目的：把激活的列间幅度差压下来。压不下来就说明 scale 用反了方向。"""
    torch.manual_seed(0)
    k, n = 32, 16
    gamma = torch.ones(k)
    w = torch.randn(n, k) * 0.2
    x = torch.randn(64, k) * 0.1
    x[:, 3] *= 60.0  # 固定通道离群

    act_absmax = _rms_norm(x, gamma).abs().amax(dim=0)
    before_spread = float(act_absmax.max() / act_absmax.median())

    scale = compute_smooth_scale(
        act_absmax, compute_group_weight_absmax([w]), alpha=0.5
    )
    fold_rmsnorm_linears(gamma, [w], scale)

    after = _rms_norm(x, gamma).abs().amax(dim=0)
    assert float(after.max() / after.median()) < before_spread


def test_fold_rejects_shape_mismatch():
    with pytest.raises(QuantConfigError):
        fold_rmsnorm_linears(torch.ones(4), [torch.ones(3, 5)], torch.ones(4))
    with pytest.raises(QuantConfigError):
        fold_rmsnorm_linears(torch.ones(4), [torch.ones(3, 4)], torch.ones(5))


def test_fold_rejects_non_positive_scale():
    """s 必须为正：负值会翻转符号，0 会让 gamma 变 inf。"""
    with pytest.raises(QuantConfigError):
        fold_rmsnorm_linears(
            torch.ones(3), [torch.ones(2, 3)], torch.tensor([1.0, 0.0, 1.0])
        )


# --- quantize_weight_per_channel ----------------------------------------------


def test_quantize_weight_per_channel_matches_runtime_contract():
    """必须与 runtime 的 `quant_per_channel()` 逐位一致，且 scale 落 FP16。"""
    from myvllm.layers.quant import quant_per_channel

    torch.manual_seed(0)
    w = torch.randn(8, 32) * 0.3
    q, scale = quantize_weight_per_channel(w)
    q_ref, scale_ref = quant_per_channel(w)

    assert q.dtype == torch.int8 and scale.dtype == torch.float16
    assert torch.equal(q, q_ref) and torch.equal(scale, scale_ref)


def test_quantize_weight_per_channel_round_trip_error_is_bounded():
    torch.manual_seed(0)
    w = torch.randn(16, 64) * 0.25
    q, scale = quantize_weight_per_channel(w)
    dequant = q.float() * scale.float()[:, None]
    rel = (dequant - w).norm() / w.norm()
    assert rel < 0.01, f"rel {rel:.5f}"


def test_quantize_weight_per_channel_rejects_non_2d():
    with pytest.raises(QuantConfigError):
        quantize_weight_per_channel(torch.ones(4))


# --- build_calibration_manifest ------------------------------------------------


def test_build_calibration_manifest_round_trips():
    manifest = build_calibration_manifest(
        method="smoothquant",
        alpha=0.5,
        dataset_name="wikitext2-train",
        dataset_fingerprint="b" * 64,
        num_samples=512,
        seq_len=512,
        seed=1234,
        source_model="Qwen3-4B",
        source_revision="deadbeef",
    )
    assert isinstance(manifest, CalibrationManifest)
    assert CalibrationManifest.from_json(manifest.to_json()) == manifest


def test_build_calibration_manifest_rejects_bad_alpha():
    with pytest.raises(QuantConfigError):
        build_calibration_manifest(
            method="smoothquant",
            alpha=1.5,
            dataset_name="wikitext2-train",
            dataset_fingerprint="b" * 64,
            num_samples=8,
            seq_len=8,
            seed=0,
            source_model="m",
            source_revision="r",
        )


def test_build_calibration_manifest_timestamp_has_timezone():
    manifest = build_calibration_manifest(
        method="smoothquant",
        alpha=0.5,
        dataset_name="wikitext2-train",
        dataset_fingerprint="c" * 64,
        num_samples=1,
        seq_len=1,
        seed=0,
        source_model="m",
        source_revision="r",
    )
    from datetime import datetime

    assert datetime.fromisoformat(manifest.created_at).tzinfo is not None
