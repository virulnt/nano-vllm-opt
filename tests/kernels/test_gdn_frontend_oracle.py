"""GDN decode frontend 独立 oracle 的自证与生产兼容性对照（计划 T0）。

对照 `.superpowers/specs/2026-09-09-gdn-decode-frontend-fusion-plan.md` §3.2 的四层
数值测试：FP64 显式点积定位 accumulation 误差、独立 PyTorch oracle、生产 `_causal_conv`
兼容性对照、FLA recurrence 消费两套 QKV。本文件在 CUDA kernel 存在之前就要能独立跑通，
它冻结的门限是 T3 的验收依据，不随 kernel 实现调整。

## 冻结门限（2026-09-09 实测，RTX 4070 SUPER sm_89 / torch 2.10.0+cu128 / FLA 0.5.2）

| 比较 | 门限 | 实测 |
| --- | --- | --- |
| conv state 移位 vs 生产 | 逐位一致 | 逐位一致 |
| frontend 输出 vs 生产 `_causal_conv` | BF16 网格步 ≤ 1 | 0（B=1..64，4 seed） |
| FP32 累加 vs FP64 累加（舍回 BF16） | BF16 网格步 ≤ 1 | ≤ 1 |
| 有限值聚合 | 相对 L2 ≤ 1e-3 | 0.0 |
| NaN/Inf | 位置分类逐元素一致，不比较数值 | 一致 |
| FLA grouped Q/K vs repeat_interleave | 输出与 final state 逐位一致 | 逐位一致（256 步） |

允许 1 步而不是要求逐位，是因为 FP32 与 FP64 累加在舍回 BF16 后实测已相差 1 步：CUDA 侧
换成 FMA 链后同样只能保证这个量级。近零值不单独用相对误差判定——网格步数判据本身就是
以绝对网格间距度量的，`1e-3` 的相对 L2 只作聚合兜底。
"""

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from myvllm.models.qwen3_5 import Qwen3_5GatedDeltaNet
from myvllm.utils.context import reset_context, set_context
from tests.helpers.gdn_frontend_oracle import (
    QWEN35_4B_GEOMETRY,
    GdnFrontendGeometry,
    bf16_grid_steps,
    causal_conv_update_qkv_ref,
    conv_accumulator_ref,
    conv_state_next_ref,
    split_grouped_qkv,
)

pytestmark = pytest.mark.gpu

GRID_STEP_TOL = 1
RELATIVE_L2_TOL = 1e-3
KERNEL_WIDTH = 4
MODEL_ROOT = Path(os.path.expanduser("~/huggingface"))


def _make_gdn(geometry: GdnFrontendGeometry, weight: torch.Tensor, capacity: int, device: str):
    """构造仅供 `_causal_conv` 使用的最小 GDN 模块，绕开 ColumnParallelLinear 的进程组依赖。"""
    module = object.__new__(Qwen3_5GatedDeltaNet)
    nn.Module.__init__(module)
    module.conv_dim = geometry.conv_dim
    module.conv_kernel_size = weight.shape[1]
    module.conv1d = nn.Conv1d(
        geometry.conv_dim, geometry.conv_dim, weight.shape[1], groups=geometry.conv_dim, bias=False
    ).to(device=device, dtype=weight.dtype)
    with torch.no_grad():
        module.conv1d.weight.copy_(weight.unsqueeze(1))
    module.conv1d.weight.requires_grad_(False)
    module.conv_state_cache = torch.zeros(
        capacity, geometry.conv_dim, weight.shape[1], device=device, dtype=weight.dtype
    )
    return module


def _run_production_decode(module, projected_qkv, conv_state, state_slots):
    """在 decode 语义（每序列 1 token）下跑生产 `_causal_conv`，返回输出与写回后的 state。"""
    module.conv_state_cache.copy_(conv_state)
    set_context(
        False,
        cu_seqlens_q=torch.arange(
            projected_qkv.shape[0] + 1, dtype=torch.int32, device=projected_qkv.device
        ),
        query_lengths=(1,) * projected_qkv.shape[0],
        state_slots=state_slots,
    )
    try:
        return module._causal_conv(projected_qkv), module.conv_state_cache.clone()
    finally:
        reset_context()


def _random_case(batch: int, geometry: GdnFrontendGeometry, seed: int, device: str = "cuda"):
    torch.manual_seed(seed)
    capacity = max(64, batch * 2)
    projected = torch.randn(batch, geometry.conv_dim, device=device, dtype=torch.bfloat16)
    conv_state = torch.randn(capacity, geometry.conv_dim, KERNEL_WIDTH, device=device, dtype=torch.bfloat16)
    weight = (
        torch.randn(geometry.conv_dim, KERNEL_WIDTH, device=device, dtype=torch.float32) * 0.5
    ).bfloat16()
    slots = torch.randperm(capacity, device=device)[:batch].to(torch.int64)
    return projected, conv_state, weight, slots


def _flatten(query, key, value):
    batch = query.shape[1]
    return torch.cat(
        (query.reshape(batch, -1), key.reshape(batch, -1), value.reshape(batch, -1)), dim=-1
    )


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32, 64])
def test_fp32_accumulator_stays_within_one_bf16_step_of_fp64(batch):
    """FP32 顺序累加相对 FP64 的误差在舍回 BF16 后不超过一格；这是 CUDA 侧的误差预算来源。"""
    geometry = QWEN35_4B_GEOMETRY
    projected, conv_state, weight, slots = _random_case(batch, geometry, seed=1000 + batch)

    accumulator_fp32 = conv_accumulator_ref(projected, conv_state, weight, slots)
    accumulator_fp64 = conv_accumulator_ref(projected, conv_state, weight, slots, dtype=torch.float64)

    steps = bf16_grid_steps(accumulator_fp32.bfloat16(), accumulator_fp64.bfloat16())
    assert int(steps.max()) <= GRID_STEP_TOL, f"FP32 累加偏离 FP64 达 {int(steps.max())} 格"


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 7, 8, 16, 32, 64])
@pytest.mark.parametrize("seed", [0, 1])
def test_oracle_matches_production_causal_conv_on_decode(batch, seed):
    """独立 oracle 与生产 `_causal_conv` 的 decode 分支在输出与写回 state 上一致。"""
    geometry = QWEN35_4B_GEOMETRY
    projected, conv_state, weight, slots = _random_case(batch, geometry, seed=7_000 * seed + batch)
    module = _make_gdn(geometry, weight, conv_state.shape[0], projected.device.type)

    production_output, production_state = _run_production_decode(module, projected, conv_state, slots)
    query, key, value, next_state = causal_conv_update_qkv_ref(projected, conv_state, weight, slots, geometry)

    steps = bf16_grid_steps(_flatten(query, key, value), production_output)
    assert int(steps.max()) <= GRID_STEP_TOL, f"frontend 输出偏离生产 {int(steps.max())} 格"
    reference = production_output.float()
    relative_l2 = float((_flatten(query, key, value).float() - reference).norm() / reference.norm())
    assert relative_l2 <= RELATIVE_L2_TOL

    # state 只是移位与拷贝，没有算术，必须逐位一致——1 格容差不适用于它。
    expected_state = conv_state.clone()
    expected_state.index_copy_(0, slots, next_state)
    assert torch.equal(expected_state, production_state)


def test_conv_state_shift_is_bitwise_exact_and_leaves_other_slots_untouched():
    geometry = QWEN35_4B_GEOMETRY
    projected, conv_state, _, slots = _random_case(4, geometry, seed=31337)

    next_state = conv_state_next_ref(projected, conv_state, slots)
    history = conv_state.index_select(0, slots)

    assert torch.equal(next_state[:, :, : KERNEL_WIDTH - 1], history[:, :, 1:])
    assert torch.equal(next_state[:, :, KERNEL_WIDTH - 1], projected)

    written = conv_state.clone()
    written.index_copy_(0, slots, next_state)
    untouched = torch.ones(conv_state.shape[0], dtype=torch.bool, device=conv_state.device)
    untouched[slots] = False
    assert torch.equal(written[untouched], conv_state[untouched])


def test_cancellation_history_produces_exact_zero_accumulator():
    """全相消的 tap 组合下 FP32 与 FP64 都必须给出精确 0，不能出现残差。"""
    geometry = GdnFrontendGeometry(2, 4, 8, 8)
    device = "cuda"
    weight = torch.tensor([[1.0, -1.0, 1.0, -1.0]], device=device, dtype=torch.bfloat16).repeat(
        geometry.conv_dim, 1
    )
    value = torch.randn(1, geometry.conv_dim, device=device, dtype=torch.bfloat16)
    conv_state = value.unsqueeze(-1).repeat(1, 1, KERNEL_WIDTH)
    slots = torch.zeros(1, dtype=torch.int64, device=device)

    accumulator = conv_accumulator_ref(value, conv_state, weight, slots)
    accumulator_fp64 = conv_accumulator_ref(value, conv_state, weight, slots, dtype=torch.float64)

    assert float(accumulator.abs().max()) == 0.0
    assert float(accumulator_fp64.abs().max()) == 0.0


@pytest.mark.parametrize("fill", [1e-38, 1e38, float("nan"), float("inf"), float("-inf")])
def test_nonfinite_and_extreme_inputs_match_production_classification(fill):
    """NaN/Inf 只比较分类与传播，不比较数值；有限值仍受网格步门限约束。"""
    geometry = QWEN35_4B_GEOMETRY
    _, _, weight, _ = _random_case(1, geometry, seed=555)
    device = weight.device.type
    conv_state = torch.full((4, geometry.conv_dim, KERNEL_WIDTH), fill, device=device, dtype=torch.bfloat16)
    projected = torch.full((1, geometry.conv_dim), fill, device=device, dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int64, device=device)
    module = _make_gdn(geometry, weight, conv_state.shape[0], device)

    production_output, _ = _run_production_decode(module, projected, conv_state, slots)
    query, key, value, _ = causal_conv_update_qkv_ref(projected, conv_state, weight, slots, geometry)
    oracle_output = _flatten(query, key, value)

    assert torch.equal(torch.isnan(oracle_output), torch.isnan(production_output))
    assert torch.equal(torch.isinf(oracle_output), torch.isinf(production_output))
    assert torch.equal(
        torch.signbit(oracle_output) & torch.isinf(oracle_output),
        torch.signbit(production_output) & torch.isinf(production_output),
    )
    finite = torch.isfinite(oracle_output) & torch.isfinite(production_output)
    if bool(finite.any()):
        steps = bf16_grid_steps(oracle_output, production_output)[finite]
        assert int(steps.max()) <= GRID_STEP_TOL


@pytest.mark.parametrize("fill", [2e38, 3e38])
@pytest.mark.parametrize("seed", [0, 1])
def test_fp32_product_overflow_is_the_only_divergence_from_production(fill, seed):
    """界定冻结门限之外的唯一分歧区：单个乘积溢出 FP32 时 FMA 与「先乘后加」才会分开。

    生产 `conv1d` 走 FMA，不舍中间积，因而在这一步不会变成 Inf；oracle 按 §3.2 显式
    先乘后加会。BF16 乘积在 FP32 内精确，所以只要 ``|x·w| <= FP32_MAX`` 两者必然逐位
    相同——本用例断言分歧集合被溢出通道严格包含，把差异归因锁在这一个原因上。
    该取值范围超出真实 activation 的动态范围，不是生产路径会遇到的输入。
    """
    geometry = QWEN35_4B_GEOMETRY
    _, _, weight, _ = _random_case(1, geometry, seed=500 + seed)
    device = weight.device.type
    conv_state = torch.full((4, geometry.conv_dim, KERNEL_WIDTH), fill, device=device, dtype=torch.bfloat16)
    projected = torch.full((1, geometry.conv_dim), fill, device=device, dtype=torch.bfloat16)
    slots = torch.zeros(1, dtype=torch.int64, device=device)
    module = _make_gdn(geometry, weight, conv_state.shape[0], device)

    production_output, _ = _run_production_decode(module, projected, conv_state, slots)
    query, key, value, _ = causal_conv_update_qkv_ref(projected, conv_state, weight, slots, geometry)
    oracle_output = _flatten(query, key, value)

    both_nan = torch.isnan(oracle_output) & torch.isnan(production_output)
    diverged = (oracle_output != production_output) & ~both_nan
    taps = conv_state_next_ref(projected, conv_state, slots)[0].float()
    overflowing = ((taps * weight.float()).abs() > torch.finfo(torch.float32).max).any(dim=-1)

    assert bool(diverged.any()), "该取值应当触发乘积溢出，否则用例失去意义"
    assert not bool((diverged[0] & ~overflowing).any()), "出现了乘积未溢出却分歧的通道"


def test_oracle_rejects_duplicate_and_out_of_range_slots():
    geometry = GdnFrontendGeometry(2, 4, 8, 8)
    device = "cuda"
    projected = torch.randn(2, geometry.conv_dim, device=device, dtype=torch.bfloat16)
    conv_state = torch.randn(4, geometry.conv_dim, KERNEL_WIDTH, device=device, dtype=torch.bfloat16)
    weight = torch.randn(geometry.conv_dim, KERNEL_WIDTH, device=device, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="互异"):
        conv_accumulator_ref(
            projected, conv_state, weight, torch.ones(2, dtype=torch.int64, device=device)
        )
    with pytest.raises(ValueError, match="capacity"):
        conv_accumulator_ref(
            projected, conv_state, weight, torch.tensor([0, 4], dtype=torch.int64, device=device)
        )


def test_split_grouped_qkv_matches_production_channel_intervals():
    """channel 区间划分必须与生产 `split((key_dim, key_dim, value_dim))` 完全一致。"""
    geometry = QWEN35_4B_GEOMETRY
    activated = torch.randn(3, geometry.conv_dim, device="cuda", dtype=torch.bfloat16)

    query, key, value = split_grouped_qkv(activated, geometry)
    expected_q, expected_k, expected_v = activated.split(
        (geometry.key_dim, geometry.key_dim, geometry.value_dim), dim=-1
    )

    assert torch.equal(query.reshape(3, -1), expected_q)
    assert torch.equal(key.reshape(3, -1), expected_k)
    assert torch.equal(value.reshape(3, -1), expected_v)
    assert query.shape == (1, 3, geometry.num_key_heads, geometry.key_head_dim)
    assert value.shape == (1, 3, geometry.num_value_heads, geometry.value_head_dim)
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()


def _fla_decode(query, key, value, gate, beta, state, cu_seqlens):
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    return fused_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g=gate,
        beta=beta,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )


def _recurrence_inputs(batch: int, geometry: GdnFrontendGeometry, seed: int):
    torch.manual_seed(seed)
    device = "cuda"
    query = torch.randn(1, batch, geometry.num_key_heads, geometry.key_head_dim, device=device, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn(
        1, batch, geometry.num_value_heads, geometry.value_head_dim, device=device, dtype=torch.bfloat16
    )
    beta = torch.rand(1, batch, geometry.num_value_heads, device=device, dtype=torch.bfloat16)
    gate = -F.softplus(torch.randn(1, batch, geometry.num_value_heads, device=device))
    cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=device)
    return query, key, value, beta, gate.float(), cu_seqlens


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32])
def test_fla_grouped_heads_match_explicit_repeat_interleave(batch):
    """删掉 `repeat_interleave` 后 FLA 的 grouped-head 路径必须给出逐位相同的结果。"""
    geometry = QWEN35_4B_GEOMETRY
    query, key, value, beta, gate, cu_seqlens = _recurrence_inputs(batch, geometry, seed=4200 + batch)
    state = (
        torch.randn(
            batch,
            geometry.num_value_heads,
            geometry.key_head_dim,
            geometry.value_head_dim,
            device="cuda",
            dtype=torch.float32,
        )
        * 0.1
    )
    repeats = geometry.repeats

    grouped_output, grouped_state = _fla_decode(query, key, value, gate, beta, state.clone(), cu_seqlens)
    repeated_output, repeated_state = _fla_decode(
        query.repeat_interleave(repeats, dim=2),
        key.repeat_interleave(repeats, dim=2),
        value,
        gate,
        beta,
        state.clone(),
        cu_seqlens,
    )

    assert torch.equal(grouped_output, repeated_output)
    assert torch.equal(grouped_state, repeated_state)


@pytest.mark.slow
def test_fla_grouped_heads_stay_bitwise_equal_over_256_decode_steps():
    """长程 rollout：grouped 与 repeat 的差异不能随步数累积。"""
    geometry = QWEN35_4B_GEOMETRY
    batch = 4
    repeats = geometry.repeats
    grouped_state = torch.zeros(
        batch, geometry.num_value_heads, geometry.key_head_dim, geometry.value_head_dim,
        device="cuda", dtype=torch.float32,
    )
    repeated_state = grouped_state.clone()

    for step in range(256):
        query, key, value, beta, gate, cu_seqlens = _recurrence_inputs(batch, geometry, seed=99_000 + step)
        grouped_output, grouped_state = _fla_decode(
            query, key, value, gate, beta, grouped_state, cu_seqlens
        )
        repeated_output, repeated_state = _fla_decode(
            query.repeat_interleave(repeats, dim=2),
            key.repeat_interleave(repeats, dim=2),
            value, gate, beta, repeated_state, cu_seqlens,
        )
        grouped_state = grouped_state.float()
        repeated_state = repeated_state.float()
        assert torch.equal(grouped_output, repeated_output), f"step {step} 输出发散"
        assert torch.equal(grouped_state, repeated_state), f"step {step} final state 发散"


@pytest.mark.optional
@pytest.mark.skipif(
    not (MODEL_ROOT / "Qwen3.5-4B" / "model.safetensors.index.json").exists(),
    reason="需要本地 Qwen3.5-4B checkpoint",
)
# 32 层里 GDN 每 4 层占 3 个，index 3/7/11/... 是 full attention，没有 conv1d。
@pytest.mark.parametrize("layer", [0, 12, 30])
def test_frozen_thresholds_hold_on_real_conv_weights(layer):
    """用真实 checkpoint 的 conv1d 权重复核门限，避免只在合成分布上成立。"""
    import json

    from safetensors import safe_open

    geometry = QWEN35_4B_GEOMETRY
    root = MODEL_ROOT / "Qwen3.5-4B"
    name = f"model.language_model.layers.{layer}.linear_attn.conv1d.weight"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(root / index[name]), framework="pt") as handle:
        weight = handle.get_tensor(name).squeeze(1).to(device="cuda", dtype=torch.bfloat16)
    assert weight.shape == (geometry.conv_dim, KERNEL_WIDTH)

    torch.manual_seed(20260909 + layer)
    batch = 8
    capacity = 32
    projected = torch.randn(batch, geometry.conv_dim, device="cuda", dtype=torch.bfloat16)
    conv_state = torch.randn(capacity, geometry.conv_dim, KERNEL_WIDTH, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(capacity, device="cuda")[:batch].to(torch.int64)
    module = _make_gdn(geometry, weight, capacity, "cuda")

    production_output, production_state = _run_production_decode(module, projected, conv_state, slots)
    query, key, value, next_state = causal_conv_update_qkv_ref(projected, conv_state, weight, slots, geometry)

    assert int(bf16_grid_steps(_flatten(query, key, value), production_output).max()) <= GRID_STEP_TOL
    expected_state = conv_state.clone()
    expected_state.index_copy_(0, slots, next_state)
    assert torch.equal(expected_state, production_state)
