"""Task 1 归因分析的纯函数层：fake-quant、激活统计、outlier 分类与模块名解析。

本文件全部在 CPU 上跑，不需要 CUDA，也不加载真实模型——归因结论依赖的每一条数学
都必须先在手算参考下被钉死，否则跑完 Qwen3-4B 拿到的曲线没人能证伪。

运行: pytest tests/test_activation_quant_analysis.py -v
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os

import pytest
import torch
import torch.distributed as dist
from torch import nn

from benchmarks.activation_quant_analysis import (
    CASES,
    AttributionResult,
    ProjectionError,
    apply_weight_fake_quant,
    classify_outlier_pattern,
    collect_quant_linears,
    fake_quant_activation_per_token,
    fake_quant_weight_per_channel,
    find_sample_ppl_anomalies,
    new_activation_stats,
    parse_quant_linear_name,
    probe_module_errors,
    register_activation_fake_quant,
    sequence_nll,
    summarize_activation_stats,
    update_activation_stats,
)

SYM_MAX = 127.0


# --- 权重 fake quant -----------------------------------------------------------


def test_fake_quant_weight_matches_hand_reference():
    """逐行 scale = absmax/127（再落到 FP16），反量化值必须落在 scale 网格上。"""
    w = torch.tensor([[1.0, -2.0, 0.5], [10.0, 0.0, -5.0]])
    out = fake_quant_weight_per_channel(w)

    for row in range(w.shape[0]):
        scale = (w[row].abs().max() / SYM_MAX).to(torch.float16).float()
        expected = (w[row] / scale).round().clamp(-SYM_MAX, SYM_MAX) * scale
        assert torch.allclose(out[row], expected, atol=1e-6), f"row {row}"


def test_fake_quant_weight_is_per_row_independent():
    """一行放大 100 倍不能影响另一行：per-output-channel 的全部意义就在这里。"""
    w = torch.randn(4, 32)
    base = fake_quant_weight_per_channel(w)

    w2 = w.clone()
    w2[0] *= 100.0
    scaled = fake_quant_weight_per_channel(w2)

    assert torch.allclose(scaled[1:], base[1:], atol=1e-6)
    assert torch.allclose(scaled[0], base[0] * 100.0, rtol=1e-3, atol=1e-3)


def test_fake_quant_weight_zero_row_stays_zero():
    """全零行不能因为 scale=0 变成 NaN。"""
    w = torch.zeros(2, 8)
    w[1] = 1.0
    out = fake_quant_weight_per_channel(w)
    assert torch.all(out[0] == 0.0)
    assert torch.isfinite(out).all()


def test_fake_quant_weight_error_bounded_by_fp16_scale_contract():
    """误差上界不是半个 step，而是半个 step 再加 FP16 scale 的舍入项。

    `quant_per_channel()` 用 FP32 scale 做除法取整，落盘的 scale 却是 FP16——这正是
    artifact 的既定契约，`int8_gemm` 的 epilogue 用的也是那个 FP16 值。于是反量化的
    步长与量化时的步长有 2^-11 的相对偏差，最大 |q|=127 会把它放大成 127·Δscale。
    把这条界写进测试，是为了防止有人"顺手"把 scale 改成 FP32 让这个界变紧，从而让
    归因数字与真实 W8 路径悄悄脱节。
    """
    torch.manual_seed(0)
    w = torch.randn(16, 128) * 0.3
    out = fake_quant_weight_per_channel(w)
    step = (w.abs().amax(dim=-1) / SYM_MAX).to(torch.float16).float()
    err = (out - w).abs().amax(dim=-1)

    assert torch.all(err <= step * (0.5 + SYM_MAX * 2**-11) + 1e-6)
    # 界必须是紧的：误差仍应处在半个 step 的量级，而不是被 FP16 项彻底主导
    assert torch.all(err >= step * 0.3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fake_quant_weight_preserves_dtype(dtype):
    w = (torch.randn(4, 16) * 0.2).to(dtype)
    assert fake_quant_weight_per_channel(w).dtype == dtype


# --- 激活 fake quant -----------------------------------------------------------


def test_fake_quant_activation_matches_hand_reference():
    """逐 token(行) scale = absmax/127，全程 FP32，不做 FP16 降精度。"""
    x = torch.tensor([[3.0, -1.0, 0.25], [0.5, 0.5, -0.5]])
    out = fake_quant_activation_per_token(x)

    for row in range(x.shape[0]):
        scale = x[row].abs().max() / SYM_MAX
        expected = (x[row] / scale).round().clamp(-SYM_MAX, SYM_MAX) * scale
        assert torch.allclose(out[row], expected, atol=1e-6), f"row {row}"


def test_fake_quant_activation_zero_row_stays_zero():
    x = torch.zeros(3, 8)
    x[2] = 2.0
    out = fake_quant_activation_per_token(x)
    assert torch.all(out[0] == 0.0)
    assert torch.isfinite(out).all()


def test_fake_quant_activation_supports_leading_dims():
    """RMSNorm 之后可能是 [B,S,K]；scale 必须挂在最后一维之外的每一行上。"""
    x = torch.randn(2, 3, 16)
    out = fake_quant_activation_per_token(x)
    assert out.shape == x.shape
    flat = fake_quant_activation_per_token(x.reshape(-1, 16))
    assert torch.allclose(out.reshape(-1, 16), flat, atol=1e-6)


def test_fake_quant_activation_row_independent():
    """一行的离群值不能污染另一行——per-token 的定义。"""
    x = torch.randn(4, 32) * 0.1
    base = fake_quant_activation_per_token(x)
    x2 = x.clone()
    x2[3, 0] = 50.0
    spiked = fake_quant_activation_per_token(x2)
    assert torch.allclose(spiked[:3], base[:3], atol=1e-6)
    assert not torch.allclose(spiked[3], base[3], atol=1e-6)


# --- 模块名解析 ----------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("model.layers.0.self_attn.qkv_proj", (0, "qkv")),
        ("model.layers.17.self_attn.o_proj", (17, "o")),
        ("model.layers.3.mlp.gate_up_proj", (3, "gate_up")),
        ("model.layers.35.mlp.down_proj", (35, "down")),
    ],
)
def test_parse_quant_linear_name_accepts_real_paths(name, expected):
    assert parse_quant_linear_name(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.0.self_attn.qkv_proj.weight",  # 多一层，是参数不是模块
        "model.layers.0.self_attn.qkv_projx",  # 子串像但不是
        "model.layers.0.mlp.down_proj_extra",
        "model.layers.0.mlp.up_proj",  # 合并前的 HF 名，运行时不存在
        "layers.0.mlp.down_proj",  # 缺 model 前缀
        "model.layers.x.mlp.down_proj",  # 层号不是数字
        "lm_head",
        "model.norm",
    ],
)
def test_parse_quant_linear_name_rejects_lookalikes(name):
    """必须按路径组件精确匹配。子串匹配正是 loader 现有的坑，不能在归因里重演。"""
    assert parse_quant_linear_name(name) is None


# --- 激活统计 ------------------------------------------------------------------


def test_update_activation_stats_accumulates_across_calls():
    """两次 forward 的统计必须是并集，而不是最后一次覆盖前一次。"""
    stats = new_activation_stats(layer_id=0, projection="qkv", k=3)
    update_activation_stats(stats, torch.tensor([[1.0, -2.0, 0.0]]))
    update_activation_stats(stats, torch.tensor([[0.5, 1.0, -9.0], [0.0, 0.0, 3.0]]))

    assert stats.token_count == 3
    assert torch.allclose(stats.channel_absmax, torch.tensor([1.0, 2.0, 9.0]))
    assert torch.allclose(stats.channel_pos_max, torch.tensor([1.0, 1.0, 3.0]))
    assert torch.allclose(stats.channel_neg_min, torch.tensor([0.0, -2.0, -9.0]))
    # 每行 |x| 的 argmax：第1行是通道1，第2行是通道2，第3行是通道2
    assert stats.channel_argmax_hits.tolist() == [0, 1, 2]
    assert torch.allclose(torch.cat(stats.token_absmax), torch.tensor([2.0, 9.0, 3.0]))


def test_update_activation_stats_flattens_leading_dims():
    stats = new_activation_stats(layer_id=1, projection="down", k=4)
    update_activation_stats(stats, torch.randn(2, 5, 4))
    assert stats.token_count == 10


def test_summarize_activation_stats_matches_hand_reference():
    """中位数、集中度与重尾比例逐项手算对照，避免统计口径悄悄漂移。"""
    stats = new_activation_stats(layer_id=0, projection="gate_up", k=4)
    # 通道 3 是固定离群通道：每个 token 的 absmax 都落在它身上
    update_activation_stats(
        stats,
        torch.tensor(
            [
                [1.0, 1.0, 1.0, 100.0],
                [1.0, 1.0, 1.0, 100.0],
            ]
        ),
    )
    summary = summarize_activation_stats(stats, heavy_tail_sigma=6.0)

    assert summary["channel_max_median"] == pytest.approx(1.0)
    assert summary["token_max_median"] == pytest.approx(100.0)
    assert summary["channel_concentration"] == pytest.approx(100.0)
    assert summary["token_concentration"] == pytest.approx(1.0)
    assert summary["heavy_tail_ratio"] == pytest.approx(0.25)
    assert summary["top_channel_hit_ratio"] == pytest.approx(1.0)
    # 全为正值：pos=100/neg=0 -> 完全不对称
    assert summary["asymmetry"] == pytest.approx(1.0)


def test_summarize_activation_stats_is_finite_on_degenerate_input():
    """全零激活不能产出 inf/NaN——非有限数会让结果 JSON 根本写不出去。"""
    stats = new_activation_stats(layer_id=0, projection="o", k=4)
    update_activation_stats(stats, torch.zeros(2, 4))
    summary = summarize_activation_stats(stats, heavy_tail_sigma=6.0)
    assert all(math.isfinite(v) for v in summary.values())


def test_summarize_activation_stats_rejects_empty():
    stats = new_activation_stats(layer_id=0, projection="o", k=4)
    with pytest.raises(ValueError):
        summarize_activation_stats(stats, heavy_tail_sigma=6.0)


# --- outlier 分类 --------------------------------------------------------------


def _stats_from_rows(rows: list[list[float]], projection: str = "qkv"):
    x = torch.tensor(rows)
    stats = new_activation_stats(layer_id=0, projection=projection, k=x.shape[1])
    update_activation_stats(stats, x)
    return stats


def test_classify_detects_fixed_channel_outlier():
    """固定通道跨 token 持续大 -> SmoothQuant 优先。"""
    rows = [[1.0, 1.0, 1.0, 80.0] for _ in range(8)]
    decision = classify_outlier_pattern(_stats_from_rows(rows), heavy_tail_sigma=6.0)
    assert decision.pattern == "fixed_channel"
    assert decision.top_channel_hit_ratio == pytest.approx(1.0)
    assert "SmoothQuant" in decision.recommendation


def test_classify_detects_transient_token_outlier():
    """离群点只在个别 token 上冲高、通道位置不固定 -> 记 clip 候选，而不是 SmoothQuant。"""
    torch.manual_seed(0)
    x = torch.randn(64, 32) * 0.1  # 基线随机，absmax 的落点在通道维是散的
    x[5, 2] = 200.0
    stats = new_activation_stats(layer_id=0, projection="qkv", k=32)
    update_activation_stats(stats, x)

    decision = classify_outlier_pattern(stats, heavy_tail_sigma=6.0)
    assert decision.top_channel_hit_ratio < 0.5, "命中率高说明离群通道其实是固定的"
    assert decision.pattern == "transient_token"
    assert "clip" in decision.recommendation


def test_classify_reports_mild_when_uniform():
    torch.manual_seed(0)
    rows = (torch.randn(64, 32) * 0.1).tolist()
    decision = classify_outlier_pattern(_stats_from_rows(rows), heavy_tail_sigma=6.0)
    assert decision.pattern == "mild"


def test_classify_flags_asymmetric_candidate_for_skewed_input():
    """SiLU 之后的 down_proj 输入是单边的：必须被标成非对称 A8 候选。"""
    torch.manual_seed(0)
    rows = (torch.rand(64, 32) * 2.0).tolist()  # 全正，严重偏斜
    decision = classify_outlier_pattern(
        _stats_from_rows(rows, "down"), heavy_tail_sigma=6.0
    )
    assert decision.asymmetric_candidate is True
    assert decision.asymmetry > 0.5

    sym = classify_outlier_pattern(
        _stats_from_rows((torch.randn(64, 32)).tolist()), heavy_tail_sigma=6.0
    )
    assert sym.asymmetric_candidate is False


# --- 逐层误差累加器 ------------------------------------------------------------


def test_projection_error_matches_direct_computation():
    """分块累加的 relative_l2/cosine/max_abs 必须等于一次性整体算的结果。"""
    torch.manual_seed(0)
    ref = torch.randn(8, 16)
    out = ref + torch.randn(8, 16) * 0.01

    acc = ProjectionError()
    acc.update(out[:3], ref[:3])
    acc.update(out[3:], ref[3:])
    summary = acc.summary()

    expected_l2 = (out - ref).norm() / ref.norm()
    expected_cos = torch.nn.functional.cosine_similarity(
        out.reshape(1, -1), ref.reshape(1, -1)
    )[0]
    assert summary["relative_l2"] == pytest.approx(float(expected_l2), rel=1e-5)
    assert summary["cosine"] == pytest.approx(float(expected_cos), rel=1e-5)
    assert summary["max_abs"] == pytest.approx(float((out - ref).abs().max()), rel=1e-5)


def test_projection_error_identity_is_zero_error():
    ref = torch.randn(4, 8)
    acc = ProjectionError()
    acc.update(ref, ref)
    summary = acc.summary()
    assert summary["relative_l2"] == pytest.approx(0.0, abs=1e-6)
    assert summary["cosine"] == pytest.approx(1.0, abs=1e-6)


def test_projection_error_rejects_empty():
    with pytest.raises(ValueError):
        ProjectionError().summary()


def test_probe_module_errors_is_block_size_invariant():
    """分块只为省显存，不得改变结论。

    不要求逐位相等：分块改变了求和顺序和 GEMM 的 N，浮点结果必然有末位差异。要钉死的是
    这个差异停留在 1e-5 量级——一旦有人把分块写成"每块各自归一化"之类的错误实现，偏差会
    立刻跳到百分比量级而被这条断言拦住。
    """
    torch.manual_seed(0)
    x = torch.randn(6, 12) * 0.4
    weight = torch.randn(10, 12) * 0.2

    summaries = []
    for block_n in (10, 4, 1):
        acc = {
            case: ProjectionError()
            for case in ("w8a16_fake", "w16a8_fake", "w8a8_fake")
        }
        probe_module_errors(x, weight, acc, block_n=block_n)
        summaries.append({case: err.summary() for case, err in acc.items()})

    for other in summaries[1:]:
        for case, expected in summaries[0].items():
            assert other[case] == pytest.approx(expected, rel=1e-4)


def test_probe_module_errors_separates_weight_and_activation_paths():
    """三条路的语义必须真的不同：只换权重、只换激活、两者都换。"""
    torch.manual_seed(0)
    x = torch.randn(8, 16) * 0.4
    weight = torch.randn(12, 16) * 0.2

    acc = {
        case: ProjectionError() for case in ("w8a16_fake", "w16a8_fake", "w8a8_fake")
    }
    probe_module_errors(x, weight, acc, block_n=5)

    reference = torch.nn.functional.linear(x, weight)
    x_fake = fake_quant_activation_per_token(x)
    w_fake = fake_quant_weight_per_channel(weight)
    expected = {
        "w8a16_fake": torch.nn.functional.linear(x, w_fake),
        "w16a8_fake": torch.nn.functional.linear(x_fake, weight),
        "w8a8_fake": torch.nn.functional.linear(x_fake, w_fake),
    }
    for case, out in expected.items():
        direct = ProjectionError()
        direct.update(out, reference)
        assert acc[case].summary() == pytest.approx(direct.summary(), rel=1e-4)


# --- PPL 口径 ------------------------------------------------------------------


@pytest.mark.parametrize("row_block", [1, 3, 7, 64])
def test_sequence_nll_matches_eval_harness_formula(row_block):
    """分块 cross_entropy 必须等于 eval_harness 的 `log_softmax + gather` 口径。

    归因的 sample PPL 要和 Stage 1 的基线数字直接比较，口径一旦偏了，ΔPPL 就没有意义。
    这里换的只是显存策略，不是数学。
    """
    torch.manual_seed(0)
    ids = [3, 1, 4, 1, 5, 9, 2, 6, 5]
    logits = torch.randn(len(ids), 11)

    logprobs = torch.log_softmax(logits.float(), dim=-1)
    target = torch.tensor(ids[1:])
    expected = float(-logprobs[:-1].gather(1, target[:, None]).squeeze(1).sum())

    assert sequence_nll(logits, ids, row_block=row_block) == pytest.approx(
        expected, rel=1e-5
    )


def test_sequence_nll_ignores_trailing_logit_row():
    """最后一行 logits 没有下一个 token 可预测，必须被排除，否则 PPL 会被污染。"""
    ids = [2, 4, 1]
    logits = torch.randn(3, 5)
    poisoned = logits.clone()
    poisoned[-1] = 1e4  # 只改最后一行

    assert sequence_nll(logits, ids) == pytest.approx(sequence_nll(poisoned, ids))


def test_find_sample_ppl_anomalies_flags_negative_delta():
    """量化让 PPL 变好 = 该口径噪声压过了效应，必须被自动标出而不是留在正文里。"""
    rows = [
        {"case": "fp16", "delta_sample_ppl": 0.0},
        {"case": "w8a16_fake", "delta_sample_ppl": -0.28},
        {"case": "w16a8_fake", "delta_sample_ppl": -0.39},
        {"case": "w8a8_fake", "delta_sample_ppl": 0.52},
    ]
    assert find_sample_ppl_anomalies(rows) == ["w8a16_fake", "w16a8_fake"]


def test_find_sample_ppl_anomalies_silent_when_all_positive():
    rows = [
        {"case": "fp16", "delta_sample_ppl": 0.0},
        {"case": "w16a8_fake", "delta_sample_ppl": 0.27},
    ]
    assert find_sample_ppl_anomalies(rows) == []


# --- 结果对象 ------------------------------------------------------------------


def test_attribution_result_round_trip():
    result = AttributionResult(
        case="w16a8_fake",
        sample_ppl=12.3,
        corpus_ppl=11.1,
        num_chunks=4,
        num_tokens=2048,
        dataset_fingerprint="a" * 64,
        rows=({"layer_id": 0, "projection": "qkv", "relative_l2": 0.01},),
    )
    assert AttributionResult.from_json(result.to_json()) == result


def test_attribution_result_rejects_non_finite_ppl():
    """NaN PPL 说明这一路跑坏了，不能被当成一个"数据点"写进结论表。"""
    with pytest.raises(ValueError):
        AttributionResult(
            case="fp16",
            sample_ppl=float("nan"),
            corpus_ppl=11.1,
            num_chunks=1,
            num_tokens=8,
            dataset_fingerprint="a" * 64,
            rows=(),
        )


def test_attribution_result_rejects_unknown_case():
    with pytest.raises(ValueError):
        AttributionResult(
            case="w4a8_fake",
            sample_ppl=1.0,
            corpus_ppl=1.0,
            num_chunks=1,
            num_tokens=8,
            dataset_fingerprint="a" * 64,
            rows=(),
        )


def test_cases_cover_exactly_the_four_configured_paths():
    assert set(CASES) == {"fp16", "w8a16_fake", "w16a8_fake", "w8a8_fake"}
    assert CASES["fp16"] == (False, False)
    assert CASES["w8a16_fake"] == (True, False)
    assert CASES["w16a8_fake"] == (False, True)
    assert CASES["w8a8_fake"] == (True, True)


# --- 模型层：只动 quantizable linear -------------------------------------------


@pytest.fixture(scope="module")
def _dist():
    """LinearBase 构造期要读 rank/world_size；CPU gloo 单进程即可满足。"""
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29607")
        dist.init_process_group("gloo", world_size=1, rank=0)
    yield


def _mini_model(hidden: int = 16, inter: int = 32, vocab: int = 24):
    """按真实 Qwen3 的模块路径搭一棵小树，用于验证名字解析与筛选逻辑。"""
    from myvllm.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
        set_quant_mode,
    )

    set_quant_mode(None)
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = QKVParallelLinear(hidden, hidden // 4, 4, 2)
    layer.self_attn.o_proj = RowParallelLinear(hidden, hidden)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = MergedColumnParallelLinear(hidden, [inter, inter])
    layer.mlp.down_proj = RowParallelLinear(inter, hidden)

    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([layer])
    model.lm_head = ReplicatedLinear(hidden, vocab)  # quantizable=False
    for param in model.parameters():
        nn.init.normal_(param, std=0.2)
    return model


def test_collect_quant_linears_finds_exactly_four_projections(_dist):
    model = _mini_model()
    found = collect_quant_linears(model)
    assert sorted((layer_id, proj) for layer_id, proj, _ in found) == [
        (0, "down"),
        (0, "gate_up"),
        (0, "o"),
        (0, "qkv"),
    ]


def test_apply_weight_fake_quant_touches_only_quantizable(_dist):
    model = _mini_model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    count = apply_weight_fake_quant(model)
    assert count == 4

    for name, param in model.named_parameters():
        changed = not torch.equal(param.detach(), before[name])
        if name.startswith("lm_head"):
            assert not changed, "lm_head 不量化，权重不得被改动"
        else:
            assert changed, f"{name} 应被 fake quant 改写"


def test_apply_weight_fake_quant_result_equals_direct_call(_dist):
    model = _mini_model()
    original = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    apply_weight_fake_quant(model)
    expected = fake_quant_weight_per_channel(original)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight.detach(), expected)


def test_activation_fake_quant_hook_changes_input_not_weight(_dist):
    """A fake quant 必须只作用在输入上；权重被顺手改掉会让 W/A 归因彻底失效。"""
    model = _mini_model()
    linear = model.model.layers[0].mlp.down_proj
    weight_before = linear.weight.detach().clone()
    x = torch.randn(4, 32) * 0.3

    plain = linear(x)
    handles = register_activation_fake_quant(model)
    assert len(handles) == 4
    quantized = linear(x)
    for handle in handles:
        handle.remove()
    restored = linear(x)

    assert torch.equal(linear.weight.detach(), weight_before)
    assert not torch.allclose(quantized, plain, atol=1e-6)
    assert torch.allclose(restored, plain, atol=1e-6)
    expected = torch.nn.functional.linear(
        fake_quant_activation_per_token(x), weight_before
    )
    assert torch.allclose(quantized, expected, atol=1e-5)
