"""FP8 per-token 激活量化核（`operators/fused_quant/triton/per_token_fp8.py`）正确性。

对应 `.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §8 Commit 3。oracle 是
`operators/fused_quant/pytorch/per_token_fp8.py`——独立公式实现，不 import 本文件测的
kernel，也不共享舍入/NaN/Inf 处理代码（`.claude/rules/kernels.md` 的 oracle 独立性）。

三层判据（不用单一相对误差做主判据，spec §8 Commit 3 原话）：

    scale     -> 与 oracle 的相对误差在 FP32 量级（两边算 scale 的公式完全一致，
                 唯一可能的差异来自求和/归约顺序，容差给到 1 ULP 量级）
    FP8 编码  -> kernel 用「乘 scale 倒数」、oracle 用「除以 scale」，FP8 E4M3
                 网格远比 FP32 尾数粗糙，这个算子顺序差异只会在恰好落在网格判定
                 边界的元素上把结果甩到相邻网格点——即 `.claude/rules/kernels.md`
                 要求的"用 oracle 独立实现，再用可解释的容差对拍"，而不是要求
                 逐位相等。容差是 FP8 网格步数 <=1（`_fp8_grid_steps`），不是
                 FP32 意义上的相对误差。
    反量化值  -> atol/rtol + SQNR，衡量整体量化损失是否在合理量级。
"""

import pytest
import torch

from helpers import grid_steps as _grid_steps
from helpers import sqnr_db as _sqnr_db
from operators.fused_quant.pytorch import fp8_quant_per_token_reference
from operators.fused_quant.triton import fp8_quant_per_token

pytestmark = pytest.mark.gpu

FP8_MAX = 448.0
# scale 两边公式完全一致，只留归约顺序的浮点误差余量。
SCALE_REL_TOL = 1e-6
# FP8 网格步数容差：见模块 docstring「FP8 编码」层。
MAX_GRID_STEPS = 1
SQNR_MIN_DB = 20.0


def _assert_matches_oracle(
    x: torch.Tensor, *, sqnr_min: float = SQNR_MIN_DB, quant_fn=None
) -> None:
    """把 `quant_fn` 的输出与独立 oracle 比对；默认测 Triton 生产入口。

    `quant_fn` 存在是为了让 CUDA backend 复用同一套三层判据，而不是另立一套阈值——
    两个 backend 面对的是同一份数值契约。
    """
    q, scale = (quant_fn or fp8_quant_per_token)(x)
    q_ref, scale_ref = fp8_quant_per_token_reference(x)

    assert q.shape == q_ref.shape and q.dtype == torch.float8_e4m3fn
    assert scale.shape == scale_ref.shape and scale.dtype == torch.float32

    # 层 1：scale。
    denom = scale_ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
    scale_rel = ((scale - scale_ref).abs() / denom).max().item()
    assert scale_rel <= SCALE_REL_TOL, f"scale 相对误差 {scale_rel} 超过 {SCALE_REL_TOL}"

    # 层 2：FP8 编码，按 NaN / 有限值分别判据。
    q_f32, ref_f32 = q.float(), q_ref.float()
    nan_mask = torch.isnan(ref_f32)
    assert torch.equal(torch.isnan(q_f32), nan_mask), "NaN 位置必须逐位一致"
    finite_mask = ~nan_mask
    if finite_mask.any():
        steps = _grid_steps(q_f32[finite_mask], ref_f32[finite_mask])
        assert int(steps.max()) <= MAX_GRID_STEPS, (
            f"FP8 网格步数差 {int(steps.max())} 超过容差 {MAX_GRID_STEPS}"
        )

        # 层 3：反量化值，仅在有限值上比较（NaN 传播到 dequant 值本身就是 NaN）。
        scale_bc = scale.unsqueeze(-1).expand_as(q_f32)
        scale_ref_bc = scale_ref.unsqueeze(-1).expand_as(ref_f32)
        dequant = q_f32[finite_mask] * scale_bc[finite_mask]
        dequant_ref = ref_f32[finite_mask] * scale_ref_bc[finite_mask]
        torch.testing.assert_close(dequant, dequant_ref, atol=FP8_MAX * 0.1, rtol=0.1)

        # SQNR 衡量的是「反量化值相对原始信号」的整体量化损失，不是 kernel 与
        # oracle 之间的一致性（那是上面 assert_close 的职责）。
        signal = x.float()[finite_mask]
        if sqnr_min > float("-inf"):
            sqnr = _sqnr_db(dequant, signal)
            assert sqnr >= sqnr_min, f"SQNR {sqnr:.1f} dB 低于门限 {sqnr_min} dB"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 8, 33])
@pytest.mark.parametrize("k", [2560, 4096, 9728, 999, 1023])
def test_matches_oracle_across_shapes_and_dtypes(dtype, m, k):
    """K 覆盖 Qwen3-4B 的 hidden/o_proj 输入/down_proj 输入，以及非分块整倍数。"""
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
    _assert_matches_oracle(x)


def test_zero_row_scale_is_one_not_epsilon():
    x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    x[1] = 0.0
    q, scale = fp8_quant_per_token(x)
    assert float(q[1].float().abs().max()) == 0.0
    assert float(scale[1]) == 1.0
    assert float(scale[0]) != 1.0
    assert bool(torch.isfinite(scale).all() and (scale > 0).all())


def test_tiny_values_do_not_underflow_scale_to_zero():
    """FP16 最小非规格数量级输入：scale 必须保持有限正数，不能下溢成 0。"""
    x = (torch.rand(4, 1024, device="cuda", dtype=torch.float32) * 1e-7).to(torch.float16)
    q, scale = fp8_quant_per_token(x)
    assert bool(torch.isfinite(scale).all() and (scale > 0).all())
    assert bool(torch.isfinite(q.float()).all())


def test_values_near_448_boundary_saturate_without_becoming_nan():
    """0B/Commit 3 实测：未 clamp 直接 cast，>=468 会变 NaN；kernel 必须先 clamp。"""
    x = torch.tensor(
        [[448.0, 452.0, 464.0, 468.0, 500.0, 1000.0, -1000.0, -452.0]] * 4,
        device="cuda", dtype=torch.bfloat16,
    )
    q, scale = fp8_quant_per_token(x)
    assert bool(torch.isfinite(q.float()).all()), "边界/溢出值不得产生 NaN"
    assert float(q.float().abs().max()) <= FP8_MAX


@pytest.mark.parametrize("kind", ["overflow_positive", "overflow_negative"])
def test_overflow_values_clamp_to_fp8_max(kind):
    sign = 1.0 if kind == "overflow_positive" else -1.0
    x = torch.full((2, 256), sign * 1e6, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = sign * 1.0  # 混入一个正常值，避免整行常量退化成另一种边界
    q, scale = fp8_quant_per_token(x)
    assert bool(torch.isfinite(q.float()).all())
    assert float(q.float().abs().max()) <= FP8_MAX


def test_nan_element_only_poisons_itself_not_row_scale():
    """NaN 只污染自己那个位置；同行其它元素的 scale 按忽略 NaN 的 absmax 计算。"""
    x = torch.full((2, 256), 1.0, device="cuda", dtype=torch.bfloat16)
    x[0, 3] = float("nan")
    x[0, 10] = 40.0  # 该行真实 absmax 来自这个值，不是 NaN
    q, scale = fp8_quant_per_token(x)

    assert torch.isnan(q[0, 3].float())
    other = torch.ones(256, dtype=torch.bool, device="cuda")
    other[3] = False
    assert bool(torch.isfinite(q[0][other].float()).all()), "NaN 不得扩散到同行其它元素"

    ref_scale_row0 = 40.0 / FP8_MAX
    assert abs(float(scale[0]) - ref_scale_row0) / ref_scale_row0 < 1e-5
    # 未受影响的第二行按普通全常量输入算 scale，互不干扰。
    assert torch.isfinite(scale[1])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_inf_element_saturates_instead_of_producing_nan(sign):
    """Inf * 0（inv_scale 因 absmax=Inf 而退化为 0）必须显式饱和到 ±448，不是 NaN。"""
    x = torch.full((1, 256), 1.0, device="cuda", dtype=torch.bfloat16)
    x[0, 5] = sign * float("inf")
    q, scale = fp8_quant_per_token(x)

    assert not torch.isnan(q[0, 5].float()), "Inf 输入不得产生伪 NaN"
    assert float(q[0, 5].float()) == sign * FP8_MAX
    assert float(scale[0]) == float("inf")


def test_m_zero_short_circuits_without_kernel_launch():
    x = torch.empty(0, 512, device="cuda", dtype=torch.bfloat16)
    q, scale = fp8_quant_per_token(x)
    assert tuple(q.shape) == (0, 512) and q.dtype == torch.float8_e4m3fn
    assert tuple(scale.shape) == (0,)


def test_leading_dims_flatten_consistently_with_2d():
    x = torch.randn(2, 5, 512, device="cuda", dtype=torch.float16)
    q, scale = fp8_quant_per_token(x)
    q_flat, s_flat = fp8_quant_per_token(x.reshape(10, 512))
    assert tuple(q.shape) == (2, 5, 512) and tuple(scale.shape) == (2, 5)
    assert torch.equal(q.reshape(10, 512).float(), q_flat.float())
    assert torch.equal(scale.reshape(10), s_flat)


def test_strided_input_view_matches_oracle():
    """引擎里的激活常是更宽张量的切片；末维连续但非对齐宽度专打向量化边界。"""
    wide = torch.randn(16, 2560 + 8, device="cuda", dtype=torch.bfloat16)
    for width in (2560, 2555):
        view = wide[:, :width]
        _assert_matches_oracle(view)


@pytest.mark.parametrize(
    "call",
    [
        lambda: fp8_quant_per_token(torch.randn(4, 512, dtype=torch.float32, device="cuda")),
        lambda: fp8_quant_per_token(torch.randn(4, 512, dtype=torch.float16)),
        lambda: fp8_quant_per_token(torch.randn(8, 512, device="cuda", dtype=torch.float16).t()),
    ],
    ids=["fp32_rejected", "cpu_rejected", "noncontiguous_last_dim_rejected"],
)
def test_error_paths_reject_unsupported_input(call):
    with pytest.raises((AssertionError, RuntimeError, TypeError, ValueError)):
        call()


def test_cuda_graph_capture_and_replay_matches_eager():
    torch.manual_seed(13)
    static_in = torch.randn(16, 2560, device="cuda", dtype=torch.float16)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fp8_quant_per_token(static_in)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q, graph_s = fp8_quant_per_token(static_in)

    for seed in range(3):
        torch.manual_seed(seed + 1)
        new_in = torch.randn(16, 2560, device="cuda", dtype=torch.float16)
        static_in.copy_(new_in)
        graph.replay()
        torch.cuda.synchronize()
        eager_q, eager_s = fp8_quant_per_token(new_in)
        assert torch.equal(graph_q.float(), eager_q.float())
        assert torch.equal(graph_s, eager_s)


# --- CUDA backend（P4：与 Triton 平级的第二个生产实现） -----------------------


def _cuda_fp8_quant_per_token(x: torch.Tensor):
    from operators.fused_quant.cuda import fp8_quant_per_token as fn

    return fn(x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 8, 33])
@pytest.mark.parametrize("k", [2560, 4096, 9728, 999, 1023])
def test_cuda_matches_oracle_across_shapes_and_dtypes(dtype, m, k):
    """CUDA backend 独立对齐同一 oracle，判据与 Triton 完全相同。

    K 同时覆盖 8 的倍数（走 16 字节向量化路径）与 999/1023（走标量路径）——两条路径
    是同语义的访存实现，不是 fallback，数值判据不放宽。
    """
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
    _assert_matches_oracle(x, quant_fn=_cuda_fp8_quant_per_token)


def test_cuda_zero_row_scale_is_one_not_epsilon():
    x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    x[1] = 0.0
    q, scale = _cuda_fp8_quant_per_token(x)
    assert float(q[1].float().abs().max()) == 0.0
    assert float(scale[1]) == 1.0
    assert bool(torch.isfinite(scale).all() and (scale > 0).all())


def test_cuda_nan_element_only_poisons_itself_not_row_scale():
    """fmaxf 的 NaN 语义（返回非 NaN 操作数）必须与 tl.max 一致，否则整行 scale 被污染。"""
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    x[0, 7] = float("nan")
    q, scale = _cuda_fp8_quant_per_token(x)
    assert torch.isnan(q[0, 7].float()), "NaN 必须原样透传，不得被 clamp 折成 -448"
    assert bool(torch.isfinite(scale).all()), "单个 NaN 不得污染该行 scale"
    others = q[0].float()
    others[7] = 0.0
    assert bool(torch.isfinite(others).all()), "同行其它元素不得被 NaN 波及"


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_cuda_inf_element_saturates_instead_of_producing_nan(sign):
    """absmax=Inf 时 inv_scale=0，若不显式绕开会产生 IEEE inf*0=NaN 的伪 NaN。"""
    x = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    x[1, 3] = sign * float("inf")
    q, _ = _cuda_fp8_quant_per_token(x)
    assert not torch.isnan(q[1, 3].float()), "Inf 输入不得退化成 NaN"
    assert float(q[1, 3].float()) == sign * FP8_MAX


def test_cuda_and_triton_agree_within_one_grid_step():
    """两个 backend 之间的差异有界，但**不要求逐位相同**。

    实测根因：Triton 把 `absmax / 448` 降级成倒数乘（相对精确值误差 3.99e-10），
    CUDA 用 __fdiv_rn 是正确舍入（误差 6.65e-11）。CUDA 更准，因此不能为了逐位一致
    去复现 Triton 的低精度舍入；两者各自对齐 oracle，彼此只保证有界。
    """
    torch.manual_seed(5)
    x = torch.randn(64, 2560, device="cuda", dtype=torch.bfloat16) * 3.0
    q_c, s_c = _cuda_fp8_quant_per_token(x)
    q_t, s_t = fp8_quant_per_token(x)

    scale_rel = ((s_c - s_t).abs() / s_t.abs().clamp_min(1e-30)).max().item()
    assert scale_rel <= SCALE_REL_TOL, f"两 backend scale 相对差 {scale_rel}"
    steps = _grid_steps(q_c.float(), q_t.float())
    assert int(steps.max()) <= MAX_GRID_STEPS


def test_cuda_graph_capture_and_replay_matches_eager():
    x = torch.randn(8, 2560, device="cuda", dtype=torch.bfloat16)
    eager_q, eager_s = _cuda_fp8_quant_per_token(x)  # 构建 extension 不进 capture
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_q, captured_s = _cuda_fp8_quant_per_token(x)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(captured_q.view(torch.uint8), eager_q.view(torch.uint8))
    assert torch.equal(captured_s, eager_s)
