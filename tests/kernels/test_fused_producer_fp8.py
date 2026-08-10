"""RMSNorm/SiLU 融合 FP8 量化核（`operators/fused_quant/triton/producer_fp8.py`）正确性。

对应 `.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md` §8 Commit 5。oracle 是
`operators/fused_quant/pytorch/producer_fp8.py`——独立公式实现，不 import 本文件测的
kernel（`.claude/rules/kernels.md` 的 oracle 独立性）。三层判据与容差来源同
`test_fused_quant_fp8.py`（Commit 3），量化网格判据的具体函数复用
`tests/helpers/fp8_grid.py`。

**RMSNorm 与 SiLU 在 NaN/Inf 边界上的测试策略不同**，原因是两者传播方式不对称
（真实探针实测，记在 `producer_fp8.py` 模块 docstring）：

* SiLU 是逐元素运算，单个 NaN/Inf 只污染它自己那个位置，行为与
  `per_token_fp8_ref` 假设的"隔离"策略一致，可以直接按 oracle 判据断言。**唯一
  例外**：``gate=-inf`` 时 ``silu(-inf) = -inf/(1+exp(inf)) = -inf/inf`` 本身就是
  IEEE 不定式 NaN，不是字面 Inf——这不是量化实现的饱和分支该管的问题（该分支只
  处理字面 ±Inf），故单独用一条不对 oracle 断言、只锁定实测行为的用例记录，
  ``gate=+inf`` 则是字面 Inf，仍走饱和分支、按 oracle 判据断言。
* RMSNorm 的 ``variance`` 是求和归约：raw 输入里单个 NaN 会经 variance 扩散成
  **整行**输出 NaN，这不是 oracle 的"隔离 NaN"策略能覆盖的场景，因此这里改用
  「NaN 出现在 ``weight``」这条路径验证隔离策略（weight 是逐元素相乘，不参与
  variance 求和，行为与 SiLU 一致，可以对 oracle 断言）；「NaN 出现在 raw x」
  单独写一条不对 oracle 断言、只锁定实测行为的用例。
"""

import pytest
import torch

from helpers import grid_steps, sqnr_db
from operators.fused_quant.pytorch import (
    quantize_per_token_fp8_ref,
    rmsnorm_quantized_fp8_ref,
    silu_and_mul_quantized_fp8_ref,
)
from operators.fused_quant.triton import rmsnorm_quantized_fp8, silu_and_mul_quantized_fp8

pytestmark = pytest.mark.gpu

FP8_MAX = 448.0
SCALE_REL_TOL = 1e-6
MAX_GRID_STEPS = 1
SQNR_MIN_DB = 20.0


def _assert_matches_oracle(
    q: torch.Tensor,
    scale: torch.Tensor,
    q_ref: torch.Tensor,
    scale_ref: torch.Tensor,
    signal: torch.Tensor,
    *,
    sqnr_min: float = SQNR_MIN_DB,
) -> None:
    assert q.shape == q_ref.shape and q.dtype == torch.float8_e4m3fn
    assert scale.shape == scale_ref.shape and scale.dtype == torch.float32

    denom = scale_ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
    scale_rel = ((scale - scale_ref).abs() / denom).max().item()
    assert scale_rel <= SCALE_REL_TOL, f"scale 相对误差 {scale_rel} 超过 {SCALE_REL_TOL}"

    q_f32, ref_f32 = q.float(), q_ref.float()
    nan_mask = torch.isnan(ref_f32)
    assert torch.equal(torch.isnan(q_f32), nan_mask), "NaN 位置必须逐位一致"
    finite_mask = ~nan_mask
    if not finite_mask.any():
        return
    steps = grid_steps(q_f32[finite_mask], ref_f32[finite_mask])
    assert int(steps.max()) <= MAX_GRID_STEPS, (
        f"FP8 网格步数差 {int(steps.max())} 超过容差 {MAX_GRID_STEPS}"
    )

    scale_bc = scale.unsqueeze(-1).expand_as(q_f32)
    scale_ref_bc = scale_ref.unsqueeze(-1).expand_as(ref_f32)
    dequant = q_f32[finite_mask] * scale_bc[finite_mask]
    dequant_ref = ref_f32[finite_mask] * scale_ref_bc[finite_mask]
    torch.testing.assert_close(dequant, dequant_ref, atol=FP8_MAX * 0.1, rtol=0.1)

    if sqnr_min > float("-inf"):
        sqnr = sqnr_db(dequant, signal.float()[finite_mask])
        assert sqnr >= sqnr_min, f"SQNR {sqnr:.1f} dB 低于门限 {sqnr_min} dB"


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 8, 33])
@pytest.mark.parametrize("k", [128, 2560, 999])
@pytest.mark.parametrize("has_residual", [False, True])
def test_rmsnorm_matches_oracle_across_shapes_and_dtypes(dtype, m, k, has_residual):
    """K 覆盖 head_dim(128 类)、hidden_size(2560 类)与非分块整倍数。"""
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
    w = (torch.randn(k, device="cuda", dtype=torch.float32) * 0.5 + 1.0).to(dtype)
    residual = (
        (torch.randn(m, k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
        if has_residual
        else None
    )

    got = rmsnorm_quantized_fp8(x, w, 1e-6, residual)
    ref = rmsnorm_quantized_fp8_ref(x, w, 1e-6, residual)
    if has_residual:
        q, scale, residual_out = got
        q_ref, scale_ref, residual_out_ref = ref
        torch.testing.assert_close(residual_out.float(), residual_out_ref.float())
    else:
        q, scale = got
        q_ref, scale_ref = ref

    # signal（量化前的信号）与 oracle 内部算出的 y 同一份，这里用 oracle 的反量化值
    # 作参照即可——SQNR 衡量的是「量化损失」，不是 kernel 与 oracle 的一致性。
    _assert_matches_oracle(q, scale, q_ref, scale_ref, q_ref.float() * scale_ref.unsqueeze(-1))


def test_rmsnorm_zero_output_row_scale_is_one():
    """weight=0 时整行输出恒为 0，scale 必须取 1.0 而非退化成 0/epsilon。"""
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(256, device="cuda", dtype=torch.bfloat16)
    q, scale = rmsnorm_quantized_fp8(x, w, 1e-6)
    assert float(q.float().abs().max()) == 0.0
    assert bool((scale == 1.0).all())


def test_rmsnorm_large_weight_saturates_without_nan():
    """weight 量级远超 448：输出必须饱和到 ±448，不产生 NaN/Inf。"""
    torch.manual_seed(1)
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16) * 5
    w = torch.full((256,), 2000.0, device="cuda", dtype=torch.bfloat16)
    q, scale = rmsnorm_quantized_fp8(x, w, 1e-6)
    assert bool(torch.isfinite(q.float()).all())
    assert float(q.float().abs().max()) <= FP8_MAX


def test_rmsnorm_nan_in_weight_only_poisons_that_position():
    """NaN 出现在 weight（逐元素乘，不参与 variance 求和）时行为与 SiLU/per_token 的
    隔离策略一致：只污染那一个输出位置，同行 scale 按忽略 NaN 的 absmax 计算。"""
    torch.manual_seed(2)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(256, device="cuda", dtype=torch.bfloat16)
    w[3] = float("nan")
    q, scale = rmsnorm_quantized_fp8(x, w, 1e-6)

    assert torch.isnan(q[0, 3].float())
    other = torch.ones(256, dtype=torch.bool, device="cuda")
    other[3] = False
    assert bool(torch.isfinite(q[0][other].float()).all())
    assert bool(torch.isfinite(scale).all() and (scale > 0).all())


def test_rmsnorm_nan_in_raw_input_poisons_whole_row_not_just_itself():
    """实测行为（不与 oracle 对拍，oracle 的隔离策略假设不适用于这条路径）：
    variance 是求和归约，raw x 里单个 NaN 会让整行 224 个输出全变 NaN、scale 也变
    NaN——这与 per-token 量化核（max 归约、天然忽略 NaN）的隔离行为不同，见
    `producer_fp8.py` 模块 docstring 的实测记录。"""
    torch.manual_seed(3)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    x[0, 5] = float("nan")
    w = torch.ones(256, device="cuda", dtype=torch.bfloat16)
    q, scale = rmsnorm_quantized_fp8(x, w, 1e-6)

    assert bool(torch.isnan(q[0].float()).all())
    assert torch.isnan(scale[0])
    # 未受影响的第二行必须完全正常。
    assert bool(torch.isfinite(q[1].float()).all())
    assert bool(torch.isfinite(scale[1]) and scale[1] > 0)


def test_rmsnorm_fp16_cast_overflow_saturates_instead_of_nan():
    """实测行为：raw x 含 Inf 会经 variance=Inf、rsqrt=0 退化成 NaN（不会命中本文件
    的 Inf 饱和分支，见模块 docstring）；真正命中该分支的是 FP16 窄 dtype 下
    `normalized*weight` 转换溢出产生的字面 Inf——outlier 位置正确饱和到 448。"""
    torch.manual_seed(4)
    x = torch.randn(4, 256, device="cuda", dtype=torch.float16) * 5
    x[0, 3] = 50.0
    w = torch.full((256,), 60000.0, device="cuda", dtype=torch.float16)
    q, scale = rmsnorm_quantized_fp8(x, w, 1e-6)
    assert bool(torch.isfinite(q.float()).all()), "转换溢出的 Inf 必须饱和而非产生 NaN"
    assert float(q.float().abs().max()) <= FP8_MAX


def test_rmsnorm_leading_dims_flatten_consistently_with_2d():
    x = torch.randn(2, 5, 256, device="cuda", dtype=torch.float16)
    w = torch.randn(256, device="cuda", dtype=torch.float16)
    q, scale = rmsnorm_quantized_fp8(x, w, 1e-6)
    q_flat, s_flat = rmsnorm_quantized_fp8(x.reshape(10, 256), w, 1e-6)
    assert tuple(q.shape) == (2, 5, 256) and tuple(scale.shape) == (2, 5)
    assert torch.equal(q.reshape(10, 256).float(), q_flat.float())
    assert torch.equal(scale.reshape(10), s_flat)


def test_rmsnorm_cuda_graph_capture_and_replay_matches_eager():
    torch.manual_seed(5)
    static_in = torch.randn(16, 256, device="cuda", dtype=torch.float16)
    w = torch.randn(256, device="cuda", dtype=torch.float16)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            rmsnorm_quantized_fp8(static_in, w, 1e-6)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q, graph_s = rmsnorm_quantized_fp8(static_in, w, 1e-6)

    for seed in range(3):
        torch.manual_seed(seed + 10)
        new_in = torch.randn(16, 256, device="cuda", dtype=torch.float16)
        static_in.copy_(new_in)
        graph.replay()
        torch.cuda.synchronize()
        eager_q, eager_s = rmsnorm_quantized_fp8(new_in, w, 1e-6)
        assert torch.equal(graph_q.float(), eager_q.float())
        assert torch.equal(graph_s, eager_s)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 8, 33])
@pytest.mark.parametrize("k", [128, 9728, 998])
def test_silu_matches_oracle_across_shapes_and_dtypes(dtype, m, k):
    """K 覆盖 Qwen3-4B 的 down_proj 输入（intermediate_size 类）与非分块整倍数。"""
    torch.manual_seed(6)
    x = (torch.randn(m, 2 * k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
    q, scale = silu_and_mul_quantized_fp8(x)
    q_ref, scale_ref = silu_and_mul_quantized_fp8_ref(x)
    _assert_matches_oracle(q, scale, q_ref, scale_ref, q_ref.float() * scale_ref.unsqueeze(-1))


def test_silu_zero_row_scale_is_one():
    x = torch.zeros(4, 512, device="cuda", dtype=torch.bfloat16)
    q, scale = silu_and_mul_quantized_fp8(x)
    assert float(q.float().abs().max()) == 0.0
    assert bool((scale == 1.0).all())


def test_silu_nan_element_only_poisons_itself_not_row_scale():
    torch.manual_seed(7)
    x = torch.full((2, 512), 1.0, device="cuda", dtype=torch.bfloat16)
    x[0, 3] = float("nan")
    x[0, 10] = 40.0
    q, scale = silu_and_mul_quantized_fp8(x)

    assert torch.isnan(q[0, 3].float())
    other = torch.ones(256, dtype=torch.bool, device="cuda")
    other[3] = False
    assert bool(torch.isfinite(q[0][other].float()).all())
    assert bool(torch.isfinite(scale).all() and (scale > 0).all())


def test_silu_positive_inf_gate_saturates_instead_of_producing_nan():
    """gate=+inf：silu(inf)=inf/(1+exp(-inf))=inf/1=inf，是字面 Inf，命中饱和分支。"""
    x = torch.full((1, 512), 1.0, device="cuda", dtype=torch.bfloat16)
    x[0, 5] = float("inf")
    q, scale = silu_and_mul_quantized_fp8(x)

    assert not torch.isnan(q[0, 5].float())
    assert float(q[0, 5].float()) == FP8_MAX
    assert float(scale[0]) == float("inf")


def test_silu_negative_inf_gate_produces_genuine_nan_not_saturation_bug():
    """gate=-inf：silu(-inf)=-inf/(1+exp(inf))=-inf/inf，IEEE 意义下就是 NaN
    （不定式），不是字面 Inf——这条路径永远不会命中本文件的 Inf 饱和分支，是 SiLU
    公式本身的数学结果，不是量化实现的缺陷。用真实探针确认后单独钉住这条行为，
    避免误当作"负 Inf 未饱和"的 bug 去改代码。"""
    x = torch.full((1, 512), 1.0, device="cuda", dtype=torch.bfloat16)
    x[0, 5] = float("-inf")
    q, scale = silu_and_mul_quantized_fp8(x)

    assert torch.isnan(q[0, 5].float())
    # 其它元素与 scale 仍必须正常，NaN 不扩散（SiLU 逐元素运算的隔离性质）。
    other = torch.ones(256, dtype=torch.bool, device="cuda")
    other[5] = False
    assert bool(torch.isfinite(q[0][other].float()).all())
    assert bool(torch.isfinite(scale[0]) and scale[0] > 0)


def test_silu_rejects_odd_last_dim():
    x = torch.randn(2, 511, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        silu_and_mul_quantized_fp8(x)


def test_silu_m_zero_short_circuits_without_kernel_launch():
    x = torch.empty(0, 512, device="cuda", dtype=torch.bfloat16)
    q, scale = silu_and_mul_quantized_fp8(x)
    assert tuple(q.shape) == (0, 256) and q.dtype == torch.float8_e4m3fn
    assert tuple(scale.shape) == (0,)


def test_silu_cuda_graph_capture_and_replay_matches_eager():
    torch.manual_seed(8)
    static_in = torch.randn(16, 512, device="cuda", dtype=torch.float16)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            silu_and_mul_quantized_fp8(static_in)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q, graph_s = silu_and_mul_quantized_fp8(static_in)

    for seed in range(3):
        torch.manual_seed(seed + 20)
        new_in = torch.randn(16, 512, device="cuda", dtype=torch.float16)
        static_in.copy_(new_in)
        graph.replay()
        torch.cuda.synchronize()
        eager_q, eager_s = silu_and_mul_quantized_fp8(new_in)
        assert torch.equal(graph_q.float(), eager_q.float())
        assert torch.equal(graph_s, eager_s)


# --------------------------------------------------------------------------
# CUDA backend（P4）：与 Triton 平级的第二个 FP8 producer 实现。
# 判据与上面的 Triton 用例完全相同——两个 backend 面对同一份数值契约，
# 各自独立对齐 `operators/fused_quant/pytorch/producer_fp8.py`，互相不当 oracle。
# --------------------------------------------------------------------------


def _cuda_producers():
    from operators.fused_quant.cuda import (
        rmsnorm_quantized_fp8 as rms_fn,
        silu_and_mul_quantized_fp8 as silu_fn,
    )

    return rms_fn, silu_fn


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 8, 33])
@pytest.mark.parametrize("k", [128, 2560, 999])
@pytest.mark.parametrize("has_residual", [False, True])
def test_cuda_rmsnorm_matches_oracle_across_shapes_and_dtypes(dtype, m, k, has_residual):
    """K=999 走标量路径、128/2560 走 16 字节向量化路径；两条同语义，判据不放宽。"""
    rms_fn, _ = _cuda_producers()
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
    w = (torch.randn(k, device="cuda", dtype=torch.float32) * 0.5 + 1.0).to(dtype)
    residual = (
        (torch.randn(m, k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
        if has_residual
        else None
    )

    out = rms_fn(x, w, 1e-6, residual)
    ref = rmsnorm_quantized_fp8_ref(x, w, 1e-6, residual)

    if has_residual:
        # residual_out 是模型 dtype 的确定性加法，没有量化环节，必须逐位相同。
        assert torch.equal(out[2], ref[2]), "residual_out 必须与 oracle 逐位相同"

    # signal 用 oracle 的反量化值，与 Triton 用例同口径：SQNR 衡量的是量化损失，
    # 参照必须是量化前的 y，而不是 kernel 的原始输入 x——给了 residual 时 y 来自
    # (x + residual)，拿 x 当参照会得到无意义的低 SQNR。
    _assert_matches_oracle(
        out[0], out[1], ref[0], ref[1], ref[0].float() * ref[1].unsqueeze(-1)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 8, 33])
@pytest.mark.parametrize("k", [128, 2560, 999])
def test_cuda_silu_matches_oracle_across_shapes_and_dtypes(dtype, m, k):
    _, silu_fn = _cuda_producers()
    torch.manual_seed(1)
    x = (torch.randn(m, 2 * k, device="cuda", dtype=torch.float32) * 2.0).to(dtype)
    q, scale = silu_fn(x)
    q_ref, scale_ref = silu_and_mul_quantized_fp8_ref(x)
    # 同上：signal 取 oracle 的反量化值，而不是 x 的 gate 段。
    _assert_matches_oracle(
        q, scale, q_ref, scale_ref, q_ref.float() * scale_ref.unsqueeze(-1)
    )


def test_cuda_rmsnorm_zero_output_row_scale_is_one():
    rms_fn, _ = _cuda_producers()
    x = torch.zeros(3, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    q, scale = rms_fn(x, w, 1e-6)
    assert float(q.float().abs().max()) == 0.0
    assert torch.equal(scale, torch.ones_like(scale))


def test_cuda_silu_zero_row_scale_is_one():
    _, silu_fn = _cuda_producers()
    x = torch.zeros(3, 1024, device="cuda", dtype=torch.bfloat16)
    q, scale = silu_fn(x)
    assert float(q.float().abs().max()) == 0.0
    assert torch.equal(scale, torch.ones_like(scale))


def test_cuda_silu_nan_element_only_poisons_itself_not_row_scale():
    """MaxOp 的 fmaxf 必须跳过 NaN，否则整行 scale 被污染成 NaN。"""
    _, silu_fn = _cuda_producers()
    x = torch.full((2, 256), 1.0, device="cuda", dtype=torch.bfloat16)
    x[0, 3] = float("nan")  # gate 侧 NaN
    q, scale = silu_fn(x)
    assert torch.isnan(q[0, 3].float())
    assert bool(torch.isfinite(scale).all()), "单个 NaN 不得污染该行 scale"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_producers_are_cuda_graph_capturable(dtype):
    rms_fn, silu_fn = _cuda_producers()
    x = torch.randn(8, 2560, device="cuda", dtype=dtype)
    w = torch.ones(2560, device="cuda", dtype=dtype)
    gate_up = torch.randn(8, 2 * 2560, device="cuda", dtype=dtype)

    eager_rms = rms_fn(x, w, 1e-6)  # extension 构建不进 capture
    eager_silu = silu_fn(gate_up)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap_rms = rms_fn(x, w, 1e-6)
        cap_silu = silu_fn(gate_up)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(cap_rms[0].view(torch.uint8), eager_rms[0].view(torch.uint8))
    assert torch.equal(cap_rms[1], eager_rms[1])
    assert torch.equal(cap_silu[0].view(torch.uint8), eager_silu[0].view(torch.uint8))
    assert torch.equal(cap_silu[1], eager_silu[1])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_layer_fp8_producer_backend_is_captured_at_construction(dtype):
    """层在构造期捕获 producer backend，而不是在 forward_quantized 里重读全局状态。

    ModelRunner 常在 set_quant_mode 的上下文里构造完各层后把开关重置；构造期捕获是
    RMSNorm/SiluAndMul 既有的不变式，FP8 分支必须遵守同一条。
    """
    from myvllm.layers.activation import SiluAndMul
    from myvllm.layers.layernorm import RMSNorm
    from myvllm.layers.linear import set_quant_mode, set_w8a8_fp8_producer_backend

    set_quant_mode("w8a8_fp8")
    set_w8a8_fp8_producer_backend("cuda")
    try:
        norm = RMSNorm(2560, eps=1e-6).cuda().to(dtype)
        activation = SiluAndMul().cuda()
        assert norm.fp8_producer_backend == activation.fp8_producer_backend == "cuda"

        norm.weight.data.uniform_(0.5, 1.5)
        x = torch.randn(33, 2560, device="cuda", dtype=dtype)
        gate_up = torch.randn(33, 2 * 2560, device="cuda", dtype=dtype)

        q_norm, s_norm = norm.forward_quantized(x)
        ref_norm = rmsnorm_quantized_fp8_ref(x, norm.weight, 1e-6)
        _assert_matches_oracle(
            q_norm, s_norm, ref_norm[0], ref_norm[1],
            ref_norm[0].float() * ref_norm[1].unsqueeze(-1),
        )

        q_silu, s_silu = activation.forward_quantized(gate_up)
        ref_silu = silu_and_mul_quantized_fp8_ref(gate_up)
        _assert_matches_oracle(
            q_silu, s_silu, ref_silu[0], ref_silu[1],
            ref_silu[0].float() * ref_silu[1].unsqueeze(-1),
        )
    finally:
        set_w8a8_fp8_producer_backend("triton")
        set_quant_mode(None)


def test_fp8_quant_per_token_entry_dispatches_on_backend():
    """未融合路径的 FP8 激活量化同样受 Config 的 producer backend 控制。"""
    from myvllm.layers import quant as quant_module

    x = torch.randn(16, 2560, device="cuda", dtype=torch.bfloat16)
    assert quant_module.get_fp8_quant_backend() == "triton"
    try:
        quant_module.set_fp8_quant_backend("cuda")
        assert quant_module.get_fp8_quant_backend() == "cuda"
        q, scale = quant_module.fp8_quant_per_token(x)
        q_ref, scale_ref = quantize_per_token_fp8_ref(x)
        _assert_matches_oracle(
            q, scale, q_ref, scale_ref, q_ref.float() * scale_ref.unsqueeze(-1)
        )
        with pytest.raises(ValueError, match="必须是"):
            quant_module.set_fp8_quant_backend("cutlass")
    finally:
        quant_module.set_fp8_quant_backend("triton")
