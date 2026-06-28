"""RMSNorm/SiluAndMul producer fusion 的数值与 CUDA graph 门禁。"""

import pytest
import torch
from torch import nn

from myvllm.layers.activation import SiluAndMul
from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.linear import set_quant_mode
from myvllm.layers.quant import quant_per_token, quant_per_token_reference
from operators.fused_quant.triton import rmsnorm as rmsnorm_standalone
from operators.fused_quant.triton import silu_and_mul as silu_and_mul_standalone


@pytest.fixture
def int8_execution_plan():
    """RMSNorm/SiluAndMul 在 __init__ 时捕获执行方案（与 LinearBase 同一模式，
    见 layernorm.py/activation.py 的注释），本文件测的是 INT8 融合量化核，需要在
    构造前显式声明这个方案，不能再依赖旧版"forward_quantized 硬编码 INT8"的隐式
    假设（该假设随 Commit 5 引入 FP8 分支后不再成立）。"""
    set_quant_mode("w8a8_int8")
    try:
        yield
    finally:
        set_quant_mode(None)


def _compiled_rmsnorm_reference(norm, x, residual):
    """复现 Inductor 实际融合后的 opmath 精度，而非禁用 compile 的 eager 舍入。"""
    source = x.float() if residual is None else x.float() + residual.float()
    variance = source.square().mean(dim=-1, keepdim=True)
    output = (
        source * torch.rsqrt(variance + norm.eps) * norm.weight.float()
    ).to(x.dtype)
    residual_out = source.to(x.dtype) if residual is not None else None
    return output, residual_out


def _compiled_silu_and_mul_reference(x):
    """复现 Inductor 在单 kernel 内以 FP32 opmath 执行 SiLU 与乘法的语义。"""
    gate, up = x.chunk(2, dim=-1)
    return (gate.float() / (1.0 + torch.exp(-gate.float())) * up.float()).to(
        x.dtype
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,k", [(1, 2560), (33, 3584)])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm_forward_quantized_matches_compiled_chain(
    dtype, m, k, with_residual, int8_execution_plan
):
    torch.manual_seed(m + k)
    norm = RMSNorm(k, eps=1e-6).cuda().to(dtype)
    norm.weight.data.uniform_(0.5, 1.5)
    x = (torch.randn(m, k, device="cuda", dtype=dtype) * 0.5).contiguous()
    residual = (
        (torch.randn_like(x) * 0.25).contiguous() if with_residual else None
    )

    # conftest 为测试稳定性禁用了 torch.compile，因此显式构造生产编译路径的
    # reference，避免 eager 在 norm 与 weight 之间插入额外的低精度舍入。
    reference_fp, reference_residual = _compiled_rmsnorm_reference(
        norm, x, residual
    )
    expected_q, expected_scale = quant_per_token(reference_fp)

    actual = norm.forward_quantized(x, residual)
    if with_residual:
        actual_q, actual_scale, actual_residual = actual
        assert torch.equal(actual_residual, reference_residual)
    else:
        actual_q, actual_scale = actual
    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm_forward_quantized_zero_rows(dtype, int8_execution_plan):
    norm = RMSNorm(256).cuda().to(dtype)
    x = torch.zeros(4, 256, device="cuda", dtype=dtype)
    x_q, scale = norm.forward_quantized(x)
    assert torch.count_nonzero(x_q) == 0
    assert torch.equal(scale, torch.ones_like(scale))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rmsnorm_forward_quantized_supports_strided_residual_rows(
    dtype, int8_execution_plan
):
    torch.manual_seed(7)
    norm = RMSNorm(256, eps=1e-6).cuda().to(dtype)
    x = torch.randn(5, 256, device="cuda", dtype=dtype)
    residual = torch.randn(10, 256, device="cuda", dtype=dtype)[::2]
    assert residual.stride(0) != x.stride(0)
    reference_fp, reference_residual = _compiled_rmsnorm_reference(
        norm, x, residual
    )
    expected_q, expected_scale = quant_per_token(reference_fp)

    actual_q, actual_scale, actual_residual = norm.forward_quantized(x, residual)

    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_scale, expected_scale)
    assert torch.equal(actual_residual, reference_residual)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,k", [(1, 2560), (33, 9728)])
def test_silu_and_mul_forward_quantized_matches_compiled_chain(
    dtype, m, k, int8_execution_plan
):
    torch.manual_seed(m + k)
    activation = SiluAndMul().cuda()
    x = (torch.randn(m, 2 * k, device="cuda", dtype=dtype) * 0.5).contiguous()
    expected_q, expected_scale = quant_per_token(
        _compiled_silu_and_mul_reference(x)
    )

    actual_q, actual_scale = activation.forward_quantized(x)

    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_standalone_triton_producers_match_independent_fp32_reference(dtype):
    torch.manual_seed(29)
    m, k = 7, 256
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn(k, device="cuda", dtype=dtype)
    expected_rms, expected_residual = _compiled_rmsnorm_reference(
        type("Norm", (), {"eps": 1e-6, "weight": weight})(), x, residual
    )
    actual_rms, actual_residual = rmsnorm_standalone(x, weight, 1e-6, residual)
    torch.testing.assert_close(actual_rms, expected_rms, rtol=0, atol=0)
    torch.testing.assert_close(actual_residual, expected_residual, rtol=0, atol=0)

    gate_up = torch.randn(m, 2 * k, device="cuda", dtype=dtype)
    actual_silu = silu_and_mul_standalone(gate_up)
    expected_silu = _compiled_silu_and_mul_reference(gate_up)
    torch.testing.assert_close(actual_silu, expected_silu, rtol=1e-3, atol=5e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_explicit_cuda_int8_producer_backend_matches_compiled_contract(dtype):
    """CUDA is opt-in; instances capture it during construction, not in forward()."""
    from myvllm.layers.linear import set_w8a8_int8_producer_backend

    set_quant_mode("w8a8_int8")
    set_w8a8_int8_producer_backend("cuda")
    try:
        norm = RMSNorm(2560, eps=1e-6).cuda().to(dtype)
        activation = SiluAndMul().cuda()
        assert norm.int8_producer_backend == activation.int8_producer_backend == "cuda"
        norm.weight.data.uniform_(0.5, 1.5)
        x = torch.randn(33, 2560, device="cuda", dtype=dtype)
        gate_up = torch.randn(33, 2 * 9728, device="cuda", dtype=dtype)

        expected_norm, _ = _compiled_rmsnorm_reference(norm, x, None)
        expected_norm_q, expected_norm_s = quant_per_token(expected_norm)
        actual_norm_q, actual_norm_s = norm.forward_quantized(x)
        expected_silu_q, expected_silu_s = quant_per_token(_compiled_silu_and_mul_reference(gate_up))
        actual_silu_q, actual_silu_s = activation.forward_quantized(gate_up)

        for actual_q, actual_s, expected_q, expected_s in (
            (actual_norm_q, actual_norm_s, expected_norm_q, expected_norm_s),
            (actual_silu_q, actual_silu_s, expected_silu_q, expected_silu_s),
        ):
            assert (actual_q.int() - expected_q.int()).abs().max().item() <= 1
            assert (actual_q != expected_q).float().mean().item() <= 1e-3
            torch.testing.assert_close(actual_s, expected_s, rtol=1e-5, atol=0.0)
    finally:
        set_w8a8_int8_producer_backend("triton")
        set_quant_mode(None)


@pytest.mark.gpu
def test_fused_quantized_producers_are_cuda_graph_capturable(int8_execution_plan):
    dtype = torch.bfloat16
    norm = RMSNorm(2560).cuda().to(dtype)
    activation = SiluAndMul().cuda()
    static_norm = torch.randn(8, 2560, device="cuda", dtype=dtype)
    static_gate_up = torch.randn(8, 2 * 9728, device="cuda", dtype=dtype)

    norm.forward_quantized(static_norm)
    activation.forward_quantized(static_gate_up)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        norm_q, norm_scale = norm.forward_quantized(static_norm)
        act_q, act_scale = activation.forward_quantized(static_gate_up)

    for seed in range(3):
        torch.manual_seed(seed + 1)
        new_norm = torch.randn_like(static_norm)
        new_gate_up = torch.randn_like(static_gate_up)
        static_norm.copy_(new_norm)
        static_gate_up.copy_(new_gate_up)
        graph.replay()
        torch.cuda.synchronize()
        eager_norm_q, eager_norm_scale = norm.forward_quantized(new_norm)
        eager_act_q, eager_act_scale = activation.forward_quantized(new_gate_up)
        actual = (norm_q, norm_scale, act_q, act_scale)
        expected = (eager_norm_q, eager_norm_scale, eager_act_q, eager_act_scale)
        for got, want in zip(actual, expected):
            assert torch.equal(got, want)


class _LinearStub(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.output = output
        self.quantized_args = None
        self.plain_arg = None

    def forward(self, x):
        self.plain_arg = x
        return self.output

    def forward_quantized(self, *args):
        self.quantized_args = args
        return self.output


class _ActivationStub(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.output = output
        self.arg = None

    def forward_quantized(self, x):
        self.arg = x
        return self.output


def test_qwen3_mlp_quantized_chain_connects_three_fused_stages():
    from myvllm.models.qwen3 import Qwen3MLP

    mlp = Qwen3MLP.__new__(Qwen3MLP)
    nn.Module.__init__(mlp)
    gate_up = torch.randn(2, 16)
    down_q = torch.randint(-127, 128, (2, 8), dtype=torch.int8)
    down_scale = torch.rand(2)
    result = torch.randn(2, 4)
    mlp.gate_up_proj = _LinearStub(gate_up)
    mlp.act_fn = _ActivationStub((down_q, down_scale))
    mlp.down_proj = _LinearStub(result)
    x_q = torch.randint(-127, 128, (2, 4), dtype=torch.int8)
    x_scale = torch.rand(2)

    actual = mlp.forward_quantized(x_q, x_scale)

    assert actual is result
    assert mlp.gate_up_proj.quantized_args[0] is x_q
    assert mlp.gate_up_proj.quantized_args[1] is x_scale
    assert mlp.act_fn.arg is gate_up
    assert mlp.down_proj.quantized_args[0] is down_q
    assert mlp.down_proj.quantized_args[1] is down_scale


class _RotaryStub(nn.Module):
    def forward(self, positions, q, k):
        return q, k


class _AttentionStub(nn.Module):
    def forward(self, q, k, v):
        return q


def test_qwen3_attention_quantized_chain_keeps_o_proj_on_dynamic_a8():
    from myvllm.models.qwen3 import Qwen3Attention

    attention = Qwen3Attention.__new__(Qwen3Attention)
    nn.Module.__init__(attention)
    attention.q_size = 4
    attention.kv_size = 2
    attention.num_heads = 2
    attention.num_kv_heads = 1
    attention.head_dim = 2
    attention.qkv_bias = False
    qkv = torch.randn(3, 8)
    result = torch.randn(3, 4)
    attention.qkv_proj = _LinearStub(qkv)
    attention.q_norm = nn.Identity()
    attention.k_norm = nn.Identity()
    attention.rotary_emb = _RotaryStub()
    attention.attn = _AttentionStub()
    attention.o_proj = _LinearStub(result)
    x_q = torch.randint(-127, 128, (3, 4), dtype=torch.int8)
    x_scale = torch.rand(3)

    actual = attention.forward_quantized(torch.arange(3), x_q, x_scale)

    assert actual is result
    assert attention.qkv_proj.quantized_args[0] is x_q
    assert attention.qkv_proj.quantized_args[1] is x_scale
    assert attention.o_proj.plain_arg.shape == (3, 4)
    assert attention.o_proj.quantized_args is None


class _NormStub(nn.Module):
    def __init__(self, without_residual, with_residual):
        super().__init__()
        self.without_residual = without_residual
        self.with_residual = with_residual
        self.calls = []

    def forward_quantized(self, x, residual=None):
        self.calls.append((x, residual))
        return self.without_residual if residual is None else self.with_residual


def test_qwen3_decoder_w8a8_connects_norm_producers_to_consumers():
    from myvllm.models.qwen3 import Qwen3DecoderLayer

    layer = Qwen3DecoderLayer.__new__(Qwen3DecoderLayer)
    nn.Module.__init__(layer)
    layer.w8a8 = True
    first_q = torch.ones(2, 4, dtype=torch.int8)
    first_scale = torch.ones(2)
    second_q = torch.full((2, 4), 2, dtype=torch.int8)
    second_scale = torch.full((2,), 2.0)
    residual_out = torch.randn(2, 4)
    attention_out = torch.randn(2, 4)
    mlp_out = torch.randn(2, 4)
    layer.input_layernorm = _NormStub(
        (first_q, first_scale), (first_q, first_scale, residual_out)
    )
    layer.post_attention_layernorm = _NormStub(
        (second_q, second_scale), (second_q, second_scale, residual_out)
    )
    layer.self_attn = _LinearStub(attention_out)
    layer.mlp = _LinearStub(mlp_out)
    hidden = torch.randn(2, 4)

    positions = torch.arange(2)
    actual_hidden, actual_residual = layer(positions, hidden, None)

    assert actual_hidden is mlp_out
    assert actual_residual is residual_out
    assert layer.self_attn.quantized_args[0] is positions
    assert layer.self_attn.quantized_args[1] is first_q
    assert layer.self_attn.quantized_args[2] is first_scale
    assert layer.mlp.quantized_args[0] is second_q
    assert layer.mlp.quantized_args[1] is second_scale
    assert layer.post_attention_layernorm.calls[0][0] is attention_out
    assert layer.post_attention_layernorm.calls[0][1] is hidden


@pytest.mark.parametrize(
    ("mode", "expected"),
    [(None, False), ("int8", False), ("w4a16", False), ("w8a8_int8", True)],
)
def test_qwen3_decoder_enables_fusion_only_for_formal_w8a8(mode, expected, monkeypatch):
    from transformers import Qwen3Config
    from myvllm.layers.linear import set_quant_mode, set_w8a8_producer_fusion
    from myvllm.models.qwen3 import Qwen3DecoderLayer

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    config = Qwen3Config(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        attention_bias=False,
    )
    set_quant_mode(mode)
    set_w8a8_producer_fusion(True)
    try:
        layer = Qwen3DecoderLayer(config)
        assert layer.w8a8 is expected
    finally:
        set_quant_mode(None)


def test_qwen3_decoder_can_disable_formal_w8a8_producer_fusion(monkeypatch):
    from transformers import Qwen3Config
    from myvllm.layers.linear import set_quant_mode, set_w8a8_producer_fusion
    from myvllm.models.qwen3 import Qwen3DecoderLayer

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    config = Qwen3Config(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        attention_bias=False,
    )
    set_quant_mode("w8a8_int8")
    set_w8a8_producer_fusion(False)
    try:
        assert not Qwen3DecoderLayer(config).w8a8
    finally:
        set_w8a8_producer_fusion(True)
        set_quant_mode(None)


# --- 生产入口 quant_per_token 的后端选择（P3） --------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 2560), (7, 2560), (512, 9728)])
def test_quant_per_token_backends_each_match_independent_oracle(dtype, shape):
    """两个后端各自对齐 float64 oracle，互相不当 oracle。

    刻意**不**断言两者逐位相同：它们的 row absmax 归约顺序不同，FP32 scale 会差最后
    一个 ULP，足以把落在舍入分界上的元素推到相邻整数。实测（512x9728、bf16）payload
    差异 1184/4.98M ≈ 0.024%、幅度恒为 1。判据沿用本文件
    `test_explicit_cuda_int8_producer_backend_matches_compiled_contract` 已确立的同
    一套阈值，而不是为新测试另立一套。
    """
    from myvllm.layers import quant as quant_module

    torch.manual_seed(3)
    x = torch.randn(shape, device="cuda", dtype=dtype) * 3.0
    expected_q, expected_s = quant_per_token_reference(x)

    quant_module.set_int8_quant_backend("triton")
    try:
        q_triton, s_triton = quant_module.quant_per_token(x)
        quant_module.set_int8_quant_backend("cuda")
        q_cuda, s_cuda = quant_module.quant_per_token(x)
    finally:
        quant_module.set_int8_quant_backend("triton")

    for name, q, s in (("triton", q_triton, s_triton), ("cuda", q_cuda, s_cuda)):
        assert q.dtype == torch.int8, f"{name} payload dtype {q.dtype}"
        assert s.dtype == torch.float32, f"{name} scale dtype {s.dtype}"
        max_ulp = (q.int() - expected_q.int()).abs().max().item()
        diff_frac = (q != expected_q).float().mean().item()
        assert max_ulp <= 1, f"{name} payload 偏离 oracle {max_ulp} ULP"
        assert diff_frac <= 1e-3, f"{name} payload 差异比例 {diff_frac:.2e} 超过 1e-3"
        torch.testing.assert_close(s, expected_s, rtol=1e-5, atol=0.0)


@pytest.mark.gpu
def test_quant_per_token_backend_switch_is_observable():
    """setter/getter 成对生效，且未知取值显式报错而不是静默留在旧后端。"""
    from myvllm.layers import quant as quant_module

    assert quant_module.get_int8_quant_backend() == "triton"
    try:
        quant_module.set_int8_quant_backend("cuda")
        assert quant_module.get_int8_quant_backend() == "cuda"
        with pytest.raises(ValueError, match="必须是"):
            quant_module.set_int8_quant_backend("cutlass")
        assert quant_module.get_int8_quant_backend() == "cuda", "报错后不得改变状态"
    finally:
        quant_module.set_int8_quant_backend("triton")
