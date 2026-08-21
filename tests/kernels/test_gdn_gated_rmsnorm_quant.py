"""GDN Gated RMSNorm + FP8 quant CUDA kernel 对拍。

oracle 是 ``operators.gdn.pytorch`` 的独立公式，既不导入 native extension，也不复用其
归约或量化 helper。测试覆盖 Qwen3.5-4B 的 32 个 value heads、K=128、尾块、零输出与输入契约。
"""

import pytest
import torch
from helpers import grid_steps

from operators.gdn.cuda import gated_rmsnorm_quantized_fp8
from operators.gdn.pytorch import gated_rmsnorm_quantized_fp8_ref

pytestmark = pytest.mark.gpu

# CUDA CTA reduction 和 PyTorch 的归约/模型 dtype cast 顺序独立；两者最终 absmax 可相差
# 一个 BF16 ULP（相对误差 1/128）。payload 另以一格 FP8 网格严格门禁，不能只靠此容差。
SCALE_REL_TOL = 8e-3


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 32, 128), (17, 32, 128), (2, 3, 128), (5, 3, 129)])
def test_gated_rmsnorm_quantized_fp8_matches_independent_oracle(dtype, shape):
    """每个 head 独立归一化、每个 token 统一量化，另覆盖非对齐尾块。"""
    torch.manual_seed(0)
    x = (torch.randn(shape, device="cuda", dtype=torch.float32) * 2).to(dtype)
    gate = (torch.randn(shape, device="cuda", dtype=torch.float32) * 2).to(dtype)
    weight = (torch.randn(shape[-1], device="cuda", dtype=torch.float32) * 0.5 + 1).to(dtype)

    q, scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)
    q_ref, scale_ref = gated_rmsnorm_quantized_fp8_ref(x, gate, weight, 1e-6)

    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert scale.shape == x.shape[:1] and scale.dtype == torch.float32
    torch.testing.assert_close(scale, scale_ref, rtol=SCALE_REL_TOL, atol=1e-7)

    steps = grid_steps(q.float(), q_ref.float())
    assert int(steps.max()) <= 1, f"FP8 网格步数差 {int(steps.max())} 超过 1"

    dequant = q.float() * scale[:, None, None]
    dequant_ref = q_ref.float() * scale_ref[:, None, None]
    torch.testing.assert_close(dequant, dequant_ref, rtol=0.1, atol=44.8)


def test_gated_rmsnorm_quantized_fp8_zero_output_has_unit_scale():
    """gate 为零时 SiLU(gate) 为零，scale 不能退化为零或 epsilon。"""
    x = torch.randn(4, 32, 128, device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros_like(x)
    weight = torch.ones(128, device="cuda", dtype=torch.bfloat16)

    q, scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)

    assert float(q.float().abs().max()) == 0.0
    assert bool((scale == 1.0).all())


def test_gated_rmsnorm_quantized_fp8_empty_token_dimension_never_launches():
    x = torch.empty(0, 32, 128, device="cuda", dtype=torch.float16)
    gate = torch.empty_like(x)
    weight = torch.ones(128, device="cuda", dtype=torch.float16)

    q, scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)

    assert tuple(q.shape) == (0, 32, 128) and q.dtype == torch.float8_e4m3fn
    assert tuple(scale.shape) == (0,)


def test_gated_rmsnorm_quantized_fp8_rejects_mismatched_gate_shape():
    x = torch.randn(2, 32, 128, device="cuda", dtype=torch.float16)
    gate = torch.randn(2, 16, 128, device="cuda", dtype=torch.float16)
    weight = torch.ones(128, device="cuda", dtype=torch.float16)

    with pytest.raises(RuntimeError, match="identical shapes"):
        gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)


def test_gated_rmsnorm_quantized_fp8_rejects_noncontiguous_last_dimension():
    x = torch.randn(2, 32, 128, 2, device="cuda", dtype=torch.float16)[..., 0]
    gate = torch.randn_like(x)
    weight = torch.ones(128, device="cuda", dtype=torch.float16)

    with pytest.raises(RuntimeError, match="contiguous last dimension"):
        gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gated_rmsnorm_quantized_fp8_is_cuda_graph_capturable(dtype):
    x = torch.randn(4, 32, 128, device="cuda", dtype=dtype)
    gate = torch.randn_like(x)
    weight = torch.ones(128, device="cuda", dtype=dtype)

    eager_q, eager_scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_q, captured_scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(captured_q.view(torch.uint8), eager_q.view(torch.uint8))
    assert torch.equal(captured_scale, eager_scale)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["constant", "outlier", "tiny", "nan_gate", "nan_head", "nan_token", "overflow"])
def test_gdn_quant_numerical_boundaries(dtype, case):
    x = torch.ones(2, 3, 129, device="cuda", dtype=dtype)
    gate = torch.ones_like(x)
    weight = torch.ones(129, device="cuda", dtype=dtype)
    if case == "outlier":
        x[0, 1, 0] = 60000
    elif case == "tiny":
        weight.fill_(1e-36 if dtype == torch.bfloat16 else torch.finfo(dtype).tiny)
        gate[..., ::3] = 0
        gate[..., 1::3] = 0.25
    elif case == "nan_gate":
        gate[0, 1, 3] = float("nan")
    elif case == "nan_head":
        x[0, 1, 3] = float("nan")
    elif case == "nan_token":
        x[0] = float("nan")
    elif case == "overflow":
        weight.fill_(torch.finfo(dtype).max)
        gate.fill_(2)
        gate[..., ::2] = 0

    q, scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)
    q_ref, scale_ref = gated_rmsnorm_quantized_fp8_ref(x, gate, weight, 1e-6)
    torch.cuda.synchronize()
    torch.testing.assert_close(scale, scale_ref, rtol=SCALE_REL_TOL, atol=0)
    assert torch.equal(q.float().isnan(), q_ref.float().isnan())
    finite = q_ref.float().isfinite()
    assert int(grid_steps(q.float()[finite], q_ref.float()[finite]).max()) <= 1
    if case == "tiny":
        assert torch.count_nonzero(q.float()[..., ::3]).item() == 0, "零不能因 reciprocal 溢出而饱和"
    elif case == "nan_token":
        assert scale[0].item() == 1.0 and q[0].float().isnan().all()
    elif case == "nan_head":
        assert q[0, 1].float().isnan().all()
        assert q.float()[0, [0, 2]].isfinite().all(), "单个 head 的 RMS NaN 不应污染其他 head"
    elif case == "overflow":
        assert scale.isinf().all() and q.float().isfinite().all()
        assert (q.float()[..., 1::2] == 448).all()


def test_gdn_quant_shared_memory_precheck_counts_scratch():
    from operators.gdn.cuda import load_extension

    # Python metadata 暴露的是含 static+dynamic 的整块上限；H=1 时 row+rms 恰好用完该上限。
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    k = limit // 4 - 1
    x = torch.ones(1, 1, k, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="operators.gdn.cuda needs.*shared memory"):
        load_extension().gated_rmsnorm_quantized_fp8(x, x, x.flatten(), 1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gdn_quant_accepts_independent_head_and_token_strides(dtype):
    torch.manual_seed(21)
    x = torch.randn(10, 3, 130, device="cuda", dtype=dtype)[::2, :, 1:]
    gate = torch.randn(5, 3, 258, device="cuda", dtype=dtype)[..., 129:]
    weight = torch.ones(129, device="cuda", dtype=dtype)
    q, scale = gated_rmsnorm_quantized_fp8(x, gate, weight, 1e-6)
    q_ref, scale_ref = gated_rmsnorm_quantized_fp8_ref(x, gate, weight, 1e-6)
    torch.cuda.synchronize()
    torch.testing.assert_close(scale, scale_ref, rtol=SCALE_REL_TOL, atol=0)
    assert int(grid_steps(q.float(), q_ref.float()).max()) <= 1


@pytest.mark.parametrize("backend, expected", [("cuda", True), ("triton", False)])
def test_qwen35_gated_norm_captures_fp8_cuda_dispatch(backend, expected):
    from myvllm.layers.linear import set_quant_mode, set_w8a8_fp8_producer_backend
    from myvllm.models.qwen3_5 import Qwen3_5RMSNormGated

    set_quant_mode("w8a8_fp8")
    set_w8a8_fp8_producer_backend(backend)
    try:
        norm = Qwen3_5RMSNormGated(128)
        assert norm.fp8_quantized_output is expected
    finally:
        set_w8a8_fp8_producer_backend("triton")
        set_quant_mode(None)
