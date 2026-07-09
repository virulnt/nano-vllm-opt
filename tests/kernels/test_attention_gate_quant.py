"""Attention gate producer 的独立公式对拍；gate 保留 Q/G split 的真实 stride。"""

import pytest
import torch
from helpers import grid_steps

pytestmark = pytest.mark.gpu


def _reference(x, gate):
    # 与 eager 模型一致，sigmoid 和乘法各舍回一次 model dtype；不复用量化 helper。
    y = (x * torch.sigmoid(gate)).float()
    amax = torch.where(torch.isnan(y), 0.0, y.abs()).flatten(1).amax(-1)
    scale = torch.where(amax == 0, 1.0, amax / 448.0)
    scaled = y / scale[:, None, None]
    scaled = torch.where(torch.isinf(y), y.sign() * 448.0, scaled)
    return scaled.clamp(-448, 448).to(torch.float8_e4m3fn), scale


def _assert_matches(x, gate):
    from operators.fused_quant.cuda import attention_gate_quantized_fp8

    q, scale = attention_gate_quantized_fp8(x, gate)
    q_ref, scale_ref = _reference(x, gate)
    torch.cuda.synchronize()
    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert q.is_contiguous() and scale.shape == (x.shape[0],)
    assert scale.dtype == torch.float32 and q.device == scale.device == x.device
    torch.testing.assert_close(scale, scale_ref, rtol=1e-6, atol=0)
    assert torch.equal(q.float().isnan(), q_ref.float().isnan())
    finite = q_ref.float().isfinite()
    if finite.any():
        steps = grid_steps(q.float()[finite], q_ref.float()[finite])
        # 独立 exp/div 在 FP8 midpoint 附近最多允许相邻一格，不以宽泛绝对误差掩盖错误。
        assert int(steps.max()) <= 1, f"FP8 grid steps: {int(steps.max())}"
    return q, scale


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 16, 256), (17, 16, 256), (3, 5, 129), (2, 1, 1)])
def test_attention_gate_quant_matches_oracle(dtype, shape):
    torch.manual_seed(19)
    m, h, d = shape
    # token/head 均有 padding，storage offset 非零；不能把 gate 当成连续 [M,H*D]。
    x = torch.randn(m * 2, h, d + 1, device="cuda", dtype=dtype)[::2, :, 1:]
    gate = torch.randn(m * 2, h, d * 2, device="cuda", dtype=dtype)[::2, :, d:]
    _assert_matches(x, gate)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["zero", "constant", "outlier", "tiny", "extreme", "nonfinite"])
def test_attention_gate_quant_edges(dtype, case):
    x = torch.ones(3, 5, 129, device="cuda", dtype=dtype)
    gate = torch.zeros_like(x)
    if case == "zero":
        x.zero_()
    elif case == "outlier":
        x[0, 2, 7] = 60000
        gate[0, 2, 7] = 12
    elif case == "tiny":
        x.fill_(torch.finfo(dtype).tiny)
        x[..., ::3] = 0
        x[..., 1::3] *= 0.25
    elif case == "extreme":
        x.fill_(torch.finfo(dtype).max)
        gate[:, ::2] = -80
        gate[:, 1::2] = 80
    elif case == "nonfinite":
        gate[0, 0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")], device="cuda")
        x[1, 0, :2] = torch.tensor([float("inf"), -float("inf")], device="cuda")
        x[2] = float("nan")
    q, scale = _assert_matches(x, gate)
    if case == "zero":
        assert torch.count_nonzero(q.float()).item() == 0
        assert torch.equal(scale, torch.ones_like(scale))


def test_attention_gate_quant_empty():
    from operators.fused_quant.cuda import attention_gate_quantized_fp8

    x = torch.empty(0, 16, 256, device="cuda", dtype=torch.float16)
    q, scale = attention_gate_quantized_fp8(x, x)
    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert scale.shape == (0,) and scale.dtype == torch.float32


@pytest.mark.parametrize("case, message", [
    ("cpu", "CUDA"), ("dtype", "fp16/bf16"), ("gate_dtype", "dtype"),
    ("rank", "shape"), ("shape", "identical shapes"),
    ("stride", "contiguous last dimension"), ("zero_head", "positive"),
    ("zero_dim", "positive"), ("smem", "shared memory"),
])
def test_attention_gate_quant_rejects_invalid_inputs(case, message):
    from operators.fused_quant.cuda import attention_gate_quantized_fp8

    x = torch.ones(2, 3, 128, device="cuda", dtype=torch.float16)
    gate = torch.ones_like(x)
    if case == "cpu":
        gate = gate.cpu()
    elif case == "dtype":
        x, gate = x.float(), gate.float()
    elif case == "gate_dtype":
        gate = gate.bfloat16()
    elif case == "rank":
        x, gate = x.flatten(1), gate.flatten(1)
    elif case == "shape":
        gate = gate[:, :1]
    elif case == "stride":
        x, gate = x[..., ::2], gate[..., ::2]
    elif case == "zero_head":
        x, gate = x[:, :0], gate[:, :0]
    elif case == "zero_dim":
        x, gate = x[..., :0], gate[..., :0]
    elif case == "smem":
        x = torch.ones(1, 1024, 1024, device="cuda", dtype=torch.float16)
        gate = x
    with pytest.raises(RuntimeError, match=message):
        attention_gate_quantized_fp8(x, gate)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_gate_quant_current_stream_and_graph_replay(dtype):
    from operators.fused_quant.cuda import attention_gate_quantized_fp8

    torch.manual_seed(20)
    x = torch.randn(3, 16, 256, device="cuda", dtype=dtype)
    packed = torch.randn(3, 16, 512, device="cuda", dtype=dtype)
    gate = packed[..., 256:]
    attention_gate_quantized_fp8(x, gate)  # JIT 不进入 capture。
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            q, scale = attention_gate_quantized_fp8(x, gate)
        for _ in range(3):
            x.normal_()
            gate.normal_()
            graph.replay()
            ref_q, ref_scale = _reference(x, gate)
            stream.synchronize()
            torch.testing.assert_close(scale, ref_scale, rtol=1e-6, atol=0)
            assert int(grid_steps(q.float(), ref_q.float()).max()) <= 1
    torch.cuda.current_stream().wait_stream(stream)
