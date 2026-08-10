"""W8A8 producer/Linear 的独立 CUDA graph 与路径计数门禁。"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.linear import (
    ColumnParallelLinear,
    set_quant_mode,
    set_w8a8_path_metrics,
)
from myvllm.quant.dispatch import (
    new_w8a8_path_metrics,
    read_w8a8_path_metrics,
)


@pytest.fixture(scope="module", autouse=True)
def _dist():
    if not dist.is_initialized():
        dist.init_process_group(
            "gloo", init_method="tcp://localhost:29607", world_size=1, rank=0
        )
    yield


def _make_pipeline(k=256, n=384):
    set_quant_mode("w8a8_int8")
    try:
        norm = RMSNorm(k).cuda().to(torch.bfloat16)
        linear = ColumnParallelLinear(k, n).cuda()
        linear.weight.data.random_(-127, 128)
        linear.weight_scale.copy_(torch.rand_like(linear.weight_scale) * 0.01 + 1e-3)
        return norm, linear
    finally:
        set_quant_mode(None)


@pytest.mark.gpu
@pytest.mark.parametrize("batch_size", [1, 8, 16])
def test_w8a8_graph_replays_ten_inputs_without_allocation_growth(batch_size):
    torch.manual_seed(batch_size)
    norm, linear = _make_pipeline()
    metrics = new_w8a8_path_metrics("cuda")
    set_w8a8_path_metrics(metrics)
    static_input = torch.randn(batch_size, 256, device="cuda", dtype=torch.bfloat16)

    # JIT/autotune 均在 capture 前完成；capture 后输出地址归 graph pool 固定。
    q, scale = norm.forward_quantized(static_input)
    linear.forward_quantized(q, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q, graph_scale = norm.forward_quantized(static_input)
        graph_output = linear.forward_quantized(graph_q, graph_scale)
    torch.cuda.synchronize()
    metrics.zero_()
    allocated_after_capture = torch.cuda.memory_allocated()

    # eager oracle 不计入路径指标；已捕获 graph 仍持有原 metrics device 地址。
    set_w8a8_path_metrics(None)
    for seed in range(10):
        torch.manual_seed(1000 + seed)
        new_input = torch.randn_like(static_input)
        static_input.copy_(new_input)
        graph.replay()
        torch.cuda.synchronize()
        eager_q, eager_scale = norm.forward_quantized(new_input)
        eager_output = linear.forward_quantized(eager_q, eager_scale)
        assert torch.isfinite(graph_output).all()
        torch.testing.assert_close(graph_output, eager_output, rtol=0, atol=0)
        assert torch.equal(graph_output.argmax(-1), eager_output.argmax(-1))
        del eager_q, eager_scale, eager_output, new_input
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated_after_capture

    counts = read_w8a8_path_metrics(metrics)
    assert counts["fused"] == {
        "calls": 10,
        "token_rows": 10 * batch_size,
    }
    assert counts["unfused"] == {"calls": 0, "token_rows": 0}
    set_w8a8_path_metrics(None)


@pytest.mark.gpu
def test_linear_path_metrics_distinguish_dynamic_and_prequantized_calls():
    from myvllm.layers.quant import quant_per_token

    norm, linear = _make_pipeline()
    del norm
    metrics = new_w8a8_path_metrics("cuda")
    set_w8a8_path_metrics(metrics)
    x = torch.randn(7, 256, device="cuda", dtype=torch.bfloat16)
    linear(x)
    x_q, x_scale = quant_per_token(x)
    linear.forward_quantized(x_q, x_scale)
    torch.cuda.synchronize()

    assert read_w8a8_path_metrics(metrics) == {
        "unfused": {"calls": 1, "token_rows": 7},
        "fused": {"calls": 1, "token_rows": 7},
    }
    set_w8a8_path_metrics(None)


@pytest.mark.gpu
def test_mixed_prefill_keeps_model_runner_on_eager_path():
    from myvllm.engine.model_runner import ModelRunner

    class _Model:
        def __init__(self):
            self.calls = 0

        def __call__(self, input_ids, positions):
            self.calls += 1
            return torch.stack((input_ids, positions), dim=-1).float()

        @staticmethod
        def compute_logits(hidden):
            return hidden

    runner = ModelRunner.__new__(ModelRunner)
    runner.enforce_eager = False
    runner.model = _Model()
    runner.graphs = {1: pytest.fail}
    input_ids = torch.tensor([1, 2], device="cuda")
    positions = torch.tensor([0, 1], device="cuda")

    logits = runner.run_model(input_ids, positions, is_prefill=True)

    assert runner.model.calls == 1
    assert torch.equal(logits, torch.tensor([[1.0, 0.0], [2.0, 1.0]], device="cuda"))


def test_profile_change_invalidates_runner_graph_registry(tmp_path):
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        model=str(tmp_path / "artifact-a"),
        kvcache_dtype="int8_per_token_head",
        decode_qkv_preprocess_backend="unfused",
    )
    runner.w8a8_execution_profile = SimpleNamespace(profile_id="profile-a")
    runner.graphs = {1: object(), 8: object(), 16: object()}
    runner.graph_pool = object()
    runner.graph_vars = {"outputs": object()}
    runner.graph_bs = [1, 8, 16]
    old_signature = runner._current_cudagraph_signature()
    runner.cudagraph_signature = old_signature

    runner.config.decode_qkv_preprocess_backend = "cuda"
    assert runner._current_cudagraph_signature() != old_signature
    runner.config.model = str(tmp_path / "artifact-b")
    runner.w8a8_execution_profile = SimpleNamespace(profile_id="profile-b")
    assert runner._current_cudagraph_signature() != old_signature
    runner.destroy_cudagraph()

    assert runner.cudagraph_signature is None
    assert not hasattr(runner, "graphs")
