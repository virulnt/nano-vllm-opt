"""W8A8 producer/Linear 的 CUDA graph 回放门禁。"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.linear import ColumnParallelLinear, set_quant_mode


@pytest.fixture(scope="module", autouse=True)
def _dist():
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method="tcp://localhost:29607", world_size=1, rank=0)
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
    static_input = torch.randn(batch_size, 256, device="cuda", dtype=torch.bfloat16)

    # JIT/autotune 均在 capture 前完成；capture 后输出地址归 graph pool 固定。
    q, scale = norm.forward_quantized(static_input)
    linear.forward_quantized(q, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q, graph_scale = norm.forward_quantized(static_input)
        graph_output = linear.forward_quantized(graph_q, graph_scale)
    torch.cuda.synchronize()
    allocated_after_capture = torch.cuda.memory_allocated()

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


@pytest.mark.gpu
def test_hybrid_graph_replay_copies_current_gdn_state_slots():
    """Qwen3.5 graph 的 state slot 是动态输入，不能固化为 capture 时的序列槽位。"""
    from myvllm.engine.model_runner import ModelRunner
    from myvllm.utils.context import reset_context, set_context

    class _Model:
        @staticmethod
        def compute_logits(hidden):
            return hidden

    class _Graph:
        def replay(self):
            return None

    runner = ModelRunner.__new__(ModelRunner)
    runner.enforce_eager = False
    runner.model = _Model()
    runner.hybrid_state_pool = None
    # 真实 runner 在 __init__ 里建这两项并由 run_model 记录实际执行路径；桩要跟着建。
    runner.last_decode_execution = None
    runner.decode_execution_counts = {"eager": 0, "graph": 0}
    runner.graph_bs = [1]
    runner.graphs = {1: _Graph()}
    runner.graph_vars = {
        "input_ids": torch.zeros(1, dtype=torch.int64, device="cuda"),
        "positions": torch.zeros(1, dtype=torch.int64, device="cuda"),
        "slot_mapping": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "context_lens": torch.zeros(1, dtype=torch.int32, device="cuda"),
        "block_tables": torch.zeros(1, 1, dtype=torch.int32, device="cuda"),
        "state_slots": torch.zeros(1, dtype=torch.int64, device="cuda"),
        "outputs": torch.zeros(1, 2, device="cuda"),
    }
    input_ids = torch.tensor([7], device="cuda")
    positions = torch.tensor([3], device="cuda")
    set_context(
        False,
        slot_mapping=torch.tensor([9], dtype=torch.int32, device="cuda"),
        context_lens=torch.tensor([4], dtype=torch.int32, device="cuda"),
        block_tables=torch.tensor([[5]], dtype=torch.int32, device="cuda"),
        state_slots=torch.tensor([13], dtype=torch.int64, device="cuda"),
    )
    try:
        ModelRunner.run_model(runner, input_ids, positions, is_prefill=False)
    finally:
        reset_context()

    assert runner.graph_vars["state_slots"].tolist() == [13]


def test_backend_change_invalidates_runner_graph_registry(tmp_path):
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        model=str(tmp_path / "artifact-a"),
        kvcache_dtype="int8_per_token_head",
        decode_qkv_preprocess_backend="unfused",
    )
    runner.graphs = {1: object(), 8: object(), 16: object()}
    runner.graph_pool = object()
    runner.graph_vars = {"outputs": object()}
    runner.graph_bs = [1, 8, 16]
    old_signature = runner._current_cudagraph_signature()
    runner.cudagraph_signature = old_signature

    runner.config.decode_qkv_preprocess_backend = "cuda"
    assert runner._current_cudagraph_signature() != old_signature
    runner.config.model = str(tmp_path / "artifact-b")
    assert runner._current_cudagraph_signature() != old_signature
    runner.destroy_cudagraph()

    assert runner.cudagraph_signature is None
    assert not hasattr(runner, "graphs")
