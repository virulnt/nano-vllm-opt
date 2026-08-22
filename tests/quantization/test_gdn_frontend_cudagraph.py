"""Hybrid decode 的 CUDA graph 与 GDN slot 安全门禁（计划 T1）。

GDN 层按 `Context.state_slots` **原地**写 persistent conv/recurrent state，这让它和其它
层的 graph padding 语义根本不同：attention 的 padding 行只是算一遍被丢弃的结果，GDN 的
padding 行会把结果写进它携带的 slot。本文件先复现这一缺陷，再门禁计划 §4.1 的处理——
所有 hybrid decode 只回放**精确** bucket，没有精确 bucket 就 eager。
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from myvllm.engine.hybrid_state import HybridStatePool, bind_hybrid_state_to_modules
from myvllm.models.qwen3_5 import Qwen3_5GatedDeltaNet
from myvllm.utils.context import reset_context, set_context

pytestmark = pytest.mark.gpu

CAPACITY = 8
BUCKET = 4


@pytest.fixture(scope="module", autouse=True)
def _process_group():
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method="tcp://localhost:29631", world_size=1, rank=0)
    yield


def _text_config():
    """缩小版 Qwen3.5 GDN 几何；本文件测的是 slot 生命周期，不是 4B 的数值。"""
    return SimpleNamespace(
        hidden_size=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"],
        rms_norm_eps=1e-6,
        dtype=torch.bfloat16,
    )


@pytest.fixture
def gdn_layer():
    """真实 `Qwen3_5GatedDeltaNet` 绑定真实 `HybridStatePool` 的单层夹具。"""
    default_device = torch.get_default_device()
    default_dtype = torch.get_default_dtype()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(20260909)
        config = _text_config()
        module = Qwen3_5GatedDeltaNet(config).cuda().to(torch.bfloat16)
        for parameter in module.parameters():
            parameter.requires_grad_(False)
            if parameter.dtype.is_floating_point:
                parameter.data.normal_(0, 0.05)
        module.A_log.data = torch.randn(config.linear_num_value_heads, device="cuda", dtype=torch.float32)
        module.dt_bias.data = torch.ones(config.linear_num_value_heads, device="cuda", dtype=torch.float32)
        pool = HybridStatePool(config, CAPACITY, torch.device("cuda"))
        bind_hybrid_state_to_modules(module, pool)
        pool.conv_states.normal_(0, 0.3)
        pool.recurrent_states.normal_(0, 0.3)
        yield module, pool, config
    finally:
        torch.set_default_device(default_device)
        torch.set_default_dtype(default_dtype)


def _forward(module, hidden, state_slots):
    batch = hidden.shape[0]
    set_context(
        False,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device="cuda"),
        query_lengths=(1,) * batch,
        state_slots=state_slots,
    )
    try:
        return module(hidden)
    finally:
        reset_context()


def _capture(module, hidden, state_slots):
    _forward(module, hidden, state_slots)  # warmup：JIT 与 autotune 必须在 capture 之前
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = _forward(module, hidden, state_slots)
    torch.cuda.synchronize()
    return graph, output


def test_padded_graph_replay_writes_into_padding_row_state_slot(gdn_layer):
    """复现：batch=3 回放 bucket=4 的图时，第 4 行携带的 slot 被写坏。

    这条用例断言的是**缺陷本身**，它是 `_hybrid_decode_needs_eager` 存在的理由：只要
    有人日后给 hybrid 批次接回 padded graph，这里描述的写坏路径就会重新出现。
    """
    module, pool, config = gdn_layer
    hidden = torch.randn(BUCKET, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    state_slots = torch.arange(BUCKET, dtype=torch.int64, device="cuda")
    graph, _ = _capture(module, hidden, state_slots)

    victim_slot = 5
    state_slots[:3] = torch.tensor([0, 2, 7], dtype=torch.int64, device="cuda")
    state_slots[3] = victim_slot  # 上一轮 padding 行留下的陈旧 slot
    hidden[:3].normal_(0, 1)
    conv_before = pool.conv_states[:, victim_slot].clone()
    recurrent_before = pool.recurrent_states[:, victim_slot].clone()

    graph.replay()
    torch.cuda.synchronize()

    assert not torch.equal(pool.conv_states[:, victim_slot], conv_before)
    assert not torch.equal(pool.recurrent_states[:, victim_slot], recurrent_before)


def test_exact_bucket_replay_matches_eager_under_slot_reordering(gdn_layer):
    """精确 bucket 下 replay 覆盖全部 state_slots：输出与两份 state 都与 eager 逐位一致。"""
    module, pool, config = gdn_layer
    hidden = torch.randn(BUCKET, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    state_slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    graph, graph_output = _capture(module, hidden, state_slots)

    for step, slots in enumerate(([7, 3, 5, 1], [1, 5, 3, 7], [6, 0, 4, 2])):
        torch.manual_seed(4400 + step)
        next_hidden = torch.randn(BUCKET, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        next_slots = torch.tensor(slots, dtype=torch.int64, device="cuda")
        conv_snapshot = pool.conv_states.clone()
        recurrent_snapshot = pool.recurrent_states.clone()

        hidden.copy_(next_hidden)
        state_slots.copy_(next_slots)
        graph.replay()
        torch.cuda.synchronize()
        replay_output = graph_output.clone()
        replay_conv = pool.conv_states.clone()
        replay_recurrent = pool.recurrent_states.clone()

        pool.conv_states.copy_(conv_snapshot)
        pool.recurrent_states.copy_(recurrent_snapshot)
        eager_output = _forward(module, next_hidden, next_slots)
        torch.cuda.synchronize()

        assert torch.equal(replay_output, eager_output), f"step {step} 输出与 eager 不一致"
        assert torch.equal(replay_conv, pool.conv_states), f"step {step} conv state 与 eager 不一致"
        assert torch.equal(replay_recurrent, pool.recurrent_states), f"step {step} recurrent state 与 eager 不一致"

        untouched = [slot for slot in range(CAPACITY) if slot not in slots]
        assert torch.equal(replay_conv[:, untouched], conv_snapshot[:, untouched])
        assert torch.equal(replay_recurrent[:, untouched], recurrent_snapshot[:, untouched])


class _StubModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids, positions):
        self.calls += 1
        return torch.stack((input_ids, positions), dim=-1).float()

    @staticmethod
    def compute_logits(hidden):
        return hidden


class _RecordingGraph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


def _decode_runner(graph_batch_sizes, *, hybrid: bool):
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.enforce_eager = False
    runner.model = _StubModel()
    runner.hybrid_state_pool = object() if hybrid else None
    # 真实 runner 在 __init__ 里建这两项；桩要跟着，否则 run_model 记录执行路径时会 AttributeError。
    runner.last_decode_execution = None
    runner.decode_execution_counts = {"eager": 0, "graph": 0}
    runner.graph_bs = sorted(graph_batch_sizes)
    runner.graphs = {bs: _RecordingGraph() for bs in runner.graph_bs}
    max_bs = runner.graph_bs[-1]
    runner.graph_vars = {
        "input_ids": torch.zeros(max_bs, dtype=torch.int64, device="cuda"),
        "positions": torch.zeros(max_bs, dtype=torch.int64, device="cuda"),
        "slot_mapping": torch.zeros(max_bs, dtype=torch.int32, device="cuda"),
        "context_lens": torch.zeros(max_bs, dtype=torch.int32, device="cuda"),
        "block_tables": torch.zeros(max_bs, 1, dtype=torch.int32, device="cuda"),
        "outputs": torch.zeros(max_bs, 2, device="cuda"),
    }
    if hybrid:
        runner.graph_vars["state_slots"] = torch.arange(max_bs, dtype=torch.int64, device="cuda")
    return runner


def _run_decode(runner, batch_size, state_slots=None):
    from myvllm.engine.model_runner import ModelRunner

    input_ids = torch.arange(batch_size, dtype=torch.int64, device="cuda")
    positions = torch.zeros(batch_size, dtype=torch.int64, device="cuda")
    set_context(
        False,
        slot_mapping=torch.zeros(batch_size, dtype=torch.int32, device="cuda"),
        context_lens=torch.ones(batch_size, dtype=torch.int32, device="cuda"),
        block_tables=torch.zeros(batch_size, 1, dtype=torch.int32, device="cuda"),
        state_slots=state_slots,
    )
    try:
        return ModelRunner.run_model(runner, input_ids, positions, is_prefill=False)
    finally:
        reset_context()


@pytest.mark.parametrize("batch_size", [3, 5, 6, 7, 9])
def test_hybrid_decode_without_exact_bucket_runs_eager(batch_size):
    """非精确 batch 必须 eager，而不是回放会写坏 padding slot 的较大图。"""
    runner = _decode_runner([1, 2, 4, 8, 16], hybrid=True)
    slots = torch.arange(batch_size, dtype=torch.int64, device="cuda")

    _run_decode(runner, batch_size, slots)

    assert runner.model.calls == 1
    assert all(graph.replays == 0 for graph in runner.graphs.values())


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16])
def test_hybrid_decode_with_exact_bucket_replays_graph(batch_size):
    runner = _decode_runner([1, 2, 4, 8, 16], hybrid=True)
    slots = torch.arange(batch_size, dtype=torch.int64, device="cuda") + 3

    _run_decode(runner, batch_size, slots)

    assert runner.model.calls == 0
    assert runner.graphs[batch_size].replays == 1
    assert runner.graph_vars["state_slots"][:batch_size].tolist() == slots.tolist()


def test_non_hybrid_decode_keeps_nearest_bucket_padding():
    """非 hybrid 模型没有原地 state 写回，既有 padded graph 语义不能被这次修复改掉。"""
    runner = _decode_runner([1, 2, 4, 8], hybrid=False)

    _run_decode(runner, 3)

    assert runner.model.calls == 0
    assert runner.graphs[4].replays == 1


def test_hybrid_decode_requires_state_slots_for_every_row():
    runner = _decode_runner([1, 2, 4], hybrid=True)

    with pytest.raises(RuntimeError, match="state_slots"):
        _run_decode(runner, 2, torch.zeros(1, dtype=torch.int64, device="cuda"))


def test_duplicate_sequence_ids_rejected_before_slot_allocation():
    """重复请求身份会让同一 slot 在批内出现两次，`index_copy_` 的写入顺序未定义。"""
    from myvllm.engine.model_runner import ModelRunner

    config = _text_config()
    pool = HybridStatePool(config, CAPACITY, torch.device("cuda"))
    runner = ModelRunner.__new__(ModelRunner)
    runner.hybrid_state_pool = pool
    runner.hybrid_state_checkpoints = None
    seqs = [SimpleNamespace(seq_id=4, gdn=SimpleNamespace(load_slot=-1)) for _ in range(2)]

    with pytest.raises(RuntimeError, match="重复请求 id"):
        ModelRunner._hybrid_state_slots(runner, seqs)

    assert pool.free_slots == CAPACITY


def test_hybrid_state_slots_come_from_pool_and_are_distinct():
    from myvllm.engine.model_runner import ModelRunner

    config = _text_config()
    pool = HybridStatePool(config, CAPACITY, torch.device("cuda"))
    runner = ModelRunner.__new__(ModelRunner)
    runner.hybrid_state_pool = pool
    runner.hybrid_state_checkpoints = None
    seqs = [SimpleNamespace(seq_id=index, gdn=SimpleNamespace(load_slot=-1)) for index in (11, 5, 9)]

    slots = ModelRunner._hybrid_state_slots(runner, seqs)

    assert slots.dtype == torch.int64 and slots.numel() == 3
    assert sorted(slots.tolist()) == sorted(set(slots.tolist()))
    assert all(0 <= slot < CAPACITY for slot in slots.tolist())
    # 复用同一批请求身份必须给回同一组 slot，否则历史会被换到别的 slot 上。
    assert torch.equal(ModelRunner._hybrid_state_slots(runner, seqs), slots)


def test_capture_cudagraph_refuses_while_a_request_owns_state():
    """图捕获会以 slot 0..bs-1 真跑模型；有活跃请求时必须拒绝而不是覆盖它的历史。"""
    from myvllm.engine.model_runner import ModelRunner

    config = _text_config()
    pool = HybridStatePool(config, CAPACITY, torch.device("cuda"))
    pool.reserve_slot(3)
    runner = ModelRunner.__new__(ModelRunner)
    runner.hybrid_state_pool = pool

    with pytest.raises(RuntimeError, match="slot 被请求持有"):
        ModelRunner.capture_cudagraph(runner)


def test_cudagraph_signature_pins_exact_bucket_policy(tmp_path):
    """policy 版本入签名：改回 padded 调度必须让旧图失效，而不是继续回放。"""
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(model=str(tmp_path), kvcache_dtype="fp16")

    assert "hybrid-exact-bucket-v1" in runner._current_cudagraph_signature()


# CUDA frontend 的 channel tile 要求 key_dim 是 128 的倍数，上面的缩小几何用不了；
# 这一组用真实 Qwen3.5-4B 的 head 几何，hidden 仍取小值以控制权重体积。
FUSED_CAPACITY = 8


@pytest.fixture
def fused_gdn_layer():
    default_device = torch.get_default_device()
    default_dtype = torch.get_default_dtype()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(31415)
        config = SimpleNamespace(
            hidden_size=64,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention"],
            rms_norm_eps=1e-6,
            dtype=torch.bfloat16,
        )
        module = Qwen3_5GatedDeltaNet(config).cuda().to(torch.bfloat16)
        for parameter in module.parameters():
            parameter.requires_grad_(False)
            if parameter.dtype.is_floating_point:
                parameter.data.normal_(0, 0.05)
        module.A_log.data = torch.randn(32, device="cuda", dtype=torch.float32)
        module.dt_bias.data = torch.ones(32, device="cuda", dtype=torch.float32)
        pool = HybridStatePool(config, FUSED_CAPACITY, torch.device("cuda"))
        bind_hybrid_state_to_modules(module, pool)
        pool.conv_states.normal_(0, 0.3)
        pool.recurrent_states.normal_(0, 0.1)
        yield module, pool, config
    finally:
        torch.set_default_device(default_device)
        torch.set_default_dtype(default_dtype)


def test_cuda_frontend_exact_bucket_replay_matches_unfused_eager(fused_gdn_layer):
    """CUDA frontend 在精确 bucket 的整层 graph replay 下与 unfused eager 逐位一致。

    kernel 级的 graph 用例证明不了这一格：整层 replay 才会同时暴露 graph private pool 里的
    `at::empty` 输出、固化的 `state_slots` 地址、以及 FLA 与 state scatter 的捕获顺序。
    """
    module, pool, config = fused_gdn_layer
    batch = BUCKET
    hidden = torch.randn(batch, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    state_slots = torch.arange(batch, dtype=torch.int64, device="cuda")

    module.decode_frontend_backend = "cuda"
    graph, graph_output = _capture(module, hidden, state_slots)

    for step, slots in enumerate(([7, 3, 5, 1], [1, 5, 3, 7], [6, 0, 4, 2])):
        torch.manual_seed(5500 + step)
        next_hidden = torch.randn(batch, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        next_slots = torch.tensor(slots, dtype=torch.int64, device="cuda")
        conv_snapshot = pool.conv_states.clone()
        recurrent_snapshot = pool.recurrent_states.clone()

        hidden.copy_(next_hidden)
        state_slots.copy_(next_slots)
        graph.replay()
        torch.cuda.synchronize()
        replay_output = graph_output.clone()
        replay_conv = pool.conv_states.clone()
        replay_recurrent = pool.recurrent_states.clone()

        # 同一初态下用 unfused eager 重算一遍作为对照。
        pool.conv_states.copy_(conv_snapshot)
        pool.recurrent_states.copy_(recurrent_snapshot)
        module.decode_frontend_backend = "unfused"
        eager_output = _forward(module, next_hidden, next_slots)
        torch.cuda.synchronize()
        module.decode_frontend_backend = "cuda"

        assert torch.equal(replay_output, eager_output), f"step {step} 输出与 unfused eager 不一致"
        assert torch.equal(replay_conv, pool.conv_states), f"step {step} conv state 不一致"
        assert torch.equal(replay_recurrent, pool.recurrent_states), f"step {step} recurrent state 不一致"

        untouched = [slot for slot in range(FUSED_CAPACITY) if slot not in slots]
        assert torch.equal(replay_conv[:, untouched], conv_snapshot[:, untouched])
        assert torch.equal(replay_recurrent[:, untouched], recurrent_snapshot[:, untouched])
