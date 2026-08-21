from types import SimpleNamespace

import pytest
import torch
from torch import nn

import myvllm.config as config_module
from myvllm.config import Config
from myvllm.engine.hybrid_state import (
    HybridStateCheckpointPool,
    HybridStatePool,
    bind_hybrid_state_to_modules,
    hybrid_state_bytes,
)
from myvllm.engine.kv_layout import build_kv_cache, kv_block_bytes
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.layers.rotary_embedding import RotaryEmbedding
from myvllm.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5RMSNorm,
)


def _text_config(**overrides):
    values = {
        "architectures": None,
        "model_type": "qwen3_5_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "max_position_embeddings": 128,
        "attention_bias": False,
        "dtype": torch.bfloat16,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _outer_config():
    return SimpleNamespace(model_type="qwen3_5", text_config=_text_config())


def test_qwen35_config_flattens_text_config_and_allows_cuda_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _outer_config())
    # enable_prefix_cache 已不在不支持列表里（GDN 检查点见 hybrid_prefix），
    # 默认配置仍因 attention backend 与 block size 被拒。
    with pytest.raises(ValueError, match="attention_backend.*kvcache_block_size"):
        Config(str(tmp_path))

    config = Config(
        str(tmp_path),
        attention_backend="flash_attn",
        enforce_eager=False,
        enable_prefix_cache=False,
        kvcache_block_size=256,
        max_num_seqs=2,
    )
    assert config.hf_config.model_type == "qwen3_5_text"
    assert config.hf_config.architectures == ["Qwen3_5ForCausalLM"]
    assert config.max_model_len == 128


def test_qwen35_config_accepts_compressed_tensors_fp8(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module.AutoConfig, "from_pretrained", lambda _: _outer_config())
    monkeypatch.setattr(
        config_module,
        "inspect_quant_artifact",
        lambda *_args, **_kwargs: SimpleNamespace(execution_plan="w8a8_fp8"),
    )

    config = Config(
        str(tmp_path),
        quantization="w8a8_fp8",
        attention_backend="flash_attn",
        enforce_eager=True,
        enable_prefix_cache=False,
        kvcache_block_size=256,
        max_num_seqs=2,
    )

    assert config.quantization == "w8a8_fp8"
    assert config.quant_artifact_metadata.execution_plan == "w8a8_fp8"


def test_hybrid_kv_layout_allocates_only_full_attention_layers():
    config = _text_config()
    payload, scales, score = build_kv_cache(
        config,
        num_blocks=3,
        block_size=16,
        kvcache_dtype="fp16",
        device="cpu",
        enable_eviction_score=False,
    )
    assert payload.shape == (2, 1, 3, 16, 1, 8)
    assert scales is None
    assert score is None
    assert kv_block_bytes(config, 16, "fp16", enable_eviction_score=False) == payload[:, :, 0].nbytes


def test_qwen35_4b_layout_has_8_kv_layers_and_24_gdn_state_slices():
    layer_types = ["linear_attention"] * 3 + ["full_attention"]
    config = _text_config(
        num_hidden_layers=32,
        layer_types=layer_types * 8,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        dtype=torch.bfloat16,
    )
    payload, scales, _ = build_kv_cache(
        config,
        num_blocks=1,
        block_size=16,
        kvcache_dtype="fp16",
        device="cpu",
        enable_eviction_score=False,
    )
    pool = HybridStatePool(config, capacity=1, device=torch.device("cpu"))

    assert payload.shape == (2, 8, 1, 16, 4, 256)
    assert scales is None
    assert pool.conv_states.shape == (24, 1, 8192, 4)
    assert pool.conv_states.dtype is torch.bfloat16
    assert pool.recurrent_states.shape == (24, 1, 32, 128, 128)
    assert pool.recurrent_states.dtype is torch.float32
    assert hybrid_state_bytes(config, 1) == 51_904_512


def test_hybrid_state_pool_clears_reused_slot_and_binds_layers():
    config = _text_config(dtype=torch.float16)
    expected_per_sequence = 3 * ((2 * 4 * 2 + 4 * 4) * 4 * 2 + 4 * 4 * 4 * 4)
    assert hybrid_state_bytes(config, 1) == expected_per_sequence
    pool = HybridStatePool(config, capacity=1, device=torch.device("cpu"))

    class StateModule:
        def __init__(self):
            self.conv_state_cache = torch.tensor([])
            self.recurrent_state_cache = torch.tensor([])

    modules = [StateModule() for _ in range(3)]

    class Model:
        def modules(self):
            return iter(modules)

    assert bind_hybrid_state_to_modules(Model(), pool) == 3
    first = pool.slots_for([10])
    pool.conv_states[:, first.item()].fill_(7)
    pool.recurrent_states[:, first.item()].fill_(9)
    pool.release([10])
    second = pool.slots_for([11])
    assert second.item() == first.item()
    assert torch.count_nonzero(pool.conv_states[:, second.item()]).item() == 0
    assert torch.count_nonzero(pool.recurrent_states[:, second.item()]).item() == 0


def test_hybrid_state_checkpoint_round_trip_is_bitwise_identical():
    """检查点必须逐位还原 active state：命中前缀的输出不能与未命中时不同。"""
    config = _text_config()
    pool = HybridStatePool(config, capacity=2, device=torch.device("cpu"))
    checkpoints = HybridStateCheckpointPool(config, capacity=1, device=torch.device("cpu"))

    producer = pool.slots_for([100]).item()
    torch.manual_seed(0)
    conv = torch.randn_like(pool.conv_states[:, producer])
    recurrent = torch.randn_like(pool.recurrent_states[:, producer])
    pool.conv_states[:, producer].copy_(conv)
    pool.recurrent_states[:, producer].copy_(recurrent)

    checkpoints.save_from(pool, 100, 0)
    # 写回后改动 producer，证明 load 读的是检查点而不是原槽位
    pool.conv_states[:, producer].fill_(0)
    pool.recurrent_states[:, producer].fill_(0)

    consumer = pool.slots_for([200]).item()
    assert consumer != producer
    checkpoints.load_into(pool, 200, 0)

    assert torch.equal(pool.conv_states[:, consumer], conv)
    assert torch.equal(pool.recurrent_states[:, consumer], recurrent)
    assert pool.recurrent_states.dtype == torch.float32
    assert pool.conv_states.dtype == config.dtype


def test_hybrid_state_checkpoint_rejects_out_of_range_and_unbound_sequences():
    config = _text_config()
    pool = HybridStatePool(config, capacity=1, device=torch.device("cpu"))
    checkpoints = HybridStateCheckpointPool(config, capacity=2, device=torch.device("cpu"))
    pool.slots_for([100])

    with pytest.raises(IndexError, match="越界，容量 2"):
        checkpoints.save_from(pool, 100, 2)
    with pytest.raises(IndexError, match="越界，容量 2"):
        checkpoints.load_into(pool, 100, -1)
    with pytest.raises(RuntimeError, match="没有已分配的 GDN state slot"):
        checkpoints.save_from(pool, 999, 0)


def test_hybrid_state_slots_keep_mixed_batch_sequence_order():
    pool = HybridStatePool(_text_config(), capacity=2, device=torch.device("cpu"))
    first = pool.slots_for([100, 200])
    reversed_batch = pool.slots_for([200, 100])

    assert first.tolist() == [0, 1]
    assert reversed_batch.tolist() == [1, 0]


@pytest.mark.parametrize("event", ["finish", "abort", "recompute_preempt"])
def test_qwen35_terminal_and_recompute_events_release_gdn_slot(event):
    Sequence.block_size = 16
    scheduler = Scheduler(
        SimpleNamespace(
            max_num_seqs=1,
            max_num_batched_tokens=32,
            eos=-1,
            kvcache_block_size=16,
            num_kvcache_blocks=2,
            preemption_recovery="recompute",
            enable_prefix_cache=False,
        )
    )
    pool = HybridStatePool(_text_config(), capacity=1, device=torch.device("cpu"))
    seq = Sequence(list(range(16)))
    seq.status = SequenceStatus.RUNNING
    scheduler.block_manager.allocate(seq, 0)
    scheduler.running.append(seq)
    pool.slots_for([seq.seq_id])

    if event == "finish":
        scheduler._finish(seq)
    elif event == "abort":
        assert scheduler.abort(seq.seq_id)
    else:
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
    pool.release(scheduler.drain_dead_seq_ids())

    assert seq.seq_id not in pool._sequence_to_slot
    assert len(pool._free_slots) == 1


def test_partial_rope_rotates_prefix_and_preserves_pass_through_dimensions():
    rope = RotaryEmbedding(head_size=8, rotary_dim=4, max_position_embeddings=8, base=10000)
    query = torch.arange(16, dtype=torch.float32).view(2, 1, 8)
    key = query + 3
    positions = torch.tensor([1, 2])
    query_out, key_out = rope(positions, query, key)
    assert torch.equal(query_out[..., 4:], query[..., 4:])
    assert torch.equal(key_out[..., 4:], key[..., 4:])
    assert not torch.equal(query_out[..., :4], query[..., :4])


def test_qwen35_rmsnorm_is_one_centered_and_weight_mapper_skips_non_text_tensors():
    norm = Qwen3_5RMSNorm(2)
    x = torch.tensor([[3.0, 4.0]])
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps)
    torch.testing.assert_close(norm(x), expected)

    mapper = Qwen3_5ForCausalLM.map_checkpoint_weight_name
    assert mapper("model.language_model.layers.3.mlp.down_proj.weight") == "model.layers.3.mlp.down_proj.weight"
    assert mapper("model.visual.blocks.0.attn.qkv.weight") is None
    assert mapper("mtp.layers.0.self_attn.q_proj.weight") is None


def test_qwen35_gdn_projects_fused_payload_without_requantizing():
    class RecordingNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.regular_args = None
            self.quantized_args = None

        def forward(self, x, gate):
            self.regular_args = (x, gate)
            return x + gate

        def forward_quantized(self, x, gate):
            self.quantized_args = (x, gate)
            return x.to(torch.int8), torch.ones(x.shape[0])

    class RecordingOutProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.regular_input = None
            self.quantized_args = None

        def forward(self, x):
            self.regular_input = x
            return x

        def forward_quantized(self, q, scale):
            self.quantized_args = (q, scale)
            return q

    gdn = object.__new__(Qwen3_5GatedDeltaNet)
    nn.Module.__init__(gdn)
    gdn.num_value_heads = 3
    gdn.value_head_dim = 4
    gdn.value_dim = 12
    gdn.gdn_fp8_fused = True
    gdn.norm = RecordingNorm()
    gdn.out_proj = RecordingOutProj()

    output = torch.arange(24, dtype=torch.float32).view(1, 2, 3, 4)
    gate = torch.ones(2, 12)
    actual = gdn._project_output(output, gate)

    norm_x, norm_gate = gdn.norm.quantized_args
    assert norm_x.shape == norm_gate.shape == (2, 3, 4)
    assert gdn.norm.regular_args is None
    q, scale = gdn.out_proj.quantized_args
    assert q.shape == (2, 12) and scale.shape == (2,)
    assert gdn.out_proj.regular_input is None
    assert actual is q


def test_qwen35_gdn_keeps_unfused_projection_path():
    class RegularNorm(nn.Module):
        def forward(self, x, gate):
            return x + gate

        def forward_quantized(self, x, gate):
            raise AssertionError("unfused path must not call forward_quantized")

    class RegularOutProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = None

        def forward(self, x):
            self.input = x
            return x

        def forward_quantized(self, q, scale):
            raise AssertionError("unfused path must not call forward_quantized")

    gdn = object.__new__(Qwen3_5GatedDeltaNet)
    nn.Module.__init__(gdn)
    gdn.num_value_heads = 3
    gdn.value_head_dim = 4
    gdn.value_dim = 12
    gdn.gdn_fp8_fused = False
    gdn.norm = RegularNorm()
    gdn.out_proj = RegularOutProj()

    output = torch.arange(24, dtype=torch.float32).view(1, 2, 3, 4)
    gate = torch.ones(2, 12)
    actual = gdn._project_output(output, gate)

    assert gdn.out_proj.input.shape == (2, 12)
    assert actual is gdn.out_proj.input
