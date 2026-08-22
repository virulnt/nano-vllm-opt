"""Qwen3.5 GDN decode frontend 的配置、能力校验与执行路径分流（计划 T4）。

覆盖三层：`Config` 只裁决静态可判定的模型/几何/dtype，`ModelRunner` 检查 GPU 并预加载
extension，模块 forward 只在合法 cached decode 上走 CUDA producer。默认仍是 unfused，
且两条路径的层输出与两份持久 state 必须一致。
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

import myvllm.config as config_module
from myvllm.config import Config
from myvllm.engine.hybrid_state import HybridStatePool, bind_hybrid_state_to_modules
from myvllm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5GatedDeltaNet
from myvllm.utils.context import reset_context, set_context

CAPACITY = 8


def _text_config(**overrides):
    """CUDA frontend 的 channel tile 要求 key_dim 是 128 的倍数，故最小几何取 Hk=1/D=128。"""
    values = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention"],
        "rms_norm_eps": 1e-6,
        "dtype": torch.bfloat16,
        "max_position_embeddings": 128,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _config_kwargs(**overrides):
    values = {
        "attention_backend": "flash_attn",
        "enforce_eager": True,
        "enable_prefix_cache": False,
        "kvcache_block_size": 256,
        "max_num_seqs": 2,
    }
    values.update(overrides)
    return values


def _make_config(tmp_path, monkeypatch, text_config, **overrides):
    monkeypatch.setattr(
        config_module.AutoConfig,
        "from_pretrained",
        lambda _: SimpleNamespace(model_type="qwen3_5", text_config=text_config),
    )
    return Config(str(tmp_path), **_config_kwargs(**overrides))


def test_default_backend_is_unfused(tmp_path, monkeypatch):
    config = _make_config(tmp_path, monkeypatch, _text_config())

    assert config.gdn_decode_frontend_backend == "unfused"


def test_config_rejects_unknown_backend(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="gdn_decode_frontend_backend 必须是"):
        _make_config(tmp_path, monkeypatch, _text_config(), gdn_decode_frontend_backend="auto")


def test_config_accepts_cuda_on_the_frozen_working_point(tmp_path, monkeypatch):
    config = _make_config(tmp_path, monkeypatch, _text_config(), gdn_decode_frontend_backend="cuda")

    assert config.gdn_decode_frontend_backend == "cuda"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"linear_num_key_heads": 8}, "16/32/128/128/4"),
        ({"linear_conv_kernel_dim": 3}, "16/32/128/128/4"),
        ({"linear_value_head_dim": 64}, "16/32/128/128/4"),
        ({"dtype": torch.float16}, "只支持 BF16"),
    ],
)
def test_config_rejects_geometry_or_dtype_outside_the_frozen_matrix(tmp_path, monkeypatch, overrides, message):
    with pytest.raises(ValueError, match=message):
        _make_config(
            tmp_path, monkeypatch, _text_config(**overrides), gdn_decode_frontend_backend="cuda"
        )


def test_config_rejects_cuda_backend_on_non_qwen35(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config_module.AutoConfig,
        "from_pretrained",
        lambda _: SimpleNamespace(
            model_type="qwen3",
            architectures=["Qwen3ForCausalLM"],
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=2560,
            max_position_embeddings=128,
            dtype=torch.bfloat16,
        ),
    )

    with pytest.raises(ValueError, match="只支持 Qwen3.5 text-only"):
        Config(str(tmp_path), **_config_kwargs(gdn_decode_frontend_backend="cuda", kvcache_block_size=16))


@pytest.fixture(scope="module", autouse=True)
def _process_group():
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method="tcp://localhost:29632", world_size=1, rank=0)
    yield


@pytest.fixture
def gdn_layer():
    default_device = torch.get_default_device()
    default_dtype = torch.get_default_dtype()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(4090)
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


def _decode(module, hidden, slots):
    batch = hidden.shape[0]
    set_context(
        False,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32, device="cuda"),
        query_lengths=(1,) * batch,
        state_slots=slots,
    )
    try:
        return module(hidden)
    finally:
        reset_context()


@pytest.mark.gpu
@pytest.mark.parametrize("batch", [1, 2, 4])
def test_cuda_frontend_matches_unfused_layer_output_and_state(gdn_layer, batch):
    """两条 frontend 的层输出、conv state 与 recurrent state 必须一致。"""
    module, pool, config = gdn_layer
    hidden = torch.randn(batch, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(CAPACITY, device="cuda")[:batch].to(torch.int64)
    conv_snapshot = pool.conv_states.clone()
    recurrent_snapshot = pool.recurrent_states.clone()

    module.decode_frontend_backend = "unfused"
    unfused_output = _decode(module, hidden, slots).clone()
    unfused_conv = pool.conv_states.clone()
    unfused_recurrent = pool.recurrent_states.clone()

    pool.conv_states.copy_(conv_snapshot)
    pool.recurrent_states.copy_(recurrent_snapshot)
    module.decode_frontend_backend = "cuda"
    cuda_output = _decode(module, hidden, slots).clone()

    assert torch.equal(cuda_output, unfused_output)
    assert torch.equal(pool.conv_states, unfused_conv)
    assert torch.equal(pool.recurrent_states, unfused_recurrent)


@pytest.mark.gpu
def test_cuda_frontend_skips_causal_conv_repeat_and_extra_qkv_materialization(gdn_layer, monkeypatch):
    """选中 CUDA 后不得再调用 `_causal_conv` 或 `repeat_interleave`；后半段调用次数不变。"""
    module, _, config = gdn_layer
    module.decode_frontend_backend = "cuda"
    hidden = torch.randn(2, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([1, 6], dtype=torch.int64, device="cuda")

    calls = {"causal_conv": 0, "repeat": 0, "fla": 0, "out_proj": 0}
    monkeypatch.setattr(
        Qwen3_5GatedDeltaNet,
        "_causal_conv",
        lambda self, mixed: calls.__setitem__("causal_conv", calls["causal_conv"] + 1),
    )
    original_repeat = torch.Tensor.repeat_interleave

    def counting_repeat(self, *args, **kwargs):
        calls["repeat"] += 1
        return original_repeat(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", counting_repeat)

    import myvllm.models.qwen3_5 as model_module

    original_fla = model_module._fla_gated_delta_rule

    def counting_fla(*args, **kwargs):
        calls["fla"] += 1
        return original_fla(*args, **kwargs)

    monkeypatch.setattr(model_module, "_fla_gated_delta_rule", counting_fla)
    original_out_proj = module.out_proj.forward

    def counting_out_proj(*args, **kwargs):
        calls["out_proj"] += 1
        return original_out_proj(*args, **kwargs)

    monkeypatch.setattr(module.out_proj, "forward", counting_out_proj)

    _decode(module, hidden, slots)

    assert calls == {"causal_conv": 0, "repeat": 0, "fla": 1, "out_proj": 1}


@pytest.mark.gpu
def test_prefill_keeps_the_unfused_path_even_when_cuda_is_selected(gdn_layer, monkeypatch):
    """prefill、chunked prefill 与 prefix hit 都不分流；单 token 的 prefill 行也不例外。"""
    module, _, config = gdn_layer
    module.decode_frontend_backend = "cuda"
    hidden = torch.randn(3, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([2, 5], dtype=torch.int64, device="cuda")
    calls = {"count": 0}
    original = Qwen3_5GatedDeltaNet._causal_conv

    def counting(self, mixed):
        calls["count"] += 1
        return original(self, mixed)

    monkeypatch.setattr(Qwen3_5GatedDeltaNet, "_causal_conv", counting)

    set_context(
        True,
        cu_seqlens_q=torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda"),
        query_lengths=(2, 1),
        state_slots=slots,
    )
    try:
        module(hidden)
    finally:
        reset_context()

    assert calls["count"] == 1


@pytest.mark.gpu
def test_cuda_frontend_rejects_missing_cache_and_inconsistent_metadata(gdn_layer):
    module, _, config = gdn_layer
    module.decode_frontend_backend = "cuda"
    hidden = torch.randn(2, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([0, 3], dtype=torch.int64, device="cuda")

    with pytest.raises(RuntimeError, match="state_slots 与序列数不一致"):
        _decode(module, hidden, slots[:1])

    set_context(
        False,
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        query_lengths=(2,),
        state_slots=slots[:1],
    )
    try:
        with pytest.raises(RuntimeError, match="恰好 1 个 query token"):
            module(hidden)
    finally:
        reset_context()

    bound = module.conv_state_cache
    module.conv_state_cache = torch.tensor([])
    try:
        with pytest.raises(RuntimeError, match="已绑定的 GDN conv state cache"):
            _decode(module, hidden, slots)
    finally:
        module.conv_state_cache = bound


def test_model_binds_backend_to_every_gdn_layer():
    """只用 GDN 层构造模型树：本用例测的是绑定覆盖面，不涉及 attention 的 RoPE 配置。"""
    config = _text_config(
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        vocab_size=32,
        tie_word_embeddings=True,
    )
    model = Qwen3_5ForCausalLM(config)

    assert model.set_gdn_decode_frontend_backend("cuda") == 2
    assert all(
        module.decode_frontend_backend == "cuda"
        for module in model.modules()
        if isinstance(module, Qwen3_5GatedDeltaNet)
    )
    assert model.set_gdn_decode_frontend_backend("unfused") == 2
    with pytest.raises(ValueError, match="未知 GDN decode frontend backend"):
        model.set_gdn_decode_frontend_backend("triton")


def test_runner_rejects_cuda_backend_on_a_model_without_gdn():
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(gdn_decode_frontend_backend="cuda")
    runner.model = nn.Linear(2, 2)
    runner.rank = 0

    with pytest.raises(RuntimeError, match="当前模型不支持 gdn_decode_frontend_backend"):
        runner._bind_gdn_decode_frontend()


def test_cudagraph_signature_pins_frontend_backend_and_kernel_version(tmp_path):
    from myvllm.engine.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(
        model=str(tmp_path), kvcache_dtype="fp16", gdn_decode_frontend_backend="unfused"
    )
    unfused_signature = runner._current_cudagraph_signature()

    runner.config.gdn_decode_frontend_backend = "cuda"

    assert "gdn-decode-frontend-v1" in unfused_signature
    assert runner._current_cudagraph_signature() != unfused_signature


@pytest.mark.gpu
def test_runner_counts_actual_decode_execution_paths():
    """execution 记的是每步实际路径：一次运行里 graph 与 eager 会混合出现。"""
    from myvllm.engine.model_runner import ModelRunner
    from tests.quantization.test_gdn_frontend_cudagraph import _decode_runner, _run_decode

    runner = _decode_runner([1, 2, 4], hybrid=True)

    _run_decode(runner, 2, torch.arange(2, dtype=torch.int64, device="cuda"))
    _run_decode(runner, 3, torch.arange(3, dtype=torch.int64, device="cuda"))
    _run_decode(runner, 4, torch.arange(4, dtype=torch.int64, device="cuda"))

    assert runner.decode_execution_counts == {"eager": 1, "graph": 2}
    assert runner.last_decode_execution == "graph"
    assert ModelRunner._hybrid_decode_needs_eager(runner, 3) is True
