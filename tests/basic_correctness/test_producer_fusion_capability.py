"""``producer_fusion_capability`` 必须报告实际接线，而不是回声配置开关。

这条日志会进 benchmark manifest 与优化报告。把 ``w8a8_producer_fusion`` 开关当能力
上报，会让报告引用到并不存在的融合——Qwen3.5 仅 CUDA FP8 的 GDN norm / attention gate
接入了 producer fusion，MLP 与 QKV 前置 RMSNorm 尚未接入。
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from myvllm.layers.linear import set_w8a8_producer_fusion
from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.models.qwen3_5 import Qwen3_5ForCausalLM


@pytest.fixture(scope="module", autouse=True)
def _dist():
    """ColumnParallelLinear 在构造期读 world size，需要一个 rank-0 gloo group。"""
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29613")
        dist.init_process_group("gloo", world_size=1, rank=0)


def _qwen35_config():
    return SimpleNamespace(
        model_type="qwen3_5_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=128,
        attention_bias=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        dtype=torch.bfloat16,
    )


def _qwen3_config():
    return SimpleNamespace(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=True,
        tie_word_embeddings=True,
        rope_theta=1000000,
        rope_scaling=None,
        dtype=torch.bfloat16,
    )


def _build(model_cls, config, switch):
    set_w8a8_producer_fusion(switch)
    try:
        return model_cls(config)
    finally:
        set_w8a8_producer_fusion(False)


@pytest.mark.parametrize("switch", [False, True])
def test_qwen35_reports_no_producer_fusion_without_fp8_weights(switch):
    """开关为真也不能把 BF16 模型上报成有 FP8 producer 的模型。"""
    capability = _build(Qwen3_5ForCausalLM, _qwen35_config(), switch).producer_fusion_capability()
    assert capability["rmsnorm_qkv"] is False
    assert capability["rmsnorm_gate_up"] is False
    assert capability["silu_mul_down"] is False
    assert capability["o_proj"] is False
    # BF16 权重没有可融合的 FP8 producer，GDN 那条同样必须为假。
    assert capability["gdn_norm_out_proj"] is False


@pytest.mark.parametrize("switch", [False, True])
def test_qwen3_reports_false_without_offline_w8a8_weights(switch):
    """Qwen3 有完整融合数据流，但未加载离线 W8A8 产物时同样不得上报为可用。"""
    capability = _build(Qwen3ForCausalLM, _qwen3_config(), switch).producer_fusion_capability()
    assert capability == {
        "rmsnorm_qkv": False,
        "rmsnorm_gate_up": False,
        "silu_mul_down": False,
        "o_proj": False,
    }


@pytest.mark.parametrize("backend", ["cuda", "triton"])
@pytest.mark.parametrize("switch", [False, True])
def test_qwen35_fp8_reports_only_wired_producers(monkeypatch, backend, switch):
    from myvllm.layers import linear

    monkeypatch.setattr(linear, "_QUANT_MODE", "w8a8_fp8")
    monkeypatch.setattr(linear, "_W8A8_FP8_PRODUCER_BACKEND", backend)
    monkeypatch.setattr(linear, "_W8A8_PRODUCER_FUSION", switch)
    monkeypatch.setattr(linear, "resolve_linear_backend", lambda *a, **kw: None)
    model = Qwen3_5ForCausalLM(_qwen35_config())
    # 模型构造后全局配置重置，不应改变捕获的 dispatch。
    monkeypatch.setattr(linear, "_QUANT_MODE", None)
    monkeypatch.setattr(linear, "_W8A8_FP8_PRODUCER_BACKEND", "triton")
    capability = model.producer_fusion_capability()
    expected = switch and backend == "cuda"
    assert capability["o_proj"] is expected
    assert capability["gdn_norm_out_proj"] is expected
    assert not any(capability[key] for key in ("rmsnorm_qkv", "rmsnorm_gate_up", "silu_mul_down"))


def test_runtime_log_takes_capability_from_the_model_not_the_switch(capsys):
    """守住 ``_log_w8a8_runtime`` 那一行：开关为真也必须转述模型的实际能力。"""
    from myvllm.engine.model_runner import ModelRunner

    runner = SimpleNamespace(
        config=SimpleNamespace(quant_artifact_metadata=None, model="/nonexistent-model"),
        w8a8_producer_fusion=True,
        model=SimpleNamespace(producer_fusion_capability=lambda: {"rmsnorm_qkv": False, "gdn_norm_out_proj": True}),
    )
    ModelRunner._log_w8a8_runtime(runner)
    record = json.loads(capsys.readouterr().out.removeprefix("W8A8_RUNTIME "))
    assert record["producer_fusion_enabled"] is True
    assert record["producer_fusion_capability"] == {"rmsnorm_qkv": False, "gdn_norm_out_proj": True}


def test_runtime_log_reports_null_capability_for_models_without_the_interface(capsys):
    """模型没实现该接口时报 null（未知），不猜成开关值。"""
    from myvllm.engine.model_runner import ModelRunner

    runner = SimpleNamespace(
        config=SimpleNamespace(quant_artifact_metadata=None, model="/nonexistent-model"),
        w8a8_producer_fusion=True,
        model=SimpleNamespace(),
    )
    ModelRunner._log_w8a8_runtime(runner)
    record = json.loads(capsys.readouterr().out.removeprefix("W8A8_RUNTIME "))
    assert record["producer_fusion_capability"] is None
