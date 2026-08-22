"""GDN 检查点 CPU 层的字节预算换算与配置门禁。

预算 oracle 全部由测试按 geometry 手算：一份检查点 = conv + recurrent，
``layers × conv_dim × kernel × dtype`` 加 ``layers × V heads × K dim × V dim × 4``。
不调用 `hybrid_state_bytes` 反算期望值。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import myvllm.config as config_module
from myvllm.config import Config
from myvllm.engine.hybrid_state import host_checkpoint_capacity

# layers=2、conv_dim = 2*8*2 + 4*16 = 96、kernel=4、bf16(2B) → conv = 2*96*4*2 = 1536 B
# recurrent = 2 * 4 heads * 8 * 16 * fp32(4B) = 4096 B；一份检查点共 5632 B
PER_CHECKPOINT = 5632


def _gdn_config():
    return SimpleNamespace(
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        dtype=torch.bfloat16,
    )


def test_capacity_is_a_plain_floor_division():
    """一份快照的字节数与它覆盖多少 token 无关，容量就是一次整除，没有碎片可谈。"""
    cfg = _gdn_config()

    assert host_checkpoint_capacity(cfg, PER_CHECKPOINT) == 1
    assert host_checkpoint_capacity(cfg, PER_CHECKPOINT * 3) == 3
    # 余数不凑成第四份
    assert host_checkpoint_capacity(cfg, PER_CHECKPOINT * 3 + PER_CHECKPOINT - 1) == 3


def test_zero_budget_disables_the_host_tier():
    assert host_checkpoint_capacity(_gdn_config(), 0) == 0


def test_positive_budget_too_small_for_one_checkpoint_fails_loudly():
    """静默给出容量 0 会让 host 层看着开着却永远不发布，配置错误要到跑完才发现。"""
    with pytest.raises(ValueError, match="装不下一份 GDN 检查点"):
        host_checkpoint_capacity(_gdn_config(), PER_CHECKPOINT - 1)
    with pytest.raises(ValueError, match="装不下一份 GDN 检查点"):
        host_checkpoint_capacity(_gdn_config(), 1)


def test_negative_budget_is_rejected():
    with pytest.raises(ValueError, match="必须非负"):
        host_checkpoint_capacity(_gdn_config(), -1)


def test_model_without_linear_attention_has_no_host_tier():
    dense = SimpleNamespace(layer_types=["full_attention"], dtype=torch.bfloat16)

    assert host_checkpoint_capacity(dense, 0) == 0
    with pytest.raises(ValueError, match="不含 linear_attention"):
        host_checkpoint_capacity(dense, 2**30)


# --------------------------------------------------------------------------
# Config 门禁
# --------------------------------------------------------------------------


def _qwen35_hf_config():
    return SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        max_position_embeddings=8192,
        dtype=torch.bfloat16,
    )


def _config(tmp_path, monkeypatch, *, hf_config=None, **kwargs):
    monkeypatch.setattr(
        config_module.AutoConfig,
        "from_pretrained",
        lambda _: hf_config if hf_config is not None else _qwen35_hf_config(),
    )
    kwargs.setdefault("enforce_eager", True)
    kwargs.setdefault("attention_backend", "flash_attn")
    kwargs.setdefault("kvcache_block_size", 256)
    return Config(str(tmp_path), **kwargs)


def test_host_tier_is_off_by_default(tmp_path, monkeypatch):
    """默认路径必须一个 host 字节都不额外要，旧行为完全不变。

    staging 份数默认 2（单缓冲无法流水线，见 Config 注释），但它只在
    ``hybrid_state_host_bytes > 0`` 时才参与显存推导，所以默认路径仍然零开销。
    """
    config = _config(tmp_path, monkeypatch)

    assert config.hybrid_state_host_bytes == 0
    assert config.hybrid_state_host_staging_slots == 2


def test_host_bytes_must_be_a_non_negative_int(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="hybrid_state_host_bytes 必须是非负整数"):
        _config(tmp_path, monkeypatch, hybrid_state_host_bytes=-1)
    with pytest.raises(ValueError, match="hybrid_state_host_bytes 必须是非负整数"):
        _config(tmp_path, monkeypatch, hybrid_state_host_bytes=2.0)


def test_staging_slots_must_be_at_least_one(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="hybrid_state_host_staging_slots 必须 >= 1"):
        _config(tmp_path, monkeypatch, hybrid_state_host_staging_slots=0)


def test_host_tier_requires_prefix_cache_eager_and_recompute(tmp_path, monkeypatch):
    """host 层是 prefix 复用的扩展，与 swap 的请求冻结语义互斥，不做静默降级。"""
    with pytest.raises(ValueError, match="要求 enable_prefix_cache=True"):
        _config(tmp_path, monkeypatch, hybrid_state_host_bytes=2**30, enable_prefix_cache=False)
    with pytest.raises(ValueError, match="要求 enforce_eager=True"):
        _config(tmp_path, monkeypatch, hybrid_state_host_bytes=2**30, enforce_eager=False)
    with pytest.raises(ValueError, match="要求 preemption_recovery='recompute'"):
        _config(
            tmp_path,
            monkeypatch,
            hybrid_state_host_bytes=2**30,
            preemption_recovery="hybrid_swap",
            hybrid_swap_host_bytes=2**30,
            enable_prefix_cache=False,
        )


def test_host_tier_is_accepted_on_a_supported_qwen35_config(tmp_path, monkeypatch):
    config = _config(tmp_path, monkeypatch, hybrid_state_host_bytes=2**30)

    assert config.hybrid_state_host_bytes == 2**30


def test_host_tier_is_rejected_on_non_hybrid_models(tmp_path, monkeypatch):
    dense = SimpleNamespace(architectures=["Qwen3ForCausalLM"], max_position_embeddings=8192)

    with pytest.raises(ValueError, match="hybrid_state_host_bytes 仅支持 Qwen3.5 text-only"):
        _config(tmp_path, monkeypatch, hf_config=dense, hybrid_state_host_bytes=2**30)


def test_host_lookup_switch_is_a_bool_and_defaults_on(tmp_path, monkeypatch):
    """测量对照开关必须是显式声明的执行路径，不是 benchmark 伸手改内部状态。"""
    config = _config(tmp_path, monkeypatch, hybrid_state_host_bytes=2**30)
    assert config.hybrid_state_host_lookup is True

    with pytest.raises(TypeError, match="hybrid_state_host_lookup 必须是 bool"):
        _config(tmp_path, monkeypatch, hybrid_state_host_bytes=2**30, hybrid_state_host_lookup=1)
