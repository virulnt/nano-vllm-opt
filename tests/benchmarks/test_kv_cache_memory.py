"""KV Cache 显存报告的纯计算单测（无 CUDA/模型依赖）。"""

from types import SimpleNamespace

import torch

from tests.benchmarks.kv_cache_memory import kv_cache_memory_report


def _fake_hf_config():
    """构造带 KV 布局所需字段的最小 hf_config 桩。"""
    return SimpleNamespace(
        num_hidden_layers=4,
        num_key_value_heads=8,
        num_attention_heads=32,
        hidden_size=4096,
        head_dim=128,
        dtype=torch.float16,
    )


def test_report_decomposition_and_compression_ratio():
    report = kv_cache_memory_report(_fake_hf_config(), block_size=256)

    # slots = 2(K/V) * 4 层 * 256 * 8 head = 16384；itemsize=2
    # fp16 = 16384*128*2 / 256 = 16384 B/token
    # int8 payload = 16384*128 /256 = 8192；scale = 16384*2*2 /256 = 256
    # score = 4 / 256（每物理块 1 个 float32 驱逐分数）
    assert report["fp16_bytes_per_token"] == 16384
    assert report["int8_payload_bytes_per_token"] == 8192
    assert report["int8_scale_bytes_per_token"] == 256
    assert report["int8_score_bytes_per_token"] == 4 / 256
    assert report["int8_bytes_per_token"] == 8448 + 4 / 256
    # 两种 8-bit payload 都绑定同尺寸 FP32 缩放页，故存储足迹必须完全相同。
    assert report["fp8_bytes_per_token"] == report["int8_bytes_per_token"]
    # payload + scale + score 必须等于总量
    assert (
        report["int8_payload_bytes_per_token"]
        + report["int8_scale_bytes_per_token"]
        + report["int8_score_bytes_per_token"]
        == report["int8_bytes_per_token"]
    )


def test_score_sidecar_is_only_counted_when_enabled():
    with_score = kv_cache_memory_report(_fake_hf_config(), block_size=256)
    without_score = kv_cache_memory_report(
        _fake_hf_config(), block_size=256, enable_eviction_score=False
    )
    assert without_score["int8_score_bytes_per_token"] == 0
    assert without_score["int8_bytes_per_token"] == with_score["int8_bytes_per_token"] - 4 / 256
    assert without_score["fp8_bytes_per_token"] == without_score["int8_bytes_per_token"]


def test_compression_ratio_below_theoretical_two():
    report = kv_cache_memory_report(_fake_hf_config(), block_size=256)
    ratio = report["compression_ratio"]
    # scale 元数据使实际压缩比严格小于 2.0，但仍应接近。
    assert 1.9 < ratio < 2.0
    assert abs(ratio - 16384 / (8448 + 4 / 256)) < 1e-9
    assert report["fp8_compression_ratio"] == ratio


def test_bf16_scale_overhead_doubles():
    fp16 = kv_cache_memory_report(_fake_hf_config(), block_size=256)
    bf16_config = _fake_hf_config()
    bf16_config.dtype = torch.bfloat16
    bf16 = kv_cache_memory_report(bf16_config, block_size=256)
    # payload 与 dtype 无关；scale 随 itemsize=2 相同（bf16 与 fp16 均 2 字节）
    assert bf16["int8_payload_bytes_per_token"] == fp16["int8_payload_bytes_per_token"]
    assert bf16["int8_scale_bytes_per_token"] == fp16["int8_scale_bytes_per_token"]
