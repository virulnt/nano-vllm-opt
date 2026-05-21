"""字节账纯函数：三档流量口径与结果文档里的推导必须一处实现。"""
import pytest

from tests.benchmarks.bandwidth import (
    PEAK_GB_S,
    achieved_gb_s,
    dequant_traffic_bytes,
    fp16_read_bytes,
    int8_read_bytes,
    median,
    num_slots,
    peak_pct,
)
from tests.benchmarks.kv_engine_scan import max_concurrency

# Qwen3-4B 单层：8 个 KV 头、head_dim 128、模型 dtype 2 字节
HEADS, DIM, ITEM = 8, 128, 2


def test_slots_count_both_k_and_v():
    assert num_slots(1, HEADS) == 2 * HEADS


def test_per_token_bytes_match_archived_numbers():
    """全 36 层每 token 的 KV 字节：FP16 144 KB、INT8 74.25 KB（既有结果文档口径）。"""
    layers = 36
    slots = num_slots(1, HEADS)
    fp16_kb = fp16_read_bytes(slots, DIM, ITEM) * layers / 1024
    int8_kb = int8_read_bytes(slots, DIM, ITEM) * layers / 1024
    assert fp16_kb == pytest.approx(144.0)
    assert int8_kb == pytest.approx(74.25)


def test_int8_traffic_is_just_over_half_of_fp16():
    slots = num_slots(4096, HEADS)
    ratio = int8_read_bytes(slots, DIM, ITEM) / fp16_read_bytes(slots, DIM, ITEM)
    # payload 减半，外加每槽位 4 字节 FP32 缩放因子，故略高于 0.5
    assert 0.51 < ratio < 0.52


def test_dequant_traffic_exceeds_both_other_tiers():
    """乙档 = 读 int8+缩放页 + 写 FP16 + 读 FP16，必然是三档里最重的。"""
    slots = num_slots(4096, HEADS)
    fp16 = fp16_read_bytes(slots, DIM, ITEM)
    fused = int8_read_bytes(slots, DIM, ITEM)
    tier_b = dequant_traffic_bytes(slots, slots, DIM, ITEM)
    assert tier_b == fused + fp16 + fp16
    assert tier_b > fp16 > fused


def test_dequant_counts_padding_it_actually_materialized():
    """块表尾块未填满时，物化槽位大于参与注意力的槽位，差额不予扣除。"""
    attended = num_slots(300, HEADS)          # 实际上下文
    materialized = num_slots(512, HEADS)      # 两个 256 的块被整块物化
    total = dequant_traffic_bytes(materialized, attended, DIM, ITEM)
    tight = dequant_traffic_bytes(attended, attended, DIM, ITEM)
    assert total > tight


def test_achieved_bandwidth_and_peak_percentage():
    # 504 GB 在 1000 ms 内搬完恰好是峰值
    assert achieved_gb_s(504 * 10**9, 1000.0) == pytest.approx(504.0)
    assert peak_pct(504.0) == pytest.approx(100.0)
    assert peak_pct(PEAK_GB_S / 2) == pytest.approx(50.0)


def test_bandwidth_median_uses_shared_statistical_contract():
    assert median([1.0, 100.0]) == 50.5


@pytest.mark.parametrize(
    ("kv_blocks", "seq_tokens", "expected"),
    [
        (236, 4096, 14),   # 4096 token 需 16 块
        (121, 4096, 7),
        (31, 4096, 1),
        (31, 16384, 0),    # 装不下一条
        (236, 256, 236),
    ],
)
def test_max_concurrency_floors_on_whole_blocks(kv_blocks, seq_tokens, expected):
    assert max_concurrency(kv_blocks, 256, seq_tokens) == expected


def test_int8_pool_doubles_concurrency_at_same_budget():
    """同一显存预算：INT8 KV 的块数约翻倍，可驻留序列数随之翻倍。

    整除时才严格翻倍——余下不足一条序列的零头会被地板除吃掉，故只在
    块数为每序列块数整数倍时断言等式，其余情况只保证不低于。
    """
    assert max_concurrency(128, 256, 8192) == 2 * max_concurrency(64, 256, 8192)
    assert max_concurrency(236, 256, 8192) >= 2 * max_concurrency(118, 256, 8192)
