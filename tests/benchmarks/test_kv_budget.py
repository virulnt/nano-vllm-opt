"""KV 池预算取证与环境漂移判据测试。

判据的核心不变量：`allocate_kv_cache` 的预算分子与 `kvcache_dtype` 无关，
故同一权重下 FP16 与 INT8 两格的分子必须相等、块数比必须落在块字节比附近。
本测试用构造数据验证这条判据能抓住真实发生过的那次漂移
（文档记 B0=6 / B2=16 块，而 16/6=2.67× 在 1.94× 的块字节比下不可能同时成立）。
"""

import pytest

from tests.benchmarks.kv_budget import (
    blocks_needed,
    budget_cell,
    drift_note,
    implied_budget_range,
)

MIB = 1024 * 1024
FP16_BLOCK = 36 * MIB
INT8_BLOCK = 18.5625 * MIB


def _cell(blocks: int, block_bytes: float, budget_mib: float) -> dict:
    return {
        "kv_blocks": blocks,
        "kv_block_bytes": int(block_bytes),
        "budget_bytes": int(budget_mib * MIB),
        "env_occupied_bytes": 1900 * MIB,
        "blocks_at_zero_env": int((budget_mib + 1900) * MIB // block_bytes),
    }


class _FakeConfig:
    kvcache_block_size = 256
    kvcache_dtype = "int8"
    gpu_memory_utilization = 0.9
    # 块字节数要跟着驱逐开关走（关驱逐时不分配分数表），字节账必须与引擎同口径
    kv_eviction_budget_tokens = None

    class hf_config:
        num_hidden_layers = 36
        num_key_value_heads = 8
        head_dim = 128
        # `_kv_dims` 的 getattr 默认值是急求值的，即便有 head_dim 也要备齐这两项。
        hidden_size = 2560
        num_attention_heads = 20

        class dtype:
            itemsize = 2


class _FakeLLM:
    config = _FakeConfig()


def test_blocks_needed_rounds_up_partial_block():
    assert blocks_needed(8192, 256) == 32
    assert blocks_needed(8193, 256) == 33
    assert blocks_needed(1, 256) == 1


def test_budget_cell_decomposes_numerator():
    """预算分子 = total×util − used − peak + current，四项都要能被单独读出。"""
    probe = {
        "total_bytes": 12000 * MIB,
        "used_bytes": 9670 * MIB,
        "current_bytes": 7754 * MIB,
        "peak_bytes": (7754 + 662) * MIB,
        "utilization": 0.9,
    }
    cell = budget_cell(_FakeLLM(), probe)
    assert cell["weights_bytes"] == 7754 * MIB
    assert cell["activation_peak_bytes"] == 662 * MIB
    # 环境占用 = used − current：桌面、其他进程与本进程 CUDA context。
    assert cell["env_occupied_bytes"] == (9670 - 7754) * MIB
    expected = int(12000 * MIB * 0.9) - 9670 * MIB - 662 * MIB
    assert cell["budget_bytes"] == expected
    # 上界口径：环境占用全部退还后能拿到的块数，必然大于实得块数。
    assert cell["blocks_at_zero_env"] > expected // cell["kv_block_bytes"]


def test_budget_cell_empty_probe_yields_nothing():
    """探针没挂上时返回空 dict，调用方的 ** 展开不受影响。"""
    assert budget_cell(_FakeLLM(), {}) == {}


def test_drift_note_silent_when_budgets_agree():
    """同一预算下 FP16 得 10 块、INT8 得 20 块，比值 2.00× 在容许区间内。"""
    cells = {
        "fp16": _cell(10, FP16_BLOCK, 377),
        "int8": _cell(20, INT8_BLOCK, 377),
    }
    assert drift_note(cells) is None


def test_drift_note_catches_unequal_budget():
    """分子相差 12% 必须告警——它与 kvcache_dtype 无关，只能是环境变了。"""
    cells = {
        "fp16": _cell(9, FP16_BLOCK, 348),
        "int8": _cell(21, INT8_BLOCK, 391),
    }
    note = drift_note(cells)
    assert note is not None and "预算分子跨配置不一致" in note


def test_drift_note_catches_impossible_block_pair():
    """文档记录过的 B0=6 / B2=16：两段预算区间不相交，同一预算下不可能同时出现。"""
    cells = {
        "fp16": _cell(6, FP16_BLOCK, 240),
        "int8": _cell(16, INT8_BLOCK, 305),
    }
    note = drift_note(cells)
    assert note is not None
    assert "无交集" in note and "2.67" in note


def test_implied_budget_range_is_half_open():
    """块数 = 预算 // 块字节，故区间左闭右开。"""
    lo, hi = implied_budget_range(6, int(FP16_BLOCK))
    assert lo // int(FP16_BLOCK) == 6
    assert (hi - 1) // int(FP16_BLOCK) == 6
    assert hi // int(FP16_BLOCK) == 7


def test_drift_note_needs_two_comparable_cells():
    """不足两格、或格里没有块数记录时不产出结论，也不报假警。"""
    assert drift_note({}) is None
    assert drift_note({"fp16": _cell(10, FP16_BLOCK, 377)}) is None
    assert drift_note({"fp16": _cell(10, FP16_BLOCK, 377),
                       "int8": {"kv_blocks": 20}}) is None


@pytest.mark.parametrize("blocks_int8, expected_ok", [
    (20, True),    # 预算 377 MiB 下 FP16=10 与 INT8=20 的区间相交
    (21, True),    # 区间 [390, 409) 与 [360, 396) 仍相交，仅 floor 抬升
    (22, False),   # 区间 [408, 427) 与 [360, 396) 脱节
    (18, False),   # 反向脱节：INT8 少到与 FP16=10 不可共存
])
def test_drift_note_interval_intersection_is_exact(blocks_int8, expected_ok):
    """判据由区间相交精确给出，不依赖任何拍脑袋的比值容差。"""
    cells = {
        "fp16": {"kv_blocks": 10, "kv_block_bytes": int(FP16_BLOCK)},
        "int8": {"kv_blocks": blocks_int8, "kv_block_bytes": int(INT8_BLOCK)},
    }
    assert (drift_note(cells) is None) is expected_ok
