"""`prefix_sim` 重放模拟器的正确性，以及 Gate 1 的可复现证据。

模拟器本身必须先被证明可信，否则它给出的策略结论只是自己的 bug：因此第一组用例把
它与 `oracle_reuse_tokens` 对拍——无限大块池下二者必须**逐条**相等，任何常数偏差都
说明模拟器与引擎的命中语义脱节。

第二组是 Gate 1 的结论快照。它断言的是**确定性**结果：trace 的复用结构与 seed 无关
（seed 只换 token 取值），重放又没有时序抖动，因此这些数字可以硬钉，不需要容差。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.benchmarks.prefix_sim import replay
from tests.benchmarks.prefix_trace import TraceSpec, build_trace, oracle_reuse_tokens, working_set_blocks

BS = 16
POLICIES = ("legacy", "lru", "arc")


def _trace(kind: str, blocks: int, seed: int = 0):
    return build_trace(TraceSpec(kind=kind, block_size=BS), target_working_set_blocks=blocks, seed=seed)


# --- 模拟器自身的正确性 ---------------------------------------------------------


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kind", ["session", "structural", "scan", "shift"])
def test_infinite_pool_replay_matches_the_oracle_request_by_request(policy, kind):
    """块池大到不可能淘汰时，实际命中必须逐条等于 oracle 上界。

    这是模拟器与 `BlockManager` 命中语义一致性的唯一硬证据；对不上就先修模拟器或
    oracle，不能拿去比较策略。
    """
    requests = _trace(kind, 200)
    pool = working_set_blocks(requests, BS) + 64  # 装得下全部内容，且留出在飞余量
    result = replay(requests, policy=policy, num_blocks=pool, block_size=BS, hold_s=1.0)
    assert result.hits == oracle_reuse_tokens(requests, BS)
    assert result.lost_reuse_tokens == 0
    assert result.retirements == 0


def test_replay_rejects_a_request_larger_than_the_whole_pool():
    requests = _trace("session", 200)
    with pytest.raises(ValueError, match="块池装不下单条请求"):
        replay(requests, policy="lru", num_blocks=2, block_size=BS)


def test_replay_rejects_negative_hold():
    with pytest.raises(ValueError, match="hold_s 必须非负"):
        replay(_trace("session", 100), policy="lru", num_blocks=400, block_size=BS, hold_s=-1.0)


def test_tight_pool_retires_in_flight_requests_and_counts_it():
    """块池撑不住并发时会退休在飞请求；这属于容量压力，必须计数以便判废。"""
    requests = _trace("structural", 1600)
    tight = replay(requests, policy="lru", num_blocks=64, block_size=BS, hold_s=4.0)
    assert tight.retirements > 0, "块池已远小于并发需求，应触发退休"

    roomy = replay(requests, policy="lru", num_blocks=400, block_size=BS, hold_s=1.0)
    assert roomy.retirements == 0
    assert roomy.max_in_flight > 1, "hold_s 为正时必须真的有并发，否则测不出替换策略"


def test_serial_replay_cannot_separate_legacy_from_lru():
    """钉住模块 docstring 的告警：hold_s=0 下两档策略几乎无差别，不能用来下结论。

    这条用例的作用是防止有人图省事把 Gate 1 跑成串行档还照报数字。
    """
    requests = _trace("scan", 3200)
    serial = {p: replay(requests, policy=p, num_blocks=400, block_size=BS, hold_s=0.0) for p in ("legacy", "lru")}
    assert serial["legacy"].max_in_flight == 1
    gap = abs(serial["legacy"].lost_reuse_tokens - serial["lru"].lost_reuse_tokens)
    assert gap / serial["lru"].lost_reuse_tokens < 0.01


# --- Gate 1 结论快照 ------------------------------------------------------------


def test_arc_recovers_lost_reuse_where_lru_actually_loses():
    """Gate 1 的正面证据：LRU 真丢东西的压力档上，ARC 少丢一截。

    机制断言与结果断言一起写：只看丢失量下降无法区分「ARC 起作用」和「碰巧」，
    ghost 双向命中 + p 落在 (0, capacity) 开区间才说明自适应确实在工作。
    """
    requests = _trace("session", 1600)  # 4x pressure（池 400 块）
    lru = replay(requests, policy="lru", num_blocks=400, block_size=BS, hold_s=1.0)
    arc = replay(requests, policy="arc", num_blocks=400, block_size=BS, hold_s=1.0)

    assert lru.lost_reuse_tokens > 0, "这一档 LRU 必须真的有损失，否则无从改善"
    assert arc.lost_reuse_tokens < lru.lost_reuse_tokens
    assert (lru.lost_reuse_tokens - arc.lost_reuse_tokens) / lru.lost_reuse_tokens > 0.20

    stats = arc.stats
    assert stats["b1_ghost_hits"] > 0 and stats["b2_ghost_hits"] > 0, "自适应必须是双向的"
    assert 0 < stats["target_t1"] < stats["capacity"], stats
    assert arc.retirements == 0


def test_arc_gives_up_a_small_constant_where_lru_is_already_perfect():
    """Gate 1 的负面证据，同样钉住：低压档 LRU 已经零损失，ARC 会让出一点。

    这是分区替换策略的固有代价（T2 保护了已经不会再被复用的内容），不是 bug。
    写成用例是为了防止它在后续改动里悄悄变大——阈值一旦被顶破就必须重新解释。
    """
    requests = _trace("scan", 1600)  # 4x pressure，但 LRU 在这一档仍是满分
    lru = replay(requests, policy="lru", num_blocks=400, block_size=BS, hold_s=1.0)
    arc = replay(requests, policy="arc", num_blocks=400, block_size=BS, hold_s=1.0)

    assert lru.lost_reuse_tokens == 0
    assert arc.lost_reuse_tokens > 0, "让步是已知事实；真变成 0 说明行为变了，需重新记账"
    assert arc.capture_ratio > 0.94, f"让步不得超过 6 个百分点，实际 {arc.capture_ratio:.1%}"
