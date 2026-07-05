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

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.prefix_cache import make_free_block_queue
from tests.benchmarks.prefix_sim import pool_size_for_pressure, replay
from tests.benchmarks.prefix_trace import (
    TraceSpec,
    build_trace,
    oracle_reuse_tokens,
    trace_fingerprint,
    working_set_blocks,
)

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


def test_a_constant_hold_makes_legacy_and_lru_bit_identical():
    """比串行档更隐蔽的退化：`hold_s` 为正但**恒定**时两档策略仍然完全一致。

    所有请求持有同样久 → 块的释放顺序恒等于到达顺序 → LRU 的排序键与 legacy 的
    FIFO 序按构造相同。这一档并发是真的（`max_in_flight > 1`），表面上看不出问题，
    但整张 legacy → LRU 对比表会是一片精确的 +0.0%，读起来像「LRU 没用」。
    """
    requests = _trace("scan", 1600)
    pool = pool_size_for_pressure(requests, BS, 4)  # 与 prefix_matrix 同款条件
    fixed = {p: replay(requests, policy=p, num_blocks=pool, block_size=BS, hold_s=1.0) for p in ("legacy", "lru")}
    assert fixed["legacy"].max_in_flight > 1, "这一档确实有并发，退化不是并发不足造成的"
    assert fixed["lru"].retirements == 0, "退休会按策略给出不同的释放顺序，掩盖这里要测的退化"
    assert fixed["legacy"].hits == fixed["lru"].hits, "恒定 hold 下两档必须逐条相同"

    jittered = {
        p: replay(requests, policy=p, num_blocks=pool, block_size=BS, hold_s=1.0, hold_jitter=0.5, hold_seed=3)
        for p in ("legacy", "lru")
    }
    assert jittered["legacy"].hits != jittered["lru"].hits, "持有时长不齐后必须能分开"


def test_hold_jitter_is_shared_by_every_policy_and_reproducible():
    """同一格的各档策略必须看到同一组持有时长，否则比的不是策略。"""
    requests = _trace("session", 1600)
    kw = dict(num_blocks=400, block_size=BS, hold_s=1.0, hold_jitter=0.5, hold_seed=7)
    baseline = replay(requests, policy="lru", **kw)
    assert baseline.hits == replay(requests, policy="lru", **kw).hits, "同种子必须完全可复现"
    # 换种子换的是这一组持有时长，调度轨迹随之变化（命中序列不一定变，故断言在轨迹上）
    other = replay(requests, policy="lru", **{**kw, "hold_seed": 8})
    assert other.stats["used_blocks_at_eviction_mean"] != baseline.stats["used_blocks_at_eviction_mean"]

    with pytest.raises(ValueError, match="hold_jitter"):
        replay(requests, policy="lru", num_blocks=400, block_size=BS, hold_jitter=1.0)


def test_swapping_the_policy_in_place_equals_a_fresh_block_pool():
    """`bench_prefix_cache` 同进程轮转策略的正确性前提。

    GPU 侧不再一格一进程：同一个 (workload, pressure) 的各档策略共用一个引擎，靠
    `reset_prefix_cache()` + 换 `free_block_ids` 切换。这么做是因为
    `num_kvcache_blocks` 随实测显存漂移，分进程会让两档策略跑到不同的 trace。前提
    是「换策略」必须与「全新块池」完全等价——不等价的话整组结果都不可比，所以这条
    等价性必须被钉住，而不是靠读代码相信。

    顺序也要覆盖：清内容必须在换队列之前，否则新队列构造时会把上一档留下的 hash
    当成可复用的缓存块建进分区。
    """
    requests = _trace("session", 1600)
    fresh = replay(requests, policy="arc", num_blocks=400, block_size=BS, hold_s=1.0)

    manager = BlockManager(400, BS, "lru")
    replay(requests, policy="lru", num_blocks=400, block_size=BS, hold_s=1.0, manager=manager)
    manager.reset_prefix_cache()
    manager.free_block_ids = make_free_block_queue("arc", manager.blocks)
    reused = replay(requests, policy="arc", num_blocks=400, block_size=BS, hold_s=1.0, manager=manager)

    assert reused.hits == fresh.hits
    assert reused.lost_reuse_tokens == fresh.lost_reuse_tokens
    # 机制计数器也必须从零重新开始，否则上一档的 ghost 命中会混进本档的自适应解释
    assert reused.stats == fresh.stats


def test_replay_rejects_a_manager_whose_pool_size_disagrees():
    with pytest.raises(ValueError, match="与 num_blocks"):
        replay(
            _trace("session", 100),
            policy="lru",
            num_blocks=400,
            block_size=BS,
            manager=BlockManager(64, BS, "lru"),
        )


# --- 压力与负载解耦 --------------------------------------------------------------


def test_pressure_comes_from_the_pool_not_from_a_bigger_trace():
    """CPU 侧提压只许缩块池，不许换 trace。

    旧写法靠加大目标工作集提压，那会同时抬高请求数、到达密度与总输入 token——
    四档 pressure 之间比的就不只是「缓存更紧张」，负载也换了一套，跨档的定量结论
    不成立。固定 trace 是这两条轴能分开的唯一地方。
    """
    requests = _trace("scan", 1600)
    pools = [pool_size_for_pressure(requests, BS, p) for p in (1, 2, 4, 8)]
    assert pools == sorted(pools, reverse=True), pools
    assert pools[0] == working_set_blocks(requests, BS)

    fingerprint = trace_fingerprint(requests)
    for pool in pools:
        result = replay(requests, policy="lru", num_blocks=pool, block_size=BS, hold_s=1.0)
        # 每一档看到的是同一批请求、同一份 oracle；变的只有块池
        assert len(result.hits) == len(requests)
        assert result.oracle_tokens == sum(oracle_reuse_tokens(requests, BS))
    assert trace_fingerprint(requests) == fingerprint, "replay 不得改动 trace"


def test_pool_size_rejects_a_pressure_the_trace_cannot_express():
    """块池小到装不下单条请求时，测到的是配置错误而不是缓存压力。"""
    requests = _trace("session", 200)
    with pytest.raises(ValueError, match="装不下最大的单条请求"):
        pool_size_for_pressure(requests, BS, 1000)
    with pytest.raises(ValueError, match="pressure 必须为正"):
        pool_size_for_pressure(requests, BS, 0)


def test_topology_seeds_spread_the_result_but_the_content_seed_does_not():
    """跨 topology 的区间是 workload 敏感度；换 content seed 得到的是同一个数。

    确定性重放没有运行噪声，所以「跑 N 个 seed 取区间」只有在 seed 真的换了访问
    拓扑时才有意义。这条用例把两者的区别钉死，防止再出现一份宽度为 0 的区间。
    """
    spec = TraceSpec(kind="scan", block_size=BS)

    def lost(seed, topology_seed):
        requests = build_trace(spec, target_working_set_blocks=1600, seed=seed, topology_seed=topology_seed)
        return replay(requests, policy="lru", num_blocks=400, block_size=BS, hold_s=1.0).lost_reuse_tokens

    by_content = {lost(seed, 3) for seed in (1, 2, 3)}
    assert len(by_content) == 1, f"content seed 不应改变结果，实际 {by_content}"

    by_topology = [lost(0, topo) for topo in range(5)]
    assert max(by_topology) > 1.5 * min(by_topology), by_topology


# --- 确定性扫描冲刷 --------------------------------------------------------------


def test_explicit_scan_shows_which_policies_survive_a_full_cache_flush():
    """`explicit_scan` 的立意：混合 `scan` trace 测不出 scan resistance，这条能。

    构造上扫描段的唯一内容量约等于整个块池，因此纯 recency 策略必然把热集合整个
    让出去；能保住热点的只可能是把「已证明复用过」单独分区的策略。断言写成
    「冲刷后那一轮的命中量」而不是总丢失量——后者混着冷启动，读不出因果。
    """
    requests = build_trace(TraceSpec(kind="explicit_scan", block_size=BS), target_working_set_blocks=800, seed=0)
    pool = pool_size_for_pressure(requests, BS, 2)
    oracle = oracle_reuse_tokens(requests, BS)
    readout_oracle = sum(o for o, r in zip(oracle, requests) if r.phase == 1)
    assert readout_oracle > 0

    def readout_hits(policy):
        result = replay(requests, policy=policy, num_blocks=pool, block_size=BS, hold_s=1.0)
        assert result.retirements == 0, "这一档不应触发容量退休，否则测的是并发不是替换"
        return sum(h for h, r in zip(result.hits, requests) if r.phase == 1)

    assert readout_hits("legacy") == 0, "FIFO 必然被一次性流量整段冲掉"
    assert readout_hits("lru") == 0, "纯 recency 同样保不住：热点的最近访问早于整段扫描"
    assert readout_hits("arc") == readout_oracle, "分区策略应完整保住热集合"


# --- Gate 1 结论快照 ------------------------------------------------------------


@pytest.mark.parametrize("topology_seed", [0, 1, 2, 3, 4])
def test_arc_recovers_lost_reuse_under_scan_pollution(topology_seed):
    """Gate 1 的正面证据：扫描污染下 ARC 少丢一大截，且跨拓扑同向。

    **必须用 `explicit_scan`。** 早先这条用例钉的是 session/4x，那一格在单一固定
    拓扑上 ARC 赢 20 个百分点；换成 10 个真实拓扑后 `prefix_matrix` 显示 ARC 在该格
    其实是 10/10 退化——旧的「胜利」是一个形状产生的假象。ARC 稳定赢的只有它被
    设计来解决的那一类。

    机制断言与结果断言一起写：只看丢失量下降无法区分「ARC 起作用」和「碰巧」，
    ghost 双向命中 + p 落在 [0, capacity) 才说明自适应确实在工作。
    """
    requests = build_trace(
        TraceSpec(kind="explicit_scan", block_size=BS),
        target_working_set_blocks=1600,
        seed=0,
        topology_seed=topology_seed,
    )
    pool = pool_size_for_pressure(requests, BS, 2)
    kw = dict(num_blocks=pool, block_size=BS, hold_s=1.0, hold_jitter=0.5, hold_seed=topology_seed)
    lru = replay(requests, policy="lru", **kw)
    arc = replay(requests, policy="arc", **kw)

    assert lru.lost_reuse_tokens > 0, "这一档 LRU 必须真的有损失，否则无从改善"
    assert arc.lost_reuse_tokens < lru.lost_reuse_tokens
    assert arc.capture_ratio - lru.capture_ratio > 0.30, (
        f"LRU {lru.capture_ratio:.1%} → ARC {arc.capture_ratio:.1%}"
    )

    stats = arc.stats
    assert stats["b1_ghost_hits"] > 0 and stats["b2_ghost_hits"] > 0, "自适应必须是双向的"
    assert 0 <= stats["target_t1"] < stats["capacity"], stats
    assert arc.retirements == 0


@pytest.mark.parametrize("kind", ["session", "scan", "shift"])
def test_arc_concedes_at_low_pressure_only_where_adaptation_is_one_directional(kind):
    """低压让步的成因：单向自适应。**移植到作者语义后，让步不再普遍存在。**

    机制：``_adapt(grow=False)`` 只在 B2 ghost 命中时触发。淘汰 churn 不足时 B2 命中
    恒为 0，``target_t1`` 只能单调增长，``|T1| + |T1_active| > target_t1`` 越来越难成立，
    victim 于是被路由进 T2——已经证明会被复用的那个分区。

    旧实现的 ``_replace`` 只看 ``|T1|``、不计在用块，三档低压全部触发这个退化。按作者
    语义把在用块计进 ``n1`` 之后，scan/2× 与 shift/2× 的自适应根本不再启动（B1、B2 命中
    都是 0），让步随之消失；只有 session/2× 仍有单向自适应，也仍在让步。

    因此断言写成**相关性**而不是一个阈值：让步 ⟺ 单向自适应。阈值是单拓扑的产物，
    顶破了说不清是行为变了还是换了个拓扑；这条相关性被破坏才说明机制变了。
    """
    requests = _trace(kind, 1600)
    pool = pool_size_for_pressure(requests, BS, 2)
    lru = replay(requests, policy="lru", num_blocks=pool, block_size=BS, hold_s=1.0)
    arc = replay(requests, policy="arc", num_blocks=pool, block_size=BS, hold_s=1.0)

    assert lru.lost_reuse_tokens == 0, "这一档 LRU 必须是满分，否则不构成「让步」"
    assert arc.retirements == 0, "不得混进容量压力"
    b1_hits, b2_hits = arc.stats["b1_ghost_hits"], arc.stats["b2_ghost_hits"]

    if arc.lost_reuse_tokens > 0:
        assert b1_hits > 0 and b2_hits == 0, (
            f"让步了却不是单向自适应（B1 {b1_hits} / B2 {b2_hits}），成因解释失效，必须重新分析"
        )
    else:
        assert (b1_hits, b2_hits) == (0, 0), (
            f"没让步却发生了自适应（B1 {b1_hits} / B2 {b2_hits}），与机制解释不符"
        )


def test_arc_wins_low_pressure_scan_resistance_from_the_partition_alone():
    """``explicit_scan`` / 2×：ARC 全捕获而 LRU 只捕获一半，**且一次 ghost 命中都没有**。

    与上一条并排读：赢的来源是 T1/T2 分区本身——一次性流量停在 T1 并被优先淘汰，
    已证明复用的热集合待在 T2 受保护——而不是 ``target_t1`` 的自适应。移植前这一格
    要靠双向 ghost 反馈才赢，那个解释已被本条证伪。
    """
    requests = build_trace(TraceSpec(kind="explicit_scan", block_size=BS), target_working_set_blocks=1600, seed=0)
    pool = pool_size_for_pressure(requests, BS, 2)
    lru = replay(requests, policy="lru", num_blocks=pool, block_size=BS, hold_s=1.0)
    arc = replay(requests, policy="arc", num_blocks=pool, block_size=BS, hold_s=1.0)

    assert arc.capture_ratio > lru.capture_ratio + 0.30, (
        f"LRU {lru.capture_ratio:.1%} → ARC {arc.capture_ratio:.1%}"
    )
    assert arc.lost_reuse_tokens == 0 and lru.lost_reuse_tokens > 0
    assert (arc.stats["b1_ghost_hits"], arc.stats["b2_ghost_hits"]) == (0, 0), (
        "这一格的收益不来自自适应；一旦 ghost 开始命中，成因解释需要重写"
    )
    assert arc.stats["target_t1"] == 0, "target_t1 全程没动过"
