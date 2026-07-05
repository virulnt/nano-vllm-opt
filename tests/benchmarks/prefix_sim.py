"""Prefix Cache 替换策略的纯 CPU 重放模拟器（Gate 1）。

跑的是**真的 `BlockManager`**，不是另写一套缓存模型：命中判定、链式哈希、尾块不共享、
引用计数与回收全部走生产代码，只把「模型前向」这一步去掉。自写第二套缓存语义等于把
「策略在真引擎里是否有效」交给运气。

因此它能判的与不能判的必须说清楚：

- **能判**：给定 trace 与块池容量，哪种替换策略少丢多少可复用 token。这正是
  ``EvictionPolicy → LostReuseTokens`` 这一段因果链，Gate 1 只判到这里；
- **不能判**：TTFT、吞吐、调度交织、抢占。后半段 ``LostReuseTokens → 实际 prefill
  → TTFT`` 必须由 ``bench_prefix_cache`` 在真实 serving 下测（Gate 2）。

## 串行重放能分开什么、不能分开什么

请求可以**并发在飞**：`hold_s` 指定一条请求占住其 KV 块多久（trace 时间），期间后
到的请求正常分配。`hold_s=0` 退化成串行重放。

串行档**不是**通用的「测不出替换策略」——这条旧前提过宽，已删除。它精确地只对
`legacy` 与 `lru` 这一对成立：块一写完就释放时「释放顺序」恒等于「访问顺序」，
`legacy` 的 FIFO 序与 LRU 的 last-access 序按构造完全一致，两档给出同一个 victim
（实测 scan/8x 是 31,168 对 31,072，差 0.3%）。`hold_s` 为正但**恒定**时同样退化，
因为持有时长一致时释放顺序仍等于到达顺序；实测五 workload × 四压力 × 十拓扑共 200 格
两者捕获率逐格精确相等。因此**比较 legacy 与 LRU 必须给正的 `hold_jitter`**。

`arc` 与 `lru` 的分野不依赖这一条：ARC 的 T1/T2 分区与 active 归属是结构性的，
串行重放下照样区分得开。到期请求按 `(完成时刻, 到达序)` 释放，因此 `hold_jitter > 0`
时回池顺序真的会跟着抖动走，而不是被 in_flight 的插入序抹平。

## 两条刻意的简化及其后果

1. **不生成输出 token**。trace 里没有任何 prompt 由模型输出拼成，输出写满的块永远
   不可能被命中，忽略它们不改变可复用前缀的集合，但会让块池压力比真实运行略低。
2. **块池不足时退休最老的在飞请求**，而不是像引擎那样抢占重跑。两者都释放块，但
   代价模型不同，因此 `retirements` 必须随结果一起看：它显著非零就说明这一格测的是
   容量压力而不是替换策略，与 `bench_prefix_cache` 对 `preemptions` 判废同理。

``cache_access_time`` 取 trace 的逻辑到达时刻而不是墙钟：LRU 的排序键必须来自 trace，
否则整条 trace 会在几毫秒内跑完，所有时间戳挤在一起，LRU 退化成入队序。

ARC 把 capacity 取作物理块总数，其前提是淘汰时刻绝大多数块都在缓存里；`used_blocks_
at_eviction_*` 就是该前提的现场检查，不能默认成立（见 `ArcFreeBlockQueue`）。
"""

import sys
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence
from myvllm.sampling_params import SamplingParams
from tests.benchmarks.prefix_trace import PrefixRequest, oracle_reuse_tokens, working_set_blocks


@dataclass(frozen=True)
class SimResult:
    """一次重放的结果。

    Attributes:
        policy: 被测策略名。
        hit_tokens: 实际命中的整块 prefix token 总数。
        oracle_tokens: 无限大 cache 下的可复用上界。
        lost_reuse_tokens: ``oracle - hit``，即因淘汰导致的重复 prefill token 数。
        retirements: 因块池不足而被提前退休的在飞请求数。显著非零即判废（见模块
            docstring），该格测的是容量压力而不是替换策略。
        max_in_flight: 实际达到的最大并发在飞请求数。
        hits: 逐请求命中量，顺序与输入 trace 一致。
        stats: 策略的机制计数器（``FreeBlockQueue.stats()``）。
    """

    policy: str
    hit_tokens: int
    oracle_tokens: int
    lost_reuse_tokens: int
    retirements: int
    max_in_flight: int
    hits: list[int]
    stats: dict

    @property
    def capture_ratio(self) -> float:
        """实际命中 / 可复用上界；oracle 为 0 时定义为 1.0（无可捕获的复用）。"""
        return self.hit_tokens / self.oracle_tokens if self.oracle_tokens else 1.0


def pool_size_for_pressure(requests: "SequenceABC[PrefixRequest]", block_size: int, pressure: float) -> int:
    """把 cache pressure 换算成块池容量：``pressure = 工作集块数 / 块池块数``。

    CPU 侧的压力自变量是**块池**，不是 trace。靠加大目标工作集提压（GPU 侧被迫如此，
    因为 ``num_kvcache_blocks`` 不可设）会同时抬高请求数、到达密度与总输入 token，
    四档 pressure 之间比的就不只是缓存更紧张，负载也换了一套。固定 trace、缩块池是
    这两条轴唯一能分开的地方，因此 CPU 矩阵必须走这条路。

    Raises:
        ValueError: pressure 非正，或换算出的块池装不下单条最大请求——后者不是缓存
            压力而是配置错误，重放会直接抛错。
    """
    if pressure <= 0:
        raise ValueError(f"pressure 必须为正，实际 {pressure}")
    blocks = max(1, round(working_set_blocks(requests, block_size) / pressure))
    largest = max((len(r.prompt) + block_size - 1) // block_size for r in requests)
    if blocks < largest:
        raise ValueError(
            f"pressure={pressure} 换算出的块池只有 {blocks} 块，装不下最大的单条请求（{largest} 块）。"
            "这一档超出了该 trace 能表达的压力范围，应换更小的 pressure 或更短的 prompt。"
        )
    return blocks


def replay(
    requests: "SequenceABC[PrefixRequest]",
    *,
    policy: str,
    num_blocks: int,
    block_size: int,
    hold_s: float = 1.0,
    hold_jitter: float = 0.0,
    hold_seed: int = 0,
    manager: "BlockManager | None" = None,
) -> SimResult:
    """按到达顺序把 trace 重放进一个 ``BlockManager``。

    Args:
        requests: 已按 ``arrival_s`` 升序排列的 trace。
        policy: ``legacy`` | ``lru`` | ``arc``。
        num_blocks: 块池容量；``工作集块数 / num_blocks`` 即 cache pressure。
        block_size: 与 trace 生成时一致，否则块划分不是同一批块。
        hold_s: 一条请求占住其 KV 块的 trace 时长的**基准值**。**必须为正**才能测出
            替换策略，理由见模块 docstring；``0`` 是退化的串行档，只用于回归对拍。
        hold_jitter: 逐请求持有时长的相对抖动幅度。**区分 legacy 与 LRU 必须为正**：
            持有时长恒定时「块释放顺序」恒等于「到达顺序」，于是 LRU 的排序键与
            legacy 的 FIFO 序按构造完全一致，两档策略给出逐字节相同的结果——模块
            docstring 只点了 ``hold_s=0`` 这一档，实际上任何常数 hold 都退化。真实
            serving 里请求的输出长度不同，持有时长本就不齐。
        hold_seed: 抖动种子。同一条 trace 的各档策略必须看到**同一组**持有时长，
            否则比的不是策略；因此它与 policy 无关，由调用方按 trace 固定。
        manager: 复用一个已有的 ``BlockManager`` 而不是新建。给它是为了让「在同一个
            块池上换策略」这条路径可测——``bench_prefix_cache`` 的同进程轮转正是这么
            换的（换 ``free_block_ids`` + ``reset_prefix_cache``），而那条路径若与
            全新块池不等价，整组 GPU 结果都不可比。调用方负责已经把策略换好。

    Returns:
        SimResult。

    Raises:
        ValueError: ``hold_s`` 为负、``hold_jitter`` 不在 [0, 1)、传入 manager 的块数与
            ``num_blocks`` 不符，或某条
            请求单独就装不下整个块池——后者不是缓存压力而是配置错误，会让结果读起来
            像「策略很差」。
    """
    if hold_s < 0:
        raise ValueError(f"hold_s 必须非负，实际 {hold_s}")
    if not 0.0 <= hold_jitter < 1.0:
        raise ValueError(f"hold_jitter 必须落在 [0, 1)，实际 {hold_jitter}")
    # 与 policy 无关的独立 rng：各档策略必须看到同一组持有时长
    hold_rng = Random(hold_seed) if hold_jitter else None
    Sequence.block_size = block_size
    if manager is None:
        manager = BlockManager(num_blocks, block_size, policy)
    elif len(manager.blocks) != num_blocks:
        raise ValueError(f"传入 manager 有 {len(manager.blocks)} 块，与 num_blocks={num_blocks} 不符")
    hits: list[int] = []
    # (释放时刻, 到达序, seq)；到达序保证同一释放时刻下的退休顺序确定
    in_flight: list[tuple[float, int, Sequence]] = []
    retirements = 0
    max_in_flight = 0

    def retire(entry) -> None:
        manager.deallocate(entry[2])

    for index, request in enumerate(requests):
        now = request.arrival_s
        # 到期的请求先释放：它们的块在本次分配中才可能被复用或覆盖。
        # **必须按 (完成时刻, 到达序) 排序**：in_flight 的插入序是到达序，
        # hold_jitter > 0 时两者不一致，而回池顺序直接决定块进 T1/T2 的次序与
        # LRU 堆里的相对位置。照插入序释放等于把抖动的效果抹掉了（缺陷 D2）。
        expired = sorted((e for e in in_flight if e[0] <= now), key=lambda e: (e[0], e[1]))
        in_flight = [e for e in in_flight if e[0] > now]
        for entry in expired:
            retire(entry)

        seq = Sequence(list(request.prompt), SamplingParams(temperature=0.0, ignore_eos=True))
        # 逻辑到达时刻，不是墙钟：LRU 的排序键必须来自 trace（见模块 docstring）
        seq.cache_access_time = now
        if seq.num_blocks > num_blocks:
            raise ValueError(
                f"块池装不下单条请求：需 {seq.num_blocks} 块，池共 {num_blocks} 块。"
                "请调大 num_blocks 或调小 trace 的 prompt 块数。"
            )
        # 块不够就退休最老的在飞请求。引擎在这里会抢占重跑，代价模型不同，
        # 因此把次数记下来交给调用方判废，而不是假装无事发生
        while (num_cached_blocks := manager.can_allocate(seq)) < 0:
            in_flight.sort(key=lambda e: (e[0], e[1]))
            retire(in_flight.pop(0))
            retirements += 1

        manager.allocate(seq, num_cached_blocks)
        seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
        manager.hash_blocks(seq)
        seq.num_cached_tokens = seq.num_tokens
        seq.num_scheduled_tokens = 0
        hits.append(num_cached_blocks * block_size)
        hold = hold_s if hold_rng is None else hold_s * (1.0 + hold_rng.uniform(-hold_jitter, hold_jitter))
        in_flight.append((now + hold, index, seq))
        max_in_flight = max(max_in_flight, len(in_flight))

    for entry in sorted(in_flight, key=lambda e: (e[0], e[1])):
        retire(entry)

    oracle = sum(oracle_reuse_tokens(requests, block_size))
    hit_tokens = sum(hits)
    return SimResult(
        policy=policy,
        hit_tokens=hit_tokens,
        oracle_tokens=oracle,
        lost_reuse_tokens=oracle - hit_tokens,
        retirements=retirements,
        max_in_flight=max_in_flight,
        hits=hits,
        stats=manager.free_block_ids.stats(),
    )
