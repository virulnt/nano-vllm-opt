"""前缀缓存评测用的合成访问 trace 与离线可复用前缀 oracle。

四类访问模式。**它们是 trace 侧的构造标签，替换策略看不到**：策略只看得到
block hash 与命中/未命中，不读任何上游 workload 标注。

- **session**（时间复用）：多轮会话，turn N+1 的 prompt = turn N 的 prompt + 一段
  回复，复用间隔以秒计。LRU 的主场，用于验证 ARC 不应在这里劣化；
- **structural**（稳定热点）：``[system prompt][tool defs][shared doc]`` + 各不相同的
  user query，请求彼此独立但共享很长的稳定前缀，复用间隔很短；
- **scan**（热点 + 扫描污染）：40% session + 30% structural + 30% 一次性请求。
  一次性流量把只用一次的块冲进空闲池，是 scan resistance 的主战场；
- **shift**（热度迁移）：前半段 session 主导（7:2:1），后半段 structural 主导
  （2:7:1），一次性流量占比不变。用于观察策略能否随热点迁移自适应；
- **explicit_scan**（确定性扫描冲刷）：热集合连访两轮 → 一段一次性流量整体冲过 →
  再访问热集合。前四种靠混合流量*碰巧*形成合适的复用距离，实测里 `scan` 常常出现
  LRU 零损失、测不出 scan resistance 的情况；这一种把「热点是否被保住」做成可直接
  读出的量：最后一轮的命中量就是答案。

## 两条正交的种子

`seed` 只决定 token 取值。它**不改变复用结构**——token 从 1 万词表随机抽、永不撞
哈希，因此复用关系完全由组的排列决定。换言之只换 `seed` 重跑，确定性重放会给出
逐字节相同的丢失量，它不是一个方差来源。

`topology_seed` 才是：它在每个配比周期内打乱组的顺序，改变一次性流量落在哪几个
位置、以及同一会话两轮之间夹了多少别的流量（复用距离）。跨 topology 取区间量的是
「结论对 workload 形状有多敏感」，不是运行噪声——确定性重放没有运行噪声。
`None` 保留固定周期序列，用于回归对拍。

## 两条构造约束

1. **turn N+1 的 prompt 由离线预生成的合成回复拼成，不用模型真实输出**。这样
   (a) 可复用前缀完全由 trace 决定、可离线精确计算；(b) 换策略/换量化模式时 trace
   完全一致，实验可比。请求本身用 ``ignore_eos`` + 固定 ``max_tokens``，其输出永远
   不被复用。
2. **所有 prompt 长度都是 block_size 的整数倍**。这让「prompt 写满的块」与「输出写
   满的块」不会混在同一个物理块里，于是引擎注册的 prompt 侧哈希与本模块 oracle 算
   出的哈希逐块一一对应——否则边界块混着 prompt 尾巴和模型输出，oracle 无法离线复现。

## 压力的自变量是「同一时间窗内的不同前缀数量」，不是并发

``build_trace`` 按目标工作集块数生成，调用方据引擎实测的 ``num_kvcache_blocks``
换算。**trace 的总时长固定为 ``trace_duration_s``，组的到达间隔由目标块数反推**：
压力越高 = 同一段时间里涌进越多互不相同的会话/文档，而不是把同样密度的流量拉得
更长。后者是本模块最初的写法，也是一个方法学陷阱——工作集与时间跨度同比例增长，
瞬时缓存竞争恒定不变，四档 pressure 会测出四张一模一样的表。

密度上去了但**并发没上去**：每条请求用 ``ignore_eos`` + 很小的 ``max_tokens``，
写完就结束，active KV 始终很浅，涨的是「刚写完、还可能被复用」的空闲缓存块。
靠拉高并发制造压力会触发 ``Scheduler.preempt``，测到的就变成 active memory
pressure 而不是 prefix replacement，因此 benchmark 侧对 ``preemptions`` 判废。

会话内部与文档组内部的到达间隔（``session_gap_s`` / ``structural_gap_s``）是各自
访问模式的固有时间尺度，**不随 pressure 变**，否则四档 pressure 之间不可比。
"""

import hashlib
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myvllm.engine.block_manager import BlockManager

# 合成 token 的取值域。与 serving_common 的 synthetic prompt 生成同口径，避免命中真实 BPE 结构。
_VOCAB = 10_000

# trace 家族名；引擎侧不可见，只用于生成与结果分析
TRACE_KINDS = ("session", "structural", "scan", "shift", "explicit_scan")


@dataclass(frozen=True)
class PrefixRequest:
    """trace 中的一条请求。

    Attributes:
        arrival_s: 相对起点的到达时刻（秒）。
        family: 该请求所属的前缀家族，**仅供结果分析**，不透传给引擎——
            策略是 label-free 的，只看得到 hash / hit / miss。
        prompt: prompt token id，长度恒为 ``block_size`` 的整数倍。
        session_id: 归属的会话/文档组，仅用于结果分析，不进引擎。
        phase: ``shift`` trace 的阶段编号（0/1）；其他 kind 恒为 0。同样只用于结果
            分析，引擎看不到它。
    """

    arrival_s: float
    family: str
    prompt: tuple[int, ...]
    session_id: str
    phase: int = 0


def closed_block_hashes(token_ids: "Sequence[int]", block_size: int) -> list[int]:
    """返回一条 prompt 会注册进 prefix cache 的链式块哈希（尾部未满块不算）。

    直接复用 ``BlockManager.compute_hash``：自写第二套哈希等于把「oracle 与被测
    实现是否一致」交给运气。
    """
    hashes: list[int] = []
    h = -1
    for i in range(len(token_ids) // block_size):
        h = BlockManager.compute_hash(list(token_ids[i * block_size : (i + 1) * block_size]), h)
        hashes.append(h)
    return hashes


def _tokens(rng: Random, n: int) -> list[int]:
    return [rng.randrange(_VOCAB) for _ in range(n)]


def _jitter(rng: "Random | None", value: float, spread: float) -> float:
    """在 ``value`` 附近取一个相对幅度为 ``spread`` 的值；rng 为 None 时原样返回。

    抖动是**对称**的：期望值不变，因此整条 trace 的工作集与到达密度不随
    topology_seed 系统性漂移，四档 pressure 之间仍然可比。
    """
    return value if rng is None else value * (1.0 + rng.uniform(-spread, spread))


def _jitter_int(rng: "Random | None", value: int, spread: float, *, minimum: int = 1) -> int:
    return value if rng is None else max(minimum, round(_jitter(rng, value, spread)))


def oracle_reuse_tokens(requests: Sequence[PrefixRequest], block_size: int) -> list[int]:
    """若 prefix cache 无限大，每条请求最多能复用的整块 prefix token 数。

    必须与引擎语义逐条对齐，否则 ``reuse_capture_ratio`` 会带上一个恒定偏差：

    - 块对齐 + 链式哈希（同 ``BlockManager.compute_hash``）；
    - **尾块不参与共享**：``can_allocate`` 的循环是 ``range(num_blocks - 1)``，
      尾块可能继续追加 token；
    - 首次失配即断链（前缀依赖）；
    - 只有**更早到达**的请求写下的块才可能被命中。

    本函数不建模输出 token 写满的块：trace 里没有任何 prompt 由模型输出拼成
    （见模块 docstring 的构造约束 1、2），那些块永远不可能被命中。
    """
    registered: set[int] = set()
    result: list[int] = []
    for request in requests:
        # prompt 恒为块整数倍，故 closed_block_hashes 给出的就是全部 num_blocks 个块
        hashes = closed_block_hashes(request.prompt, block_size)
        hit_blocks = 0
        for h in hashes[: len(hashes) - 1]:
            if h not in registered:
                break
            hit_blocks += 1
        result.append(hit_blocks * block_size)
        registered.update(hashes)
    return result


def working_set_blocks(requests: Sequence[PrefixRequest], block_size: int) -> int:
    """trace 中互不相同的可缓存块数，即「前缀工作集」的大小。"""
    distinct: set[int] = set()
    for request in requests:
        distinct.update(closed_block_hashes(request.prompt, block_size))
    return len(distinct)


def trace_fingerprint(requests: Sequence[PrefixRequest]) -> str:
    """trace 内容的 SHA-256 前 16 位十六进制。

    存在的理由：策略对比只有在两侧重放**同一条 trace** 时才成立，而 trace 由
    ``(spec, target_working_set_blocks, seed)`` 三者决定，其中 target 来自各 worker
    自己读到的 ``num_kvcache_blocks``——它随显存实测漂移。指纹把「两格是否可比」
    从推断变成校验：不一致就判废，而不是照着 (workload, pressure) 硬配对。

    只覆盖真正决定重放结果的字段：到达时刻与 prompt。``family`` / ``session_id`` /
    ``phase`` 是结果分析用的构造标签，引擎看不到，改动它们不影响可比性。

    到达时刻按 9 位小数格式化后入摘要：float 的 repr 在跨版本上不保证稳定，而
    trace 的时间尺度是秒级，9 位小数远超需要的分辨率。
    """
    digest = hashlib.sha256()
    for request in requests:
        digest.update(f"{request.arrival_s:.9f}|".encode())
        digest.update(",".join(map(str, request.prompt)).encode())
        digest.update(b";")
    return digest.hexdigest()[:16]


def _session_group(
    rng: Random,
    *,
    session_id: str,
    family: str,
    start_s: float,
    turns: int,
    base_blocks: int,
    turn_blocks: int,
    gap_s: float,
    block_size: int,
    phase: int = 0,
) -> list[PrefixRequest]:
    """一条多轮会话：turn N+1 = turn N 的 prompt + 一段合成回复与新提问。"""
    prompt = _tokens(rng, base_blocks * block_size)
    requests = []
    for turn in range(turns):
        requests.append(
            PrefixRequest(
                arrival_s=start_s + turn * gap_s,
                family=family,
                prompt=tuple(prompt),
                session_id=session_id,
                phase=phase,
            )
        )
        # 预生成的「回复 + 下一问」；块对齐保证下一轮的可命中前缀恰好是本轮的整块
        prompt = prompt + _tokens(rng, turn_blocks * block_size)
    return requests


def _structural_group(
    rng: Random,
    *,
    session_id: str,
    family: str,
    start_s: float,
    num_requests: int,
    shared_blocks: int,
    query_blocks: int,
    gap_s: float,
    block_size: int,
    phase: int = 0,
) -> list[PrefixRequest]:
    """一组共享长稳定前缀（system prompt + tool defs + doc）的独立单轮请求。"""
    shared = _tokens(rng, shared_blocks * block_size)
    return [
        PrefixRequest(
            arrival_s=start_s + index * gap_s,
            family=family,
            prompt=tuple(shared + _tokens(rng, query_blocks * block_size)),
            session_id=session_id,
            phase=phase,
        )
        for index in range(num_requests)
    ]


@dataclass(frozen=True)
class TraceSpec:
    """一份 trace 的形状参数（块为单位，避免 token 数不是块整数倍）。"""

    kind: str = "scan"
    block_size: int = 16
    # session：每会话轮数、首轮块数、每轮增量块数、轮间隔。
    # 默认轮间隔取「人在读完回复后再发一轮」的量级，与 structural 拉开一个数量级：
    # 两类复用的时间尺度必须不同，否则整条 trace 只剩一种 recency 模式，
    # 任何策略都退化成 LRU，测不出差异。
    session_turns: int = 4
    session_base_blocks: int = 8
    session_turn_blocks: int = 4
    session_gap_s: float = 8.0
    # structural：每组请求数、共享前缀块数、独立 query 块数、组内请求间隔。
    # 结构复用来自并发 API 调用共享同一份 system prompt/文档，间隔比人类会话短一个
    # 数量级。
    structural_group_requests: int = 6
    structural_shared_blocks: int = 16
    structural_query_blocks: int = 2
    structural_gap_s: float = 0.5
    # 一次性请求（unique）的块数：写一次、永不复用，是扫描污染的来源
    singleton_blocks: int = 12
    # trace 的目标总时长（秒）。组的到达间隔 = 时长 / 组数，由目标工作集反推，
    # 见模块 docstring 的「压力的自变量」。
    trace_duration_s: float = 60.0
    # scan 的配比（session / structural / unique），按组轮转
    scan_weights: tuple[int, int, int] = (4, 3, 3)
    # shift 的两段配比：前半段 session 主导，后半段 structural 主导，一次性流量
    # 占比不变。只有配比变、各家族的固有时间尺度不变，因此观察到的行为变化只能
    # 来自策略自适应，而不是 trace 的时间尺度变了。
    shift_weights: tuple[tuple[int, int, int], tuple[int, int, int]] = ((7, 2, 1), (2, 7, 1))
    # explicit_scan：每个热点文档的块数、扫描前访问热集合的轮数、扫描段唯一块数与
    # 热集合块数之比。scan_multiple=1 且 pressure=2 时，扫描段单独就能填满整个块池，
    # 这是「热点会不会被一次性流量整体冲掉」这个问题最干净的提法。
    # topology_seed 生效时，逐组参数的相对抖动幅度（轮数、组内请求数、组内间隔）。
    # 混合家族（scan / shift）本来就能靠打乱组顺序制造形状差异；单家族 trace 只有
    # 一种组，不抖动的话 N 个 topology_seed 会生成同一条 trace，区间宽度恒为 0。
    topology_jitter: float = 0.5
    explicit_hot_doc_blocks: int = 8
    explicit_hot_rounds: int = 2
    explicit_scan_multiple: float = 1.0


def _kind_from_weights(weights: "tuple[int, int, int]", slot: int) -> str:
    session_w, structural_w, _ = weights
    if slot < session_w:
        return "session"
    return "structural" if slot < session_w + structural_w else "singleton"


def _group_kind(
    spec: TraceSpec,
    group_index: int,
    num_groups: int,
    rng: "Random | None" = None,
    cache: dict | None = None,
) -> tuple[str, int]:
    """返回该组的访问模式与所属阶段。

    ``rng`` 为 None 时是固定周期序列（scan 恒为「会话×4、共享×3、一次性×3」轮转）。
    给了 rng 就**在周期内**打乱顺序：配比逐周期守恒，变的只是排列。守恒是必须的
    ——全局打乱会让 shift 的两段热点配比被抹平，那条 trace 的整个立意就没了。
    """
    if spec.kind == "scan":
        phase, weights = 0, spec.scan_weights
    elif spec.kind == "shift":
        phase = 0 if group_index < num_groups / 2 else 1
        weights = spec.shift_weights[phase]
    else:
        return spec.kind, 0
    period = sum(weights)
    slot = group_index % period
    if rng is None:
        return _kind_from_weights(weights, slot), phase
    # 阶段进 key：shift 的相位边界不一定落在周期边界上，跨界的那个周期两侧配比不同
    key = (phase, group_index // period)
    kinds = cache.get(key) if cache is not None else None
    if kinds is None:
        kinds = [_kind_from_weights(weights, i) for i in range(period)]
        rng.shuffle(kinds)
        if cache is not None:
            cache[key] = kinds
    return kinds[slot], phase


def _blocks_per_group(spec: TraceSpec, kind: str) -> int:
    """一组贡献的互不相同的可缓存块数（token 随机，不会意外撞哈希）。"""
    if kind == "session":
        return spec.session_base_blocks + (spec.session_turns - 1) * spec.session_turn_blocks
    if kind == "structural":
        return spec.structural_shared_blocks + spec.structural_group_requests * spec.structural_query_blocks
    return spec.singleton_blocks


def _explicit_scan_trace(
    rng: Random,
    spec: TraceSpec,
    target_working_set_blocks: int,
    topo_rng: "Random | None" = None,
) -> list[PrefixRequest]:
    """确定性的 scan-resistance microtrace：热集合连访两轮 → 一次性冲刷 → 再访问热集合。

    和 ``scan`` 的区别不是配比而是**因果可读性**。``scan`` 把三类流量按周期混在一起，
    热点的复用距离是副产品，实测里 LRU 常常做到零损失，那一格根本没在考 scan
    resistance。这条 trace 把三件事拆成三段：

    1. 热集合第一轮——冷启动，全部 miss，内容进池；
    2. 热集合第二轮——全部命中，于是这些块在策略眼里变成「已证明会被复用」
       （ARC 的 T2、LRU 的近期访问）；
    3. 一段一次性流量整体冲过，其唯一内容量按 ``explicit_scan_multiple`` 相对热集合
       定尺；随后热集合再访问一轮。

    最后一轮的命中量就是「策略保住了多少热点」，不需要再从混合流量里反推。该轮标记
    ``phase=1``，故 ``hit_tokens_by_family_by_phase["phase2"]`` 直接就是这个量。

    尺寸按目标工作集切分：热集合与扫描段之和等于 ``target_working_set_blocks``，
    因此 ``pressure = 工作集 / 块池`` 的口径与其他 kind 一致，四档之间可比。
    """
    block_size = spec.block_size
    hot_blocks = max(spec.explicit_hot_doc_blocks, round(target_working_set_blocks / (1 + spec.explicit_scan_multiple)))
    num_docs = max(1, hot_blocks // spec.explicit_hot_doc_blocks)
    hot_blocks = num_docs * spec.explicit_hot_doc_blocks
    scan_blocks = max(0, target_working_set_blocks - hot_blocks)
    num_scan = math.ceil(scan_blocks / spec.singleton_blocks) if scan_blocks else 0

    # 热点文档的 prompt 预先生成一次，三轮共用同一份内容——复用必须来自同一份
    # 内容而不是同构的另一份，否则命中的是别的块
    docs = [tuple(_tokens(rng, spec.explicit_hot_doc_blocks * block_size)) for _ in range(num_docs)]
    scans = [tuple(_tokens(rng, spec.singleton_blocks * block_size)) for _ in range(num_scan)]

    # 四段等分整条时长：前 explicit_hot_rounds 段是热集合轮次，随后是扫描段，
    # 最后一段是冲刷后的热集合。段内按请求数均分到达时刻。
    num_segments = spec.explicit_hot_rounds + 2
    segment_s = spec.trace_duration_s / num_segments

    def spread(items, segment_index, phase):
        """把一段内容均匀铺在一个时间段里。

        ``topo_rng`` 非空时打乱访问顺序：热集合的内容不变（复用必须来自同一份内容），
        变的是每份内容在本轮里被访问的位置，也就是它与自己上一次访问之间隔了多少
        别的流量——复用距离。这是这条单家族 trace 唯一的形状自由度。
        """
        order = list(enumerate(items))
        if topo_rng is not None:
            topo_rng.shuffle(order)
        start = segment_index * segment_s
        gap = segment_s / max(1, len(order))
        return [
            PrefixRequest(
                arrival_s=start + slot * gap,
                family="unique" if phase == -1 else "hot",
                prompt=prompt,
                session_id=f"scan{index}" if phase == -1 else f"doc{index}",
                phase=max(0, phase),
            )
            for slot, (index, prompt) in enumerate(order)
        ]

    requests: list[PrefixRequest] = []
    for round_index in range(spec.explicit_hot_rounds):
        requests.extend(spread(docs, round_index, 0))
    requests.extend(spread(scans, spec.explicit_hot_rounds, -1))
    requests.extend(spread(docs, spec.explicit_hot_rounds + 1, 1))
    return requests


def estimate_group_count(spec: TraceSpec, target_working_set_blocks: int) -> int:
    """达到目标工作集所需的组数；用于反推组间隔，使 trace 时长与 pressure 无关。"""
    kinds = ("session", "structural", "singleton")
    if spec.kind == "scan":
        weight_sets = (spec.scan_weights,)
    elif spec.kind == "shift":
        weight_sets = spec.shift_weights
    else:
        weight_sets = ()
    if weight_sets:
        # 多段配比取平均：两段等长，平均即整条 trace 的每组期望块数
        per_group = sum(
            sum(w * _blocks_per_group(spec, kind) for w, kind in zip(weights, kinds)) / sum(weights)
            for weights in weight_sets
        ) / len(weight_sets)
    else:
        per_group = _blocks_per_group(spec, spec.kind)
    return max(1, math.ceil(target_working_set_blocks / per_group))


def build_trace(
    spec: TraceSpec,
    *,
    target_working_set_blocks: int,
    seed: int,
    topology_seed: int | None = None,
    max_groups: int = 100_000,
) -> list[PrefixRequest]:
    """按目标工作集块数生成 trace，返回按到达时刻升序的请求列表。

    组数由目标块数反推，组间隔 = ``spec.trace_duration_s / 组数``，因此**提高
    pressure 提高的是到达密度而不是 trace 时长**（见模块 docstring）。

    Args:
        spec: trace 形状。
        target_working_set_blocks: 目标「前缀工作集块数」，调用方按
            ``pressure * num_kvcache_blocks`` 算出。
        seed: 随机种子，**只决定 token 取值**；它不改变复用结构，因此不是方差来源
            （见模块 docstring「两条正交的种子」）。profile 与 evaluation trace 必须
            用不同 seed。
        topology_seed: 组排列的种子。``None`` 保留固定周期序列（旧行为，回归对拍
            用）；给整数则在每个配比周期内打乱顺序，改变一次性流量的落点与复用
            距离。跨多个 topology_seed 取区间才能说明结论对 workload 形状的敏感度。
        max_groups: 保护上限，防止参数配错时无限生成。

    Returns:
        请求列表，其 ``working_set_blocks`` 不小于目标值（最后一组会略微超出）。

    Raises:
        ValueError: kind 未知，或达到 ``max_groups`` 仍未到达目标。
    """
    if spec.kind not in TRACE_KINDS:
        raise ValueError(f"未知 trace kind {spec.kind!r}，可选 {TRACE_KINDS}")
    if target_working_set_blocks <= 0:
        raise ValueError(f"target_working_set_blocks 必须为正，实际 {target_working_set_blocks}")
    if spec.trace_duration_s <= 0:
        raise ValueError(f"trace_duration_s 必须为正，实际 {spec.trace_duration_s}")
    rng = Random(seed)
    # 两个 Random 分开：改 topology_seed 不得动 token 取值，反之亦然，否则两条轴
    # 又缠在一起，跨拓扑的区间会混进内容变化
    topo_rng = Random(topology_seed) if topology_seed is not None else None
    kind_cache: dict = {}
    if spec.kind == "explicit_scan":
        return sorted(
            _explicit_scan_trace(rng, spec, target_working_set_blocks, topo_rng), key=lambda r: r.arrival_s
        )
    planned_groups = estimate_group_count(spec, target_working_set_blocks)
    group_gap_s = spec.trace_duration_s / planned_groups
    requests: list[PrefixRequest] = []
    now = 0.0
    for group_index in range(max_groups):
        kind, phase = _group_kind(spec, group_index, planned_groups, topo_rng, kind_cache)
        if kind == "session":
            group = _session_group(
                rng,
                session_id=f"s{group_index}",
                family="session",
                start_s=now,
                # 逐组抖动轮数与轮间隔：单家族 trace 的形状差异只能来自这里
                turns=_jitter_int(topo_rng, spec.session_turns, spec.topology_jitter, minimum=2),
                base_blocks=spec.session_base_blocks,
                turn_blocks=spec.session_turn_blocks,
                gap_s=_jitter(topo_rng, spec.session_gap_s, spec.topology_jitter),
                block_size=spec.block_size,
                phase=phase,
            )
        elif kind == "structural":
            group = _structural_group(
                rng,
                session_id=f"d{group_index}",
                family="shared",
                start_s=now,
                num_requests=_jitter_int(topo_rng, spec.structural_group_requests, spec.topology_jitter, minimum=2),
                shared_blocks=spec.structural_shared_blocks,
                query_blocks=spec.structural_query_blocks,
                gap_s=_jitter(topo_rng, spec.structural_gap_s, spec.topology_jitter),
                block_size=spec.block_size,
                phase=phase,
            )
        else:
            group = [
                PrefixRequest(
                    arrival_s=now,
                    family="unique",
                    prompt=tuple(_tokens(rng, spec.singleton_blocks * spec.block_size)),
                    session_id=f"x{group_index}",
                    phase=phase,
                )
            ]
        requests.extend(group)
        now += group_gap_s
        if working_set_blocks(requests, spec.block_size) >= target_working_set_blocks:
            return sorted(requests, key=lambda r: r.arrival_s)
    raise ValueError(f"生成 {max_groups} 组后工作集仍不足 {target_working_set_blocks} 块，请调大 spec 的块数参数")
