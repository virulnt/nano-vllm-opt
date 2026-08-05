"""Mooncake FAST'25 Tool&Agent trace 的单卡缩比回放适配。

trace 每行只有到达时刻、输入/输出长度与 512-token 粒度的链式前缀哈希
（https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release），不含文本。这里把它
变成引擎可跑的 prompt 与到达表，并给出两种「无限缓存」复用上限：

- **trace oracle**：512 粒度、只看 hash_ids，用于和论文 Table 2 的 Cache Ratio 同口径对照；
- **engine oracle**：合成后按引擎 16-token 块规则计算，是实测捕获率的分母。

两者都假定更早到达的请求内容已经可用，不建模前序 prefill 是否已完成，因此只是结构上限，
不是 TTFT 下界。

缩比规则（冻结在 README benchmark 配置中，不按实测结果挑选）：取 trace 开头固定时长的窗口；
输入超过上限的请求在 512 边界截断（截断会抬高复用比例，统计随结果一起报告）；输出长度
保持原值；到达时刻整体乘以拉伸系数以适配单卡吞吐。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from random import Random

MOONCAKE_BLOCK_TOKENS = 512
# 合成算法版本进数据指纹：改动映射方式等于换了一份 workload。
SYNTH_ALGORITHM = "mooncake-hash-synth-v1"
# 每个 hash_id 独立抽 512 个 token；取值域够大，不同 hash 撞出相同 16-token 块的概率可忽略，
# 从而复用关系只由 trace 的 hash 链决定。
_TOKEN_LOW = 1000
_TOKEN_HIGH = 150_000


@dataclass(frozen=True, slots=True)
class TraceRequest:
    arrival_s: float
    input_length: int
    output_length: int
    hash_ids: tuple[int, ...]


def load_trace(path: Path | str) -> list[TraceRequest]:
    """读取 Mooncake JSONL trace；hash 块数必须等于 ceil(input_length / 512)。

    Raises:
        ValueError: 时间戳乱序或 hash 块数与输入长度不符。
    """
    requests: list[TraceRequest] = []
    with open(path) as fh:
        for line_no, line in enumerate(fh, 1):
            row = json.loads(line)
            length = int(row["input_length"])
            hashes = tuple(int(h) for h in row["hash_ids"])
            if len(hashes) != -(-length // MOONCAKE_BLOCK_TOKENS):
                raise ValueError(f"第 {line_no} 行 hash 块数 {len(hashes)} 与 input_length={length} 不符")
            requests.append(TraceRequest(row["timestamp"] / 1000.0, length, int(row["output_length"]), hashes))
    if any(b.arrival_s < a.arrival_s for a, b in pairwise(requests)):
        raise ValueError("trace 时间戳必须非递减")
    return requests


def truncate(request: TraceRequest, input_cap: int) -> TraceRequest:
    """在 512 边界截断输入；hash 链随之截短，输出长度不变。"""
    if input_cap % MOONCAKE_BLOCK_TOKENS:
        raise ValueError(f"input_cap={input_cap} 必须是 {MOONCAKE_BLOCK_TOKENS} 的整数倍")
    length = min(request.input_length, input_cap)
    return TraceRequest(
        request.arrival_s, length, request.output_length,
        request.hash_ids[: -(-length // MOONCAKE_BLOCK_TOKENS)],
    )


def trace_oracle_ratio(requests: Sequence[TraceRequest]) -> float:
    """512 粒度的无限缓存复用比例：Σ可复用 token / Σ输入 token。

    最后一个 hash 块不计入复用（它可能不满、且是本请求独有的尾部），与引擎不复用尾块一致。
    """
    seen: set[int] = set()
    reusable = total = 0
    for request in requests:
        hit = 0
        for h in request.hash_ids[:-1]:
            if h not in seen:
                break
            hit += 1
        reusable += hit * MOONCAKE_BLOCK_TOKENS
        total += request.input_length
        seen.update(request.hash_ids)
    return reusable / total if total else 0.0


def arrival_burst_stats(requests: Sequence[TraceRequest]) -> dict[str, float | int]:
    """同一时间戳的请求数分布。

    Tool&Agent trace 的时间戳按固定间隔量化，同一时刻成批到达；拉伸系数只放大批间空闲，
    不改变批内并发，因此尾延迟主要由批大小决定。这组统计让表格如实交代这一点。
    """
    sizes: dict[float, int] = {}
    for request in requests:
        sizes[request.arrival_s] = sizes.get(request.arrival_s, 0) + 1
    instants = sorted(sizes)
    gaps = [b - a for a, b in pairwise(instants)]
    return {
        "arrival_instants": len(instants),
        "max_requests_per_instant": max(sizes.values(), default=0),
        "mean_requests_per_instant": len(requests) / len(instants) if instants else 0.0,
        "min_instant_gap_s": min(gaps, default=0.0),
        "max_instant_gap_s": max(gaps, default=0.0),
    }


def select_window(requests: Sequence[TraceRequest], *, window_s: float, input_cap: int,
                  start_s: float = 0.0
                  ) -> tuple[list[TraceRequest], dict[str, float | int]]:
    """取 trace 相对起点 ``[start_s, start_s + window_s)`` 的窗口并截断，返回请求与截断偏差统计。

    ``start_s`` 相对第一条请求的到达时刻；分窗口实验用它选取后续窗口而不改变请求内容。
    """
    if start_s < 0:
        raise ValueError(f"start_s={start_s} 不能为负")
    t0 = requests[0].arrival_s
    window = [r for r in requests
              if start_s <= r.arrival_s - t0 < start_s + window_s]
    cut = [truncate(r, input_cap) for r in window]
    raw_tokens = sum(r.input_length for r in window)
    stats = {
        "requests": len(window),
        "window_start_s": start_s,
        "truncated_requests": sum(r.input_length > input_cap for r in window),
        "removed_input_fraction": 1 - sum(r.input_length for r in cut) / raw_tokens if raw_tokens else 0.0,
        "trace_oracle_before_truncation": trace_oracle_ratio(window),
        "trace_oracle_after_truncation": trace_oracle_ratio(cut),
        "output_tokens": sum(r.output_length for r in cut),
        "max_output_length": max((r.output_length for r in cut), default=0),
    }
    return cut, stats


def _hash_block_tokens(seed: int, hash_id: int) -> list[int]:
    # 字符串 seed 走 sha512 派生，跨进程与 PYTHONHASHSEED 稳定。
    rng = Random(f"{SYNTH_ALGORITHM}:{seed}:{hash_id}")
    return [rng.randrange(_TOKEN_LOW, _TOKEN_HIGH) for _ in range(MOONCAKE_BLOCK_TOKENS)]


def synthesize_prompt(request: TraceRequest, seed: int) -> list[int]:
    """相同 hash_id 映射到相同 512 个 token；不满的尾块取该 hash 内容的前缀。"""
    tokens: list[int] = []
    for h in request.hash_ids:
        tokens.extend(_hash_block_tokens(seed, h))
    return tokens[: request.input_length]


def engine_oracle_tokens(prompts: Sequence[Sequence[int]], block_size: int) -> list[int]:
    """按引擎前缀缓存规则计算每条请求的无限缓存可复用 token 数。

    与 `BlockManager.allocation_plan` 对齐：查找只覆盖前 ``ceil(L/bs) - 1`` 个块（尾块可能继续
    追加，恒不复用）；注册覆盖全部 ``floor(L/bs)`` 个满块。注意 `prefix_trace.oracle_reuse_tokens`
    假定 prompt 恒为块整数倍，对任意长度会少算一个块，不能复用在这里。
    """
    # 延迟导入：summary 只读落盘结果、约定不拉起 torch，而 BlockManager 所在模块会导入它。
    from myvllm.engine.kv.block_manager import BlockManager

    registered: set[int] = set()
    result: list[int] = []
    for prompt in prompts:
        num_blocks = -(-len(prompt) // block_size)
        hashes: list[int] = []
        h = -1
        for i in range(len(prompt) // block_size):
            h = BlockManager.compute_hash(list(prompt[i * block_size : (i + 1) * block_size]), h)
            hashes.append(h)
        hit = 0
        for h in hashes[: num_blocks - 1]:
            if h not in registered:
                break
            hit += 1
        result.append(hit * block_size)
        registered.update(hashes)
    return result
