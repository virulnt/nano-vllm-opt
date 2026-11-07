"""Mooncake: default (73-slot) and pressure (8-slot) GPU caches, with and without CPU."""

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from random import Random

from benchmark.replay import Request, parser, run
from quant.manifest import sha256_file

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


def make_plan(args, cfg):
    if sha256_file(args.trace) != cfg['trace_sha256']:
        raise ValueError('Mooncake trace fingerprint mismatch')
    trace = load_trace(args.trace)
    start = trace[0].arrival_s
    plan = [Request((r.arrival_s - start) * cfg['stretch'], synthesize_prompt(truncate(r, cfg['input_cap']), cfg['seed']), r.output_length)
            for r in trace if r.arrival_s - start < cfg['window_s']]
    return plan, cfg['input_cap'], 0.0, cfg['window_s'] * cfg['stretch'] + 300


def summarize(rows, counters, cfg):
    first = sorted(r['token_delivery_offsets_s'][0] - r['planned_arrival_s'] for r in rows
                   if r['planned_arrival_s'] >= cfg['warmup_s'] * cfg['stretch'])
    if not first:
        raise ValueError('empty TTFT measurement cohort')
    return {"ttft_p50_s": first[(len(first)-1)//2], "ttft_p95_s": first[((len(first)-1)*95)//100],
            "measured_requests": len(first), "observation": counters}


if __name__ == '__main__':
    cli = parser('prefix_cache')
    cli.add_argument('--trace', required=True, type=Path)
    run('prefix_cache', cli.parse_args(), make_plan, summarize, lambda cells: {c['arm']: {k: c[k] for k in ('ttft_p50_s', 'ttft_p95_s', 'kv_blocks', 'observation')}
                                                                for c in cells})
