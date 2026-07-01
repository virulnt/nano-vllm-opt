"""共享的 CUDA Event 计时与样本统计契约。"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TimingStats:
    """一次 benchmark 的原始样本与稳健汇总。"""

    samples_us: tuple[float, ...]
    median_us: float
    p90_us: float



def summarize_samples_us(samples_us: Sequence[float]) -> TimingStats:
    """校验微秒样本并按最近秩口径计算 P90。"""
    try:
        samples = tuple(float(sample) for sample in samples_us)
    except (TypeError, ValueError) as exc:
        raise ValueError("samples_us must contain numeric values") from exc
    if not samples:
        raise ValueError("samples_us must not be empty")
    if any(not math.isfinite(sample) or sample < 0.0 for sample in samples):
        raise ValueError("samples_us must contain finite non-negative values")

    ordered = sorted(samples)
    p90_rank = max(1, math.ceil(0.9 * len(ordered)))
    return TimingStats(
        samples_us=samples,
        median_us=float(statistics.median(ordered)),
        p90_us=ordered[p90_rank - 1],
    )


def measure_cuda_us(
    operation: Callable[[], None],
    *,
    warmup: int,
    repeats: int,
) -> TimingStats:
    """使用每样本一对 CUDA Event 测量一次 operation 的耗时。"""
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")

    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()

    event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        event_pairs.append((start, end))

    torch.cuda.synchronize()
    samples_us = tuple(start.elapsed_time(end) * 1_000.0 for start, end in event_pairs)
    return summarize_samples_us(samples_us)
