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
    flush_l2_bytes: int = 0,
) -> TimingStats:
    """使用每样本一对 CUDA Event 测量一次 operation 的耗时。

    Args:
        operation: 被测调用，必须只在当前 CUDA stream 上排队，不得自行同步。
        warmup: 计时前的预热次数。
        repeats: 计时样本数。
        flush_l2_bytes: 大于 0 时，在每个样本的 start event 之前写一遍该大小的
            缓冲区，把上一轮留在 L2 的权重挤出去。decode 的真实状态是权重逐层
            流过、L2 留不住上一层，热 L2 口径会测出超过 DRAM 峰值的表观带宽。
            刷写排在 start event 之前，不进入计时窗口；它会留下脏行触发写回，
            因此冷口径的绝对值偏保守，跨 backend 的比值才是稳健量。

    Returns:
        `repeats` 个样本的中位数与 P90 统计。

    Raises:
        ValueError: warmup/repeats/flush_l2_bytes 不满足取值约束。
    """
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if (
        isinstance(flush_l2_bytes, bool)
        or not isinstance(flush_l2_bytes, int)
        or flush_l2_bytes < 0
    ):
        raise ValueError("flush_l2_bytes must be a non-negative integer")

    flush_buffer = (
        torch.empty(flush_l2_bytes, dtype=torch.int8, device="cuda")
        if flush_l2_bytes > 0
        else None
    )

    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()

    event_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    for _ in range(repeats):
        # 刷写与被测 kernel 交替排队，但同一 stream 上顺序执行，事件窗口不含刷写。
        if flush_buffer is not None:
            flush_buffer.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        event_pairs.append((start, end))

    torch.cuda.synchronize()
    samples_us = tuple(start.elapsed_time(end) * 1_000.0 for start, end in event_pairs)
    return summarize_samples_us(samples_us)
