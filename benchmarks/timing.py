"""共享的 CUDA Event 计时与样本统计契约。"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class TimingStats:
    """一次 benchmark 的原始样本与稳健汇总。"""

    samples_us: tuple[float, ...]
    median_us: float
    p90_us: float


ATTRIBUTION_FAMILIES = (
    "embedding",
    "projection",
    "qk_norm_rope",
    "attention",
    "residual_rmsnorm",
    "swiglu",
    "kv_store",
    "lm_head",
    "sampling",
)


@dataclass(frozen=True)
class AttributionRow:
    """一条可落盘的 operator-family 归因结果。"""

    schema_version: int
    case_id: str
    phase: Literal["prefill", "decode"]
    workload_path: str
    execution_mode: Literal["eager", "cuda_graph"]
    baseline_label: str
    family: str
    subfamily: str | None
    layer_count: int
    dispatch_count: int
    shape_signature: dict[str, int | str]
    input_dtype: str
    weight_dtype: str
    kv_dtype: str
    backend: str
    warmup: int
    repeats: int
    samples_us: tuple[float, ...]
    median_us: float | None
    p90_us: float | None
    share: float | None
    attributed_total_us: float | None
    status: Literal["ok", "failed", "not_covered"]
    error: str | None

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("schema_version must be 1")
        for field_name in (
            "case_id",
            "workload_path",
            "baseline_label",
            "input_dtype",
            "weight_dtype",
            "kv_dtype",
            "backend",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.phase not in {"prefill", "decode"}:
            raise ValueError("phase must be prefill or decode")
        if self.execution_mode not in {"eager", "cuda_graph"}:
            raise ValueError("execution_mode must be eager or cuda_graph")
        if self.family not in ATTRIBUTION_FAMILIES:
            raise ValueError(f"family must be one of {ATTRIBUTION_FAMILIES}")
        if self.subfamily is not None and (
            not isinstance(self.subfamily, str) or not self.subfamily.strip()
        ):
            raise ValueError("subfamily must be None or a non-empty string")
        _validate_non_negative_int("layer_count", self.layer_count)
        _validate_non_negative_int("dispatch_count", self.dispatch_count)
        if not isinstance(self.shape_signature, dict):
            raise ValueError("shape_signature must be an object")
        if any(
            not isinstance(key, str)
            or not key
            or isinstance(value, bool)
            or not isinstance(value, (int, str))
            for key, value in self.shape_signature.items()
        ):
            raise ValueError("shape_signature must map strings to int or str values")
        _validate_non_negative_int("warmup", self.warmup)
        if isinstance(self.repeats, bool) or not isinstance(self.repeats, int) or self.repeats <= 0:
            raise ValueError("repeats must be a positive integer")
        if self.status not in {"ok", "failed", "not_covered"}:
            raise ValueError("status must be ok, failed, or not_covered")
        _validate_optional_fraction("share", self.share)
        _validate_optional_timing("attributed_total_us", self.attributed_total_us)

        if self.status == "ok":
            stats = summarize_samples_us(self.samples_us)
            if len(stats.samples_us) != self.repeats:
                raise ValueError("samples_us length must equal repeats for ok rows")
            _validate_optional_timing("median_us", self.median_us, required=True)
            _validate_optional_timing("p90_us", self.p90_us, required=True)
            if self.error is not None:
                raise ValueError("error must be None for ok rows")
        elif self.status == "failed":
            if not isinstance(self.error, str) or not self.error.strip():
                raise ValueError("error must be a non-empty string for failed rows")
            self._validate_optional_samples()
        else:
            if self.samples_us:
                raise ValueError("samples_us must be empty for not_covered rows")
            if self.median_us is not None or self.p90_us is not None:
                raise ValueError("median_us and p90_us must be None for not_covered rows")

    def _validate_optional_samples(self) -> None:
        if self.samples_us:
            summarize_samples_us(self.samples_us)
            _validate_optional_timing("median_us", self.median_us, required=True)
            _validate_optional_timing("p90_us", self.p90_us, required=True)
        elif self.median_us is not None or self.p90_us is not None:
            raise ValueError("median_us and p90_us require samples_us")


def _validate_non_negative_int(field_name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")


def _validate_optional_timing(
    field_name: str,
    value: float | None,
    *,
    required: bool = False,
) -> None:
    if value is None:
        if required:
            raise ValueError(f"{field_name} is required")
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative")


def _validate_optional_fraction(field_name: str, value: float | None) -> None:
    _validate_optional_timing(field_name, value)
    if value is not None and value > 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1")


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
