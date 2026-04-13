"""W8A8 执行 profile、服务路由建议与无同步路径计数。"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Mapping

import torch
import triton
import triton.language as tl

from myvllm.quant.artifact import (
    QuantConfigError,
    check_exact_keys,
    check_integer,
    check_nonempty_string,
    load_json_object,
)

DISPATCH_PROFILE_VERSION = "0.1.0"
W8A8_KERNEL_VERSION = "triton-w8a8-v1"
DISABLED = "disabled"

_PROFILE_KEYS = {
    "schema_version",
    "profile_id",
    "gpu_name",
    "gpu_capability",
    "torch_version",
    "triton_version",
    "kernel_version",
    "confidence_quantiles",
    "generated_command",
    "projections",
}
_PROJECTION_KEYS = {
    "k",
    "n",
    "int8_min_m",
    "fused_min_m",
    "fusion_capable",
    "measurements",
}
_PROJECTION_ALIASES = {
    "qkv": "qkv",
    "qkv_proj": "qkv",
    "o_proj": "o_proj",
    "gate_up": "gate_up",
    "gate_up_proj": "gate_up",
    "down": "down",
    "down_proj": "down",
}
_WARNED_FALLBACKS: set[tuple[str, str]] = set()


@dataclass(frozen=True, slots=True)
class W8A8RuntimeSignature:
    """决定 profile 能否复用的运行时 ABI 签名。"""

    gpu_capability: tuple[int, int]
    torch_version: str
    triton_version: str
    kernel_version: str = W8A8_KERNEL_VERSION


@dataclass(frozen=True, slots=True)
class W8A8ProjectionProfile:
    """一个 projection shape 的路由与融合交叉点。"""

    k: int
    n: int
    int8_min_m: Mapping[str, int | None]
    fused_min_m: Mapping[str, int | None]
    fusion_capable: bool
    measurements: tuple[dict, ...]


@dataclass(frozen=True, slots=True)
class W8A8ExecutionProfile:
    """加载后只读的 W8A8 dispatch profile。"""

    profile_id: str
    gpu_name: str
    expected_runtime: W8A8RuntimeSignature
    confidence_quantiles: tuple[float, float]
    generated_command: tuple[str, ...]
    projections: Mapping[str, W8A8ProjectionProfile]
    runtime: W8A8RuntimeSignature | None = None
    input_dtype: str | None = None
    strict: bool = False

    @property
    def compatibility_reasons(self) -> tuple[str, ...]:
        if self.runtime is None:
            return ("runtime_unbound",)
        if self.input_dtype not in {"float16", "bfloat16"}:
            return ("input_dtype_unbound",)
        reasons = []
        for name in (
            "gpu_capability",
            "torch_version",
            "triton_version",
            "kernel_version",
        ):
            expected = getattr(self.expected_runtime, name)
            actual = getattr(self.runtime, name)
            if expected != actual:
                reasons.append(f"{name}:{expected!r}!={actual!r}")
        return tuple(reasons)

    @property
    def compatible(self) -> bool:
        return not self.compatibility_reasons


def current_runtime_signature(
    device: int | torch.device | None = None,
) -> W8A8RuntimeSignature:
    """读取当前 CUDA/PyTorch/Triton ABI；只在初始化或 benchmark 阶段调用。"""
    if not torch.cuda.is_available():
        capability = (0, 0)
    else:
        capability = tuple(torch.cuda.get_device_capability(device))
    return W8A8RuntimeSignature(
        gpu_capability=capability,
        torch_version=torch.__version__,
        triton_version=triton.__version__,
    )


def bind_runtime(
    profile: W8A8ExecutionProfile,
    runtime: W8A8RuntimeSignature,
    *,
    input_dtype: str,
    strict: bool | None = None,
) -> W8A8ExecutionProfile:
    """把只读 profile 绑定到一次运行；strict 不兼容时立即失败。"""
    bound = replace(
        profile,
        runtime=runtime,
        input_dtype=input_dtype,
        strict=profile.strict if strict is None else strict,
    )
    if bound.strict and not bound.compatible:
        raise RuntimeError(
            f"W8A8 dispatch profile {bound.profile_id} 与运行时不兼容: "
            + ", ".join(bound.compatibility_reasons)
        )
    if not bound.compatible:
        _fallback(
            bound,
            "profile_incompatible:" + ",".join(bound.compatibility_reasons),
        )
    return bound


def _threshold(value, source: str) -> int | None:
    if value == DISABLED:
        return None
    check_integer(source, value, QuantConfigError, minimum=1)
    return value


def _dtype_thresholds(value, source: str) -> dict[str, int | None]:
    if not isinstance(value, Mapping) or set(value) != {"float16", "bfloat16"}:
        raise QuantConfigError(f"{source} 必须同时包含 float16/bfloat16 两个阈值")
    return {
        dtype: _threshold(threshold, f"{source}.{dtype}")
        for dtype, threshold in value.items()
    }


def _load_projection(name: str, payload: Mapping) -> W8A8ProjectionProfile:
    source = f"dispatch profile.projections.{name}"
    check_exact_keys(payload, _PROJECTION_KEYS, QuantConfigError, source)
    check_integer(f"{source}.k", payload["k"], QuantConfigError, minimum=1)
    check_integer(f"{source}.n", payload["n"], QuantConfigError, minimum=1)
    if type(payload["fusion_capable"]) is not bool:
        raise QuantConfigError(f"{source}.fusion_capable 必须是 bool")
    measurements = payload["measurements"]
    if not isinstance(measurements, list) or not measurements:
        raise QuantConfigError(f"{source}.measurements 必须是非空数组")
    return W8A8ProjectionProfile(
        k=payload["k"],
        n=payload["n"],
        int8_min_m=_dtype_thresholds(payload["int8_min_m"], f"{source}.int8_min_m"),
        fused_min_m=_dtype_thresholds(payload["fused_min_m"], f"{source}.fused_min_m"),
        fusion_capable=payload["fusion_capable"],
        measurements=tuple(dict(row) for row in measurements),
    )


def execution_profile_from_json(payload: Mapping) -> W8A8ExecutionProfile:
    """严格解析 profile；未知字段和缺失阈值均拒绝。"""
    check_exact_keys(payload, _PROFILE_KEYS, QuantConfigError, "dispatch profile")
    if payload["schema_version"] != DISPATCH_PROFILE_VERSION:
        raise QuantConfigError(
            f"dispatch profile.schema_version 期望 {DISPATCH_PROFILE_VERSION!r}，"
            f"实际是 {payload['schema_version']!r}"
        )
    for name in (
        "profile_id",
        "gpu_name",
        "torch_version",
        "triton_version",
        "kernel_version",
    ):
        check_nonempty_string(
            f"dispatch profile.{name}", payload[name], QuantConfigError
        )
    capability = payload["gpu_capability"]
    if (
        not isinstance(capability, list)
        or len(capability) != 2
        or any(type(value) is not int or value < 0 for value in capability)
    ):
        raise QuantConfigError("dispatch profile.gpu_capability 必须是两个非负整数")
    quantiles = payload["confidence_quantiles"]
    if (
        not isinstance(quantiles, list)
        or len(quantiles) != 2
        or any(not isinstance(value, (int, float)) for value in quantiles)
        or not 0 <= quantiles[0] < quantiles[1] <= 1
    ):
        raise QuantConfigError(
            "dispatch profile.confidence_quantiles 必须满足 0<=low<high<=1"
        )
    command = payload["generated_command"]
    if not isinstance(command, list) or not command:
        raise QuantConfigError(
            "dispatch profile.generated_command 必须是非空字符串数组"
        )
    for index, value in enumerate(command):
        check_nonempty_string(
            f"dispatch profile.generated_command[{index}]", value, QuantConfigError
        )
    raw_projections = payload["projections"]
    if not isinstance(raw_projections, Mapping) or not raw_projections:
        raise QuantConfigError("dispatch profile.projections 必须是非空 object")
    unknown = sorted(set(raw_projections) - {"qkv", "o_proj", "gate_up", "down"})
    if unknown:
        raise QuantConfigError(
            f"dispatch profile.projections 出现未知 projection: {unknown}"
        )
    projections = {
        name: _load_projection(name, value)
        for name, value in raw_projections.items()
        if isinstance(value, Mapping)
    }
    if len(projections) != len(raw_projections):
        raise QuantConfigError("dispatch profile.projections 的值必须全部是 object")
    return W8A8ExecutionProfile(
        profile_id=payload["profile_id"],
        gpu_name=payload["gpu_name"],
        expected_runtime=W8A8RuntimeSignature(
            gpu_capability=tuple(capability),
            torch_version=payload["torch_version"],
            triton_version=payload["triton_version"],
            kernel_version=payload["kernel_version"],
        ),
        confidence_quantiles=tuple(float(value) for value in quantiles),
        generated_command=tuple(command),
        projections=projections,
    )


def load_w8a8_execution_profile(path: str | Path) -> W8A8ExecutionProfile:
    return execution_profile_from_json(load_json_object(path, QuantConfigError))


def _projection_name(module_name: str) -> str | None:
    leaf = module_name.rsplit(".", 1)[-1]
    return _PROJECTION_ALIASES.get(leaf)


def _fallback(profile: W8A8ExecutionProfile, reason: str) -> Literal["unfused"]:
    if profile.strict:
        raise RuntimeError(
            f"W8A8 dispatch profile {profile.profile_id} 无法选择执行路径: {reason}"
        )
    key = (profile.profile_id, reason)
    if key not in _WARNED_FALLBACKS:
        _WARNED_FALLBACKS.add(key)
        warnings.warn(
            "W8A8_DISPATCH "
            + json.dumps(
                {
                    "event": "w8a8_dispatch_fallback",
                    "profile_id": profile.profile_id,
                    "reason": reason,
                    "selected": "unfused",
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            RuntimeWarning,
            stacklevel=3,
        )
    return "unfused"


def select_w8a8_execution(
    m: int,
    module_name: str,
    producer_fused: bool,
    profile: W8A8ExecutionProfile,
) -> Literal["unfused", "fused"]:
    """选择同一份 INT8 权重上的融合/未融合路径，绝不回退反量化 FP。"""
    if type(m) is not int or m < 1:
        raise ValueError(f"m 必须是正整数，实际是 {m!r}")
    if not profile.compatible:
        return _fallback(
            profile, "profile_incompatible:" + ",".join(profile.compatibility_reasons)
        )
    projection_name = _projection_name(module_name)
    if projection_name is None or projection_name not in profile.projections:
        return _fallback(profile, f"projection_missing:{module_name}")
    projection = profile.projections[projection_name]
    if not producer_fused:
        return "unfused"
    fused_min_m = projection.fused_min_m[profile.input_dtype]
    if not projection.fusion_capable or fused_min_m is None:
        return _fallback(profile, f"fusion_unavailable:{projection_name}")
    return "fused" if m >= fused_min_m else "unfused"


def is_w8a8_route_recommended(
    m: int, module_name: str, profile: W8A8ExecutionProfile
) -> bool:
    """供 Stage 5 服务入口使用；False 表示应路由到另一类 worker。"""
    if type(m) is not int or m < 1:
        raise ValueError(f"m 必须是正整数，实际是 {m!r}")
    if not profile.compatible:
        _fallback(
            profile, "profile_incompatible:" + ",".join(profile.compatibility_reasons)
        )
        return False
    projection_name = _projection_name(module_name)
    projection = profile.projections.get(projection_name or "")
    if projection is None:
        _fallback(profile, f"projection_missing:{module_name}")
        return False
    int8_min_m = projection.int8_min_m[profile.input_dtype]
    return int8_min_m is not None and m >= int8_min_m


@triton.jit
def _record_w8a8_path_kernel(metrics_ptr, path: tl.constexpr, rows: tl.constexpr):
    tl.atomic_add(metrics_ptr + path * 2, 1)
    tl.atomic_add(metrics_ptr + path * 2 + 1, rows)


def record_w8a8_path(metrics: torch.Tensor | None, *, fused: bool, rows: int) -> None:
    """单设备 kernel 累计 calls/rows；不读取 device，也不创建临时张量。"""
    if metrics is None:
        return
    _record_w8a8_path_kernel[(1,)](metrics, path=int(fused), rows=rows)


def new_w8a8_path_metrics(device: torch.device | str | int) -> torch.Tensor:
    """布局为 [unfused/fused, calls/rows] 的预分配 int64 device tensor。"""
    return torch.zeros((2, 2), dtype=torch.int64, device=device)


def read_w8a8_path_metrics(metrics: torch.Tensor) -> dict[str, dict[str, int]]:
    """仅在 benchmark/诊断结束时同步读取。"""
    values = metrics.cpu().tolist()
    return {
        "unfused": {"calls": values[0][0], "token_rows": values[0][1]},
        "fused": {"calls": values[1][0], "token_rows": values[1][1]},
    }
