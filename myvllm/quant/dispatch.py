"""W8A8 执行 profile：运行时 ABI 兼容性判定与无同步路径计数。

profile 只做两件事：

* 把离线记录的运行时 ABI 签名（GPU capability / torch / triton / kernel 版本）与当前
  进程比对，决定 producer fusion 能否启用——不兼容则整体禁用并结构化告警；
* 给 CUDA graph 提供一个稳定的 `profile_id` 作为签名组件，禁止跨配置复用旧图。

它**不**编码任何"按 token 数 m 选融合/未融合"的逐层路由。decode 恒为带宽受限、
prefill 恒为大 M，两侧都恒走融合，逐 M 交叉点在本引擎里没有可利用的意义；早期版本
测量并存过这些交叉点，但运行期从未消费，已随本次瘦身移除。
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import triton
import triton.language as tl

from myvllm.quant.artifact import (
    QuantConfigError,
    check_exact_keys,
    check_nonempty_string,
    load_json_object,
)

DISPATCH_PROFILE_VERSION = "0.2.0"
W8A8_KERNEL_VERSION = "triton-w8a8-v1"

_PROFILE_KEYS = {
    "schema_version",
    "profile_id",
    "gpu_name",
    "gpu_capability",
    "torch_version",
    "triton_version",
    "kernel_version",
    "generated_command",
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
class W8A8ExecutionProfile:
    """加载后只读的 W8A8 dispatch profile：一份 ABI 兼容性契约 + 稳定标识。"""

    profile_id: str
    gpu_name: str
    expected_runtime: W8A8RuntimeSignature
    generated_command: tuple[str, ...]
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


def _fallback(profile: W8A8ExecutionProfile, reason: str) -> None:
    """非严格模式下 ABI 不兼容时禁用融合并结构化告警（同一原因只告警一次）。"""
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
                    "producer_fusion": "disabled",
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            RuntimeWarning,
            stacklevel=3,
        )


def execution_profile_from_json(payload) -> W8A8ExecutionProfile:
    """严格解析 slim profile；未知字段与类型错误均拒绝。"""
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
    command = payload["generated_command"]
    if not isinstance(command, list) or not command:
        raise QuantConfigError(
            "dispatch profile.generated_command 必须是非空字符串数组"
        )
    for index, value in enumerate(command):
        check_nonempty_string(
            f"dispatch profile.generated_command[{index}]", value, QuantConfigError
        )
    return W8A8ExecutionProfile(
        profile_id=payload["profile_id"],
        gpu_name=payload["gpu_name"],
        expected_runtime=W8A8RuntimeSignature(
            gpu_capability=tuple(capability),
            torch_version=payload["torch_version"],
            triton_version=payload["triton_version"],
            kernel_version=payload["kernel_version"],
        ),
        generated_command=tuple(command),
    )


def load_w8a8_execution_profile(path: str | Path) -> W8A8ExecutionProfile:
    """加载只决定 kernel 路由、不改变权重格式的 W8A8 execution profile。"""
    return execution_profile_from_json(load_json_object(path, QuantConfigError))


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
