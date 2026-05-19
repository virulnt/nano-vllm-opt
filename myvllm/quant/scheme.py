"""W8A8 量化方案的纯语义层：``QuantScheme`` 数据类与执行方案匹配器。

只回答"这份 ``config_groups`` 语义对应哪个已支持的执行方案"，不涉及张量、kernel 或任何
具体后端实现——那些是 ``backend.py`` 与 ``operators/`` 的职责。**不得 import 任何
``operators`` 下的符号**，这是保证"方案匹配"与"后端执行"两层正交、可独立单测的边界
（见 ``.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md`` §3 §7）。

设计前提：``format``（``int-quantized`` / ``float-quantized``）只描述产物**怎么编码**，
量化语义完全由 ``config_groups`` 决定；两者正交，不允许按 ``format`` 反推方案。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch


class UnsupportedQuantScheme(ValueError):
    """QuantScheme 没有命中任何已支持的执行方案。

    调用方（当前只有 ``myvllm.quant.compressed_tensors``）负责转成各自的错误类型
    并附加产物侧上下文；这里只表达"语义层面不认识这个组合"。
    """


@dataclass(frozen=True, slots=True)
class OperandScheme:
    """权重或激活各一份的量化语义，字段直接对应 compressed-tensors ``config_groups``。"""

    num_bits: int
    dtype: str  # "int8" | "fp8_e4m3"
    strategy: str  # "channel" | "token" | "block" | "group" | ...
    symmetric: bool
    dynamic: bool
    block_structure: str | None = None
    group_size: int | None = None


@dataclass(frozen=True, slots=True)
class QuantScheme:
    """一份产物 ``config_groups`` 解析出的权重/激活量化语义。"""

    weights: OperandScheme
    activations: OperandScheme


class ExecutionPlan(Enum):
    """QuantScheme 命中的执行方案；一一对应 spec §3 匹配表的一行。"""

    W8A8_INT8 = "w8a8_int8"
    W8A8_FP8 = "w8a8_fp8"


# safetensors 头部 dtype 记号，供 compressed_tensors.py 校验权重张量的物理存储。
TENSOR_DTYPE_TAG: dict[ExecutionPlan, str] = {
    ExecutionPlan.W8A8_INT8: "I8",
    ExecutionPlan.W8A8_FP8: "F8_E4M3",
}
# 运行时 ABI dtype，供 linear.py 分配参数存储；与上表一一对应。
TORCH_WEIGHT_DTYPE: dict[ExecutionPlan, torch.dtype] = {
    ExecutionPlan.W8A8_INT8: torch.int8,
    ExecutionPlan.W8A8_FP8: torch.float8_e4m3fn,
}
# config.json 顶层 `quantization_config.format` 字符串到执行方案的映射。`format`
# 只描述存储契约（spec §3），这里只用它做一次廉价的产物类型判路（Config 在决定要不要
# 调用较重的 inspect_quant_artifact 之前用得上）；真正的语义权威校验仍是
# compressed_tensors.py 里基于 config_groups 的 QuantScheme 匹配。
FORMAT_TO_EXECUTION_PLAN: dict[str, ExecutionPlan] = {
    "int-quantized": ExecutionPlan.W8A8_INT8,
    "float-quantized": ExecutionPlan.W8A8_FP8,
}

# compressed-tensors 的 (num_bits, type) 组合到内部 dtype 记号的映射。只收录本项目
# 已支持的两种；其余组合（如 fp8 num_bits!=8、int4）不在 W8A8 语义范围内，显式拒绝。
_RAW_DTYPE_TO_INTERNAL: dict[tuple[int, str], str] = {
    (8, "int"): "int8",
    (8, "float"): "fp8_e4m3",
}


def operand_scheme_from_raw(raw: dict) -> OperandScheme:
    """把 config_groups.{weights|input_activations} 的原始 dict 解析成 OperandScheme。

    只做字段存在性/类型的最小校验；具体取值是否构成受支持方案交给
    ``match_execution_plan`` 判断，两件事不在同一层重复。
    """
    num_bits = raw.get("num_bits")
    type_ = raw.get("type")
    if not isinstance(num_bits, int) or not isinstance(type_, str):
        raise UnsupportedQuantScheme(
            f"num_bits/type 字段缺失或类型错误：num_bits={num_bits!r} type={type_!r}"
        )
    dtype = _RAW_DTYPE_TO_INTERNAL.get((num_bits, type_))
    if dtype is None:
        raise UnsupportedQuantScheme(
            f"不支持的 num_bits/type 组合：num_bits={num_bits!r} type={type_!r}"
        )
    strategy = raw.get("strategy")
    symmetric = raw.get("symmetric")
    dynamic = raw.get("dynamic")
    if not isinstance(strategy, str) or not isinstance(symmetric, bool) or not isinstance(dynamic, bool):
        raise UnsupportedQuantScheme(
            f"strategy/symmetric/dynamic 字段缺失或类型错误：strategy={strategy!r} "
            f"symmetric={symmetric!r} dynamic={dynamic!r}"
        )
    return OperandScheme(
        num_bits=num_bits,
        dtype=dtype,
        strategy=strategy,
        symmetric=symmetric,
        dynamic=dynamic,
        block_structure=raw.get("block_structure"),
        group_size=raw.get("group_size"),
    )


def _matches(operand: OperandScheme, *, dtype: str, strategy: str, dynamic: bool) -> bool:
    return (
        operand.dtype == dtype
        and operand.strategy == strategy
        and operand.dynamic == dynamic
        and operand.symmetric is True
    )


def match_execution_plan(scheme: QuantScheme) -> ExecutionPlan:
    """把 QuantScheme 判定为已支持的执行方案；未命中一律显式报错，不回退。

    对应 spec §3 匹配表：

        int8/channel/静态   x  int8/token/动态   -> W8A8_INT8
        fp8_e4m3/channel/静态 x fp8_e4m3/token/动态 -> W8A8_FP8
        fp8_e4m3/block      x  fp8_e4m3/group      -> 显式拒绝（FP8_BLOCK 非本阶段目标）
    """
    weights, activations = scheme.weights, scheme.activations
    if _matches(weights, dtype="int8", strategy="channel", dynamic=False) and _matches(
        activations, dtype="int8", strategy="token", dynamic=True
    ):
        return ExecutionPlan.W8A8_INT8
    if _matches(weights, dtype="fp8_e4m3", strategy="channel", dynamic=False) and _matches(
        activations, dtype="fp8_e4m3", strategy="token", dynamic=True
    ):
        return ExecutionPlan.W8A8_FP8
    if weights.dtype == "fp8_e4m3" and weights.strategy == "block":
        raise UnsupportedQuantScheme(
            "FP8_BLOCK（权重块粒度 + 激活 group 粒度）是本阶段显式非目标"
            "（见 spec §1 非目标），不接受、不回退到其他方案"
        )
    raise UnsupportedQuantScheme(
        f"QuantScheme 未命中任何已支持执行方案：weights={weights!r} activations={activations!r}"
    )
