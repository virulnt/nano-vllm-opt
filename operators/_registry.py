"""算子族后端注册表：后端槽位、角色与惰性导入的单一事实源。

`operators/` 下每个算子族在自己的 `__init__.py` 里导出一个 `SPEC`，声明它有哪些后端、
每个后端暴露哪些入口、各入口在项目里承担什么角色，以及哪些槽位没有实现、为什么没有。
这份声明取代了原先分散在 `_SUBMODULES` frozenset、模块 docstring 的散文能力矩阵与
README 表格三处的支持面描述——那三处可以各说各话且无人检查。

散文能力矩阵**保留**：它承载 schema 装不下的契约（张量布局、转置约定、数学恒等式）。
本模块只收敛"有哪些后端、谁是生产路径"这一层。

门禁在 `tests/kernels/test_operator_registry.py`。
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Literal

__all__ = [
    "BACKEND_SLOTS",
    "OPERATOR_PACKAGES",
    "Role",
    "Entry",
    "OperatorSpec",
    "lazy_submodule_getattr",
    "iter_operators",
]

# 槽位按**实现手段**划分，不按性能层级或成熟度。厂商已编译 kernel
# （`torch._scaled_mm` 及其底层 cuBLASLt）归入 "pytorch"：它们的调用面就是 PyTorch
# 算子，不单开槽位。代价是一个 pytorch/ 目录里可能同时有数值 oracle 与生产候选——
# 这正是 role 挂到导出入口而非目录的原因（见 `Entry`）。
BACKEND_SLOTS: tuple[str, ...] = ("pytorch", "triton", "cuda", "cutlass", "cute")

# 算子族包名写死而不是扫目录：门禁需要"声明的集合"与"磁盘的集合"是两个独立来源，
# 才能互相校验。扫目录会让两边同源，校验退化成恒真。
OPERATOR_PACKAGES: tuple[str, ...] = (
    "fused_quant",
    "gemm",
    "kv_cache",
    "mini_flash_attention",
    "quant_fp8",
    "w4a16",
)

Role = Literal["oracle", "production", "study", "eval"]


@dataclass(frozen=True)
class Entry:
    """一个后端导出入口在项目里的角色与边界。

    Attributes:
        role: ``oracle`` 是对拍参考，自身不进生产路径；``production`` 表示 `myvllm/`
            会调用到，或经 `Config` 字段选路可达；``study`` 是平级对照实现，只证明
            正确性与测速，不接引擎；``eval`` 是评测与实验专用。
        note: 一句话写清适用边界或硬约束，不写实现细节。
    """

    role: Role
    note: str


@dataclass(frozen=True)
class OperatorSpec:
    """一个算子族的后端声明。

    Attributes:
        backends: backend 名 -> (入口名 -> `Entry`)。键必须是 `BACKEND_SLOTS` 之一，
            且磁盘上有同名子包。入口**不要求穷举** ``__all__``——现有导出面里混着
            构建助手（``load_extension``、``cutlass_include_dir``）与调参元数据
            （``KERNEL_LADDER``、``M_BUCKET_CAP``），强制穷举会把注册表退化成
            ``__all__`` 的复写，没有信息增量。
        unsupported: backend 名 -> 未实现或不可达的理由。理由本身是交付物：它要能
            区分"没做"与"这张卡上做不了"（例如 W4A16 的 ``cutlass`` 槽是后者，
            CUTLASS 的 int4 混合输入主循环只有 Sm90/Sm100）。
    """

    backends: dict[str, dict[str, Entry]]
    unsupported: dict[str, str]

    @property
    def declared(self) -> frozenset[str]:
        """声明覆盖的全部槽位，含已实现与显式未实现两类。"""
        return frozenset(self.backends) | frozenset(self.unsupported)


def lazy_submodule_getattr(
    package: str, spec: OperatorSpec
) -> Callable[[str], ModuleType]:
    """按 PEP 562 生成算子族的模块级 ``__getattr__``。

    惰性导入不是风格选择：CPU-only 环境下 ``import operators.gemm`` 不应触发 Triton
    编译或 CUDA extension 构建，`tests/` 的 CPU 快回归与 CI 的三道闸门依赖这一点。

    Args:
        package: 调用方模块的 ``__name__``。
        spec: 该算子族的声明；只有 ``spec.backends`` 里的名字可被导入——
            ``unsupported`` 里的槽位取属性时照常抛 `AttributeError`，不静默返回占位。

    Returns:
        可直接赋给模块级 ``__getattr__`` 的函数。
    """

    def __getattr__(name: str) -> ModuleType:
        if name in spec.backends:
            return importlib.import_module(f"{package}.{name}")
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    return __getattr__


def iter_operators() -> dict[str, OperatorSpec]:
    """收集全部算子族的声明。

    只 import 算子族包本身，不触碰后端子包，因此在无 GPU、无 Triton 的环境下同样可调用。

    Returns:
        算子族名 -> 其 ``SPEC``，键顺序同 `OPERATOR_PACKAGES`。

    Raises:
        AttributeError: 某个算子族包没有导出 ``SPEC``。
    """
    specs: dict[str, OperatorSpec] = {}
    for name in OPERATOR_PACKAGES:
        module = importlib.import_module(f"operators.{name}")
        specs[name] = module.SPEC
    return specs
