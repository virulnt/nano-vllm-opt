"""W4A16 分组权重 GEMM operator family。

INT4-packed 权重 × FP16/BF16 激活的线性层核心：kernel 内联解包 + 分组反量化 +
matmul，不产生完整的稠密权重副本。

共同契约（各 backend 必须一致，来自迁移 spec §2.2）：

* ``qweight``：``int32[K // 8, N]``，沿 K（输入维）每 8 个 int4 按**低位优先**打包进
  一个 int32；零点固定为 8（GPTQ 原生 layout 的约定，见 `myvllm/quant/rtn.py`）。
* ``scales``：``[K // group_size, N]``，dtype 跟随激活 FP16/BF16。
* 权重布局固定，任何 backend 都不得要求调用方额外转置、重排或预先反量化。
* 输出 dtype 跟随激活 dtype。

Marlin（HF Kernel Hub 预编译 kernel 的 wrapper）已整体删除，不属于本 family 的搬迁
范围——`cuda/` 是项目自己的实现，不是包一层外部 kernel。``cutlass/`` 未新增：本仓库
锁定的 CUTLASS 版本（见 `third_party/cutlass`）的 int4 mixed-input（int4 权重 ×
fp16/bf16 激活）GEMM 主循环只有 `Sm90`/`Sm100`（Hopper/Blackwell）两条，没有覆盖本机
sm_89（Ada）的 Ampere 混合精度路线；按 spec §10/§11 第 4 项的停止条件，不退化成
"先反量化成 dense 权重再走标准 GEMM"冒充 CUTLASS 实现。

惰性导入子模块（PEP 562），理由同 `operators.gemm`：CPU-only 环境下
``import operators.w4a16`` 不应触发 Triton 编译或 CUDA extension 构建。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from operators._registry import Entry, OperatorSpec, lazy_submodule_getattr

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

SPEC = OperatorSpec(
    backends={
        "pytorch": {
            "w4a16_gemm_reference": Entry("oracle", "显式解包 + 分组反量化参考"),
        },
        "triton": {
            "w4a16_gemm": Entry("production", "myvllm/layers/linear.py 硬导入，断言 tp=1"),
        },
        "cuda": {
            "w4a16_gemm": Entry("study", "项目自己的实现，不是外部 kernel 包装；不接引擎"),
        },
    },
    unsupported={
        "cutlass": "硬件不可达：CUTLASS 的 int4 混合输入主循环只有 Sm90/Sm100，"
                   "不覆盖本机 sm_89；不退化成先反量化成 dense 再走标准 GEMM",
        "cute": "未实现",
    },
)

__all__ = ["pytorch", "triton", "cuda", "SPEC"]

__getattr__ = lazy_submodule_getattr(__name__, SPEC)


def __dir__() -> list[str]:
    return sorted(__all__)
