"""W8A8 FP8 GEMM operator family（各后端保持同一逐 token × 逐通道语义）。

`operators/gemm/` 是 INT8 GEMM 的专属包（其 docstring 明确写"INT32 累加"），FP8 是
独立的存储格式与执行方案（spec §3："量化方案 ≠ 存储格式 ≠ 执行后端"），因此单开
本包而不是把 FP8 塞进 INT8 包里改契约。

共同契约（三个后端必须一致）：

* ``a: float8_e4m3fn[M, K]``、``b: float8_e4m3fn[N, K]``——``b`` 与 ``nn.Linear``
  权重同布局，算的是 ``a @ b.T``。**任何 backend 都不得要求调用方额外转置或重排**。
* ``a_scale``: per-row(M) float32；``b_scale``: per-row(N) float32（即 per 输出通道）。
* FP32 累加，epilogue 一次性乘两侧 scale 反量化——这不是近似，是 spec §6 推导的恒等式：
  ``Y[i,j] = (Σ_k qA[i,k]·qW[j,k]) · sA[i]·sW[j]``，缩放因子构成秩 1 外积，
  可以精确提到求和之外。
* 输出 dtype 由 ``out_dtype`` 指定。
* ``M = 0`` 合法，返回空张量。

三个后端的性能特征不同：本包 `pytorch/` 槽的 ``fp8_gemm_scaled_mm``（后端 A，调用
``torch._scaled_mm`` 原生逐行/逐列缩放）在本卡的逐行/逐列缩放路径明显慢于逐张量缩放，
M>=512 时不如 ``triton_epilogue``（后端 B）与 INT8；``triton_epilogue`` 是 prefill
区间的主路径。``cuda.fp8_gemm``（后端 C）是独立的原生 CUDA correctness/benchmark
对照，当前不参加自动选路。选路逻辑在 ``myvllm/quant/backend.py``，不在这里——各
backend 平级对照，不做自动 dispatch（同 ``operators/gemm/`` 的既有分工原则）。

惰性导入子模块（PEP 562），理由同 ``operators.gemm``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from operators._registry import Entry, OperatorSpec, lazy_submodule_getattr

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, cute, cutlass, pytorch, triton

SPEC = OperatorSpec(
    backends={
        "pytorch": {
            "reference_fp8_gemm": Entry("oracle", "float64 精确累加"),
            "fp8_gemm_scaled_mm": Entry(
                "production",
                "torch._scaled_mm；只接受 bf16 输出，且 K、N 须整除 16，均显式 ValueError",
            ),
        },
        "triton": {
            "fp8_gemm_triton_epilogue": Entry("production", "M>=512 区间主路径"),
        },
        "cuda": {
            "fp8_gemm": Entry("study", "独立原生 CUDA FP32 累加对照；不参加 auto_probe"),
        },
        "cutlass": {
            "fp8_gemm": Entry("study", "SM89 E4M3 tensor-op + EVT 融合逐行/逐通道 scale"),
        },
        "cute": {
            "fp8_gemm": Entry(
                "study", "直接使用 SM89 CuTe MMA；v1 只支持 64x64x64 对齐 tile"
            ),
        },
    },
    unsupported={},
)

__all__ = ["pytorch", "triton", "cuda", "cutlass", "cute", "SPEC"]

__getattr__ = lazy_submodule_getattr(__name__, SPEC)


def __dir__() -> list[str]:
    return sorted(__all__)
