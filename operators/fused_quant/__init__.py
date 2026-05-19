"""per-token INT8 activation quantization operator family。

本包保留两类显式版本，三个 backend 均平级对照且不做自动 dispatch：

* ``quant_per_token``：FP 激活已经物化时的独立 per-token A8 量化；
* ``rmsnorm_quantized`` / ``silu_and_mul_quantized``：producer 与 A8 融合，避免物化中间
  FP 激活。

所有入口返回 int8 payload 与 float32 per-token scale。producer-fused 路径在算 absmax
之前先把输出舍回模型 dtype；全零输出行固定为 ``q=0, scale=1.0``。

惰性导入子模块（PEP 562）保证 import 不触发 Triton 编译或 CUDA extension 构建。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from operators._registry import Entry, OperatorSpec, lazy_submodule_getattr

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查器解析子模块
    from . import cuda, pytorch, triton

# 对称 INT8 的正半幅。独立量化与 producer-fused 版本都固定到 [-127, 127]。
SYM_MAX = 127.0

SPEC = OperatorSpec(
    backends={
        "pytorch": {
            "quant_per_token_reference": Entry("oracle", "独立 per-token INT8 量化参考"),
            "fp8_quant_per_token_reference": Entry("oracle", "独立 per-token FP8 量化参考"),
            "rmsnorm_quantized_ref": Entry("oracle", "RMSNorm + A8 融合参考"),
            "silu_and_mul_quantized_ref": Entry("oracle", "SwiGLU + A8 融合参考"),
            "rmsnorm_quantized_fp8_ref": Entry("oracle", "RMSNorm + FP8 融合参考"),
            "silu_and_mul_quantized_fp8_ref": Entry("oracle", "SwiGLU + FP8 融合参考"),
        },
        "triton": {
            "quant_per_token": Entry("production", "FP 激活已物化时的独立 A8 量化"),
            "fp8_quant_per_token": Entry("production", "同上，FP8 档"),
            "rmsnorm_quantized": Entry("production", "producer 与 A8 融合，避免物化中间激活"),
            "silu_and_mul_quantized": Entry("production", "同上，SwiGLU 侧"),
            "rmsnorm_quantized_fp8": Entry("production", "同上，FP8 档"),
            "silu_and_mul_quantized_fp8": Entry("production", "同上，FP8 档"),
        },
        "cuda": {
            "quant_per_token": Entry("study", "平级对照，不做自动 dispatch"),
            "rmsnorm_quantized": Entry("study", "平级对照，不做自动 dispatch"),
            "silu_and_mul_quantized": Entry("study", "平级对照，不做自动 dispatch"),
        },
    },
    unsupported={"cutlass": "不适合：本族是 elementwise/reduction，无 GEMM 主循环",
                 "cute": "不适合：同上"},
)

__all__ = ["pytorch", "triton", "cuda", "SYM_MAX", "SPEC"]

__getattr__ = lazy_submodule_getattr(__name__, SPEC)


def __dir__() -> list[str]:
    return sorted(__all__)
