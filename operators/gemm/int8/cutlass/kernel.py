"""原生 CUTLASS INT8 GEMM backend 的加载与包装，以 tensor-core IMMA 和 EVT epilogue 应用 FP32 scale。

导入不构建 extension；CUDA 或 CUTLASS 不可用时显式报错、不回退到其他 backend，并使用当前 CUDA stream。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension, cutlass_include_dir

__all__ = ["int8_gemm", "select_tile", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_gemm_int8_cutlass"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.gemm.int8.cutlass",
    sources=[_NATIVE_DIR / "int8_gemm_cutlass.cu"],
    include_dirs=lambda: [cutlass_include_dir()],
    extra_cuda_cflags=[
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
        # CUTLASS 大量使用 __CUDA_ARCH__ 分支模板，-Xptxas 关掉过度的
        # 寄存器溢出告警噪声；数值行为不受影响，仍由 correctness 矩阵把关。
        "-Xptxas=-w",
    ],
    min_capability=(8, 0),
    capability_reason="requires CUTLASS Sm80 s8 IMMA tensor ops (sm_80+)",
)


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUTLASS extension 模块。"""
    return _EXTENSION.load(verbose)


def int8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
    tile: str | None = None,
) -> torch.Tensor:
    """``a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)``，CUTLASS EVT 融合反量化。

    Args:
        a: ``[M, K]`` int8 CUDA tensor，K 维连续。
        b: ``[N, K]`` int8 CUDA tensor，K 维连续（``nn.Linear`` 权重布局）。
        a_scale: ``[M]`` float32，per-token 激活 scale。
        b_scale: ``[N]`` float32，per-channel 权重 scale。
        out_dtype: 输出浮点类型，须与调用方激活 dtype 一致（fp16 或 bf16）。
        tile: 显式 threadblock tile id（``"m16"``/``"m32"``/``"m64"``/``"wide"``）。
            ``None`` 表示按 M 自动分档，是生产路径。四个配置数值口径完全一致
            （int32 累加精确、与顺序无关），只影响性能。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` 张量。

    Raises:
        RuntimeError: tile id 非法，或形状不满足 CUTLASS kernel 的 tile/对齐约束
            （``can_implement`` 失败），不做静默 fallback 到其他 tile 或 backend。
    """
    return load_extension().int8_gemm(a, b, a_scale, b_scale, out_dtype, tile or "")


def select_tile(m: int) -> str:
    """返回 M 在自动分档下选中的 tile id；与 kernel 内部分派同源。"""
    return load_extension().select_tile(int(m))
