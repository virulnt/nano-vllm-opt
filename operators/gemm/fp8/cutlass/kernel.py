"""CUTLASS FP8 tensor-core GEMM backend（Sm89 tile，sm_89 与 sm_120 共用）。

EVT epilogue 应用 per-row/per-channel scale；不物化 FP16/BF16 操作数或回退至其他 backend。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension, cutlass_include_dir

__all__ = ["fp8_gemm", "select_tile", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_gemm_fp8_cutlass"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.gemm.fp8.cutlass",
    sources=[_NATIVE_DIR / "fp8_gemm_cutlass.cu"],
    include_dirs=lambda: [cutlass_include_dir()],
    extra_cuda_cflags=[
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-Xptxas=-w",
    ],
    min_capability=(8, 9),
    capability_reason="requires SM89+ FP8 tensor cores",
)


def load_extension(verbose: bool = False):
    """编译或复用 Ada FP8 CUTLASS extension。

    Raises:
        RuntimeError: CUDA、SM89、CUTLASS 头文件或 extension 构建不可用。
    """
    return _EXTENSION.load(verbose)


def fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    tile: str | None = None,
) -> torch.Tensor:
    """计算 ``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]`` CUDA ``float8_e4m3fn``，K 维连续。
        b: ``[N, K]`` CUDA ``float8_e4m3fn``，K 维连续的线性权重布局。
        a_scale: ``[M]`` CUDA FP32 per-token scale。
        b_scale: ``[N]`` CUDA FP32 per-output-channel scale。
        out_dtype: ``torch.float16`` 或 ``torch.bfloat16``。
        tile: 显式 threadblock tile id；``None`` 表示按 ``(M,N,K)`` 自动分档，是生产
            路径。各档共用同一 FP32 accumulator 与 EVT scale epilogue，只改变分块/
            Stream-K 调度；FP32 不满足结合律，换档会改变最低位。

    Returns:
        ``[M, N]`` 的 CUDA 输出。

    Raises:
        RuntimeError: tile id 非法，或输入、设备、CUTLASS SM89 tile 对齐约束不满足；
            不做静默 fallback 到其他 tile 或其他 backend。
    """
    return load_extension().fp8_gemm(a, b, a_scale, b_scale, out_dtype, tile or "")


def select_tile(m: int, n: int, k: int) -> str:
    """返回 ``(M,N,K)`` 在自动分档下选中的 tile id；与生产分派同源。"""
    return load_extension().select_tile(int(m), int(n), int(k))
