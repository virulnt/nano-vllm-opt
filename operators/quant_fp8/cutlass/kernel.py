"""Ada SM89 CUTLASS FP8 tensor-core GEMM backend.

该后端直接使用 CUTLASS 的 SM89 E4M3 tensor-op 主循环，且以 EVT 在 epilogue 中
乘 per-row ``a_scale`` 和 per-output-channel ``b_scale``；不会先反量化成稠密
FP16/BF16 操作数，也不会在不可用时改走 Triton 或 ``torch._scaled_mm``。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["fp8_gemm", "select_tile", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_CUTLASS_INCLUDE = Path(__file__).resolve().parents[3] / "third_party" / "cutlass" / "include"
_EXTENSION_NAME = "nano_operators_quant_fp8_cutlass"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用 Ada FP8 CUTLASS extension。

    Raises:
        RuntimeError: CUDA、SM89、CUTLASS 头文件或 extension 构建不可用。
    """
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if not torch.cuda.is_available():
            raise RuntimeError("operators.quant_fp8.cutlass requires a CUDA device")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            raise RuntimeError(
                "operators.quant_fp8.cutlass requires Ada SM89 FP8 tensor cores; "
                f"current device is sm_{major}{minor}"
            )
        if not _CUTLASS_INCLUDE.is_dir():
            raise RuntimeError(f"CUTLASS headers not found: {_CUTLASS_INCLUDE}")

        from torch.utils.cpp_extension import load

        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_NATIVE_DIR / "fp8_gemm_cutlass.cu")],
            extra_include_paths=[str(_CUTLASS_INCLUDE)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-Xptxas=-w",
            ],
            verbose=verbose,
        )
        return _ext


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
