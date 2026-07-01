"""Ada SM89 的 C++ CuTe FP8 tensor-core GEMM backend。

该 backend 直接用 CuTe 的 ``SM89_16x8x32_F32E4M3E4M3F32_TN`` 原语组装 tiled
MMA；FP32 accumulator 在同一 kernel 的 epilogue 乘 per-token/per-channel scale。
它不是 CUTLASS collective wrapper，也不会反量化为稠密 FP16/BF16 操作数。

v1 固定 CTA 为 ``64x64x64``，因此 M、N、K 必须都是 64 的整数倍。这是 CuTe
correctness/study 槽的显式 ABI，不满足时抛 ``ValueError``，不会改走 Triton、
CUTLASS 或 ``torch._scaled_mm``。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["fp8_gemm", "load_extension"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_CUTLASS_INCLUDE = Path(__file__).resolve().parents[3] / "third_party" / "cutlass" / "include"
_EXTENSION_NAME = "nano_operators_quant_fp8_cute"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用 SM89 CuTe extension。

    Raises:
        RuntimeError: CUDA、SM89、CUDA Toolkit 12.4+、CuTe 头文件或 extension 构建不可用。
    """
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if not torch.cuda.is_available():
            raise RuntimeError("operators.quant_fp8.cute requires a CUDA device")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            raise RuntimeError(
                "operators.quant_fp8.cute requires Ada SM89 E4M3 tensor cores; "
                f"current device is sm_{major}{minor}"
            )
        if not _CUTLASS_INCLUDE.is_dir():
            raise RuntimeError(f"CUTLASS/CuTe headers not found: {_CUTLASS_INCLUDE}")

        from torch.utils.cpp_extension import load

        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_CSRC_DIR / "bindings.cpp"), str(_CSRC_DIR / "fp8_gemm_cute.cu")],
            extra_include_paths=[str(_CUTLASS_INCLUDE)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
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
) -> torch.Tensor:
    """计算 ``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]`` CUDA ``float8_e4m3fn``，K 维连续且 M/K 为 64 的整数倍。
        b: ``[N, K]`` CUDA ``float8_e4m3fn``，K 维连续且 N/K 为 64 的整数倍。
        a_scale: ``[M]`` CUDA FP32 per-token scale。
        b_scale: ``[N]`` CUDA FP32 per-output-channel scale。
        out_dtype: ``torch.float16`` 或 ``torch.bfloat16``。

    Returns:
        ``[M, N]`` 的 CUDA 输出。

    Raises:
        RuntimeError: CUDA、设备、dtype、shape 或连续布局不满足 ABI。
        ValueError: M、N 或 K 不是 v1 固定 64x64x64 CuTe tile 的整数倍。
    """
    return load_extension().fp8_gemm(a, b, a_scale, b_scale, out_dtype)
