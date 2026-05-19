"""Ada SM89 的 C++ CuTe INT8 GEMM backend。

该 backend 直接使用 CuTe ``SM80_16x8x32_S32S8S8S32_TN`` IMMA 原语，先在 int32
精确累加，再在同一 kernel 的 epilogue 乘 per-token/per-channel FP32 scale。它不是
CUTLASS collective wrapper，不参与引擎 dispatch，也不会回退到其他 backend。

v1 固定 CTA 为 ``64x64x64``，故 M、N、K 必须是 64 的整数倍；不满足时显式报错。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["int8_gemm", "load_extension"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_CUTLASS_INCLUDE = Path(__file__).resolve().parents[3] / "third_party" / "cutlass" / "include"
_EXTENSION_NAME = "nano_operators_gemm_cute"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译或复用 SM80+ CuTe IMMA extension。"""
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if not torch.cuda.is_available():
            raise RuntimeError("operators.gemm.cute requires a CUDA device")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 0):
            raise RuntimeError(
                "operators.gemm.cute requires SM80+ int8 tensor cores; "
                f"current device is sm_{major}{minor}"
            )
        if not _CUTLASS_INCLUDE.is_dir():
            raise RuntimeError(f"CUTLASS/CuTe headers not found: {_CUTLASS_INCLUDE}")
        from torch.utils.cpp_extension import load

        arch = f"{major}{minor}"
        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_CSRC_DIR / "bindings.cpp"), str(_CSRC_DIR / "int8_gemm_cute.cu")],
            extra_include_paths=[str(_CUTLASS_INCLUDE)],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=[
                "-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-w",
            ],
            verbose=verbose,
        )
        return _ext


def int8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """计算 ``(a.int32() @ b.int32().T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]`` CUDA int8，K 维连续且 M/K 为 64 的整数倍。
        b: ``[N, K]`` CUDA int8，K 维连续且 N/K 为 64 的整数倍。
        a_scale: ``[M]`` CUDA FP32 per-token scale。
        b_scale: ``[N]`` CUDA FP32 per-output-channel scale。
        out_dtype: ``torch.float16`` 或 ``torch.bfloat16``。

    Returns:
        ``[M, N]`` CUDA 输出。

    Raises:
        RuntimeError: CUDA、dtype、shape、连续布局或固定 CuTe tile ABI 不满足。
    """
    return load_extension().int8_gemm(a, b, a_scale, b_scale, out_dtype)
