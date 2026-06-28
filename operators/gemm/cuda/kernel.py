"""native CUDA INT8 GEMM backend 的加载与包装。

与 `operators.fused_quant.cuda` 同一套约束：import 不编译、
缺 CUDA 显式报错、不静默 fallback 到 Triton、走当前 CUDA stream。

kernel 是 2D blocktiling + dp4a 向量化内积（`kernels/dp4a_blocktiling.cuh`），
block tile 形状由 C++ 侧按 M 选定，对调用方不可见。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["int8_gemm", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_gemm_cuda"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。"""
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext

        if not torch.cuda.is_available():
            raise RuntimeError("operators.gemm.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        if major * 10 + minor < 61:
            raise RuntimeError(
                "operators.gemm.cuda 用 __dp4a（sm_61+），"
                f"当前设备是 sm_{major}{minor}"
            )
        arch = f"{major}{minor}"

        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_NATIVE_DIR / "int8_gemm.cu")],
            extra_include_paths=[str(_NATIVE_DIR)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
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
    """``a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)``，融合 per-row 反量化。

    Args:
        a: ``[M, K]`` int8 CUDA tensor，K 维连续。
        b: ``[N, K]`` int8 CUDA tensor，K 维连续（``nn.Linear`` 权重布局）。
        a_scale: ``[M]`` float32，per-token 激活 scale。
        b_scale: ``[N]`` float32，per-channel 权重 scale。
        out_dtype: 输出浮点类型，须与调用方激活 dtype 一致（fp16 或 bf16）。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` 张量。
    """
    return load_extension().int8_gemm(a, b, a_scale, b_scale, out_dtype)
