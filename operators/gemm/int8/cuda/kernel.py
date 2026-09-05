"""原生 CUDA INT8 GEMM backend 的加载与包装，kernel 使用 2D block tiling 和 dp4a 内积。

导入不构建 extension；CUDA 不可用时显式报错、不回退到 Triton，并使用当前 CUDA stream。
"""

from __future__ import annotations

from pathlib import Path

import torch

from operators.common.jit import LazyCudaExtension

__all__ = ["int8_gemm", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_EXTENSION_NAME = "nano_operators_gemm_int8_cuda"


_EXTENSION = LazyCudaExtension(
    name=_EXTENSION_NAME,
    owner="operators.gemm.int8.cuda",
    sources=[_NATIVE_DIR / "int8_gemm.cu"],
    include_dirs=[_NATIVE_DIR],
    extra_cuda_cflags=["--expt-relaxed-constexpr", "--expt-extended-lambda"],
    min_capability=(6, 1),
    capability_reason="requires __dp4a (sm_61+)",
)


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUDA extension 模块。"""
    return _EXTENSION.load(verbose)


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
