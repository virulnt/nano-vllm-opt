"""native CUDA W4A16 GEMM backend 的加载与包装。

与 `operators.gemm.cuda`、`operators.fused_quant.cuda` 同一套约束：import 不编译、缺 CUDA
显式报错、不静默 fallback 到 triton、走当前 CUDA stream。数学契约与
`operators.w4a16.pytorch`/`.triton` 完全一致（低位优先 int4 打包、零点固定 8、
分组反量化），见 `csrc/w4a16_gemm.cu` 模块头部注释。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["w4a16_gemm", "load_extension"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXTENSION_NAME = "nano_operators_w4a16_cuda"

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
            raise RuntimeError("operators.w4a16.cuda requires a CUDA device")

        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"

        _ext = load(
            name=_EXTENSION_NAME,
            sources=[
                str(_CSRC_DIR / "bindings.cpp"),
                str(_CSRC_DIR / "w4a16_gemm.cu"),
            ],
            extra_include_paths=[str(_CSRC_DIR)],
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


def w4a16_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """计算 ``x @ dequant(qweight).T``，返回与激活相同的浮点类型。

    Args:
        x: ``[..., K]`` fp16/bf16 CUDA tensor，K 维连续。
        qweight: ``[K/8, N]`` int32 CUDA tensor，低位优先打包 int4，零点固定 8。
        scales: ``[K/group_size, N]``，dtype 与 ``x`` 相同。
        group_size: 分组反量化的组大小，须整除 ``K``。

    Returns:
        ``[..., N]`` 的 ``x.dtype`` 张量。
    """
    return load_extension().w4a16_gemm(x, qweight, scales, group_size)
