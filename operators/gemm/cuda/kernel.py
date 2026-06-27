"""native CUDA INT8 GEMM backend 的加载与包装。

与 `operators.fused_quant.cuda` 同一套约束：import 不编译、
缺 CUDA 显式报错、不静默 fallback 到 Triton、走当前 CUDA stream。

本 backend 内部是一条**优化阶梯**：同一个数学契约的多级实现，从 naive 一路到
tensor core。`int8_gemm()` 默认走 C++ 侧 `kDefaultVersion` 指定的那一级；
显式传 `version=` 可以点名任意一级，供 `benchmark.py` 做纵向对照。
阶梯不是 fallback 链——低级实现永远不会被自动选中。
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["int8_gemm", "load_extension", "default_version", "KERNEL_LADDER"]

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_EXTENSION_NAME = "nano_operators_gemm_cuda"

# (version, 展示名, 关键手法)。顺序即优化阶梯，与 int8_gemm.cu 的 dispatch_version
# 一一对应，benchmark.py 直接消费。全阶梯只用标量整数乘加与 __dp4a，不含 tensor core
# mma 指令——tensor core 路线由 operators.gemm.cutlass 承担（见该 family 的 README）。
KERNEL_LADDER: tuple[tuple[int, str, str], ...] = (
    (1, "Naive", "每线程一个输出元素，故意用坏线程映射"),
    (2, "GMEM Coalescing", "调整线程映射，warp 内合并访存"),
    (3, "SMEM Caching", "32x32 tile 进 shared memory"),
    (4, "1D Blocktiling", "每线程算 TM=8 个结果"),
    (5, "2D Blocktiling", "每线程算 8x8 结果块"),
    (6, "Vectorized Access (dp4a)", "转置 A/B 为 k-major，__dp4a 四路点积"),
    (7, "Bank Conflicts (Linearize)", "线性化 SMEM 索引"),
    (8, "Bank Conflicts (Offset)", "SMEM padding 错开 bank"),
    (9, "Autotuned", "v6 模板换一套 tile 参数，非新机制"),
    (10, "Warptiling", "block tile 与 thread tile 间插入 warp tile"),
    (11, "Double Buffering", "半数线程搬运/半数计算"),
    (12, "Double Buffering (barrier)", "cuda::memcpy_async + cuda::barrier 异步双缓冲"),
)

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
                "operators.gemm.cuda 的 v6 起用 __dp4a（sm_61+），"
                f"当前设备是 sm_{major}{minor}"
            )
        arch = f"{major}{minor}"

        _ext = load(
            name=_EXTENSION_NAME,
            sources=[
                str(_CSRC_DIR / "bindings.cpp"),
                str(_CSRC_DIR / "int8_gemm.cu"),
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


def default_version() -> int:
    """C++ 侧当前默认使用的阶梯级别。"""
    return int(load_extension().default_version())


def int8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
    version: int = 0,
) -> torch.Tensor:
    """``a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)``，融合 per-row 反量化。

    Args:
        a: ``[M, K]`` int8 CUDA tensor，K 维连续。
        b: ``[N, K]`` int8 CUDA tensor，K 维连续（``nn.Linear`` 权重布局）。
        a_scale: ``[M]`` float32，per-token 激活 scale。
        b_scale: ``[N]`` float32，per-channel 权重 scale。
        out_dtype: 输出浮点类型，须与调用方激活 dtype 一致（fp16 或 bf16）。
        version: 阶梯级别；``0`` 表示用当前默认级别，见 `KERNEL_LADDER`。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` 张量。
    """
    return load_extension().int8_gemm(a, b, a_scale, b_scale, out_dtype, version)
