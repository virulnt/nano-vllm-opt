"""native CUTLASS INT8 GEMM backend 的加载与包装。

与 `operators.gemm.cuda` 同一套约束：import 不编译、缺 CUDA 显式报错、不静默 fallback
到其他 backend、走当前 CUDA stream。数学契约与 `operators.gemm.pytorch`/`.triton`/`.cuda`
完全一致（见各自模块 docstring），这里只是换一条 CUTLASS EVT（epilogue visitor tree）
+ tensor core (IMMA) 路线，与 `operators.gemm.cuda` 的手写 dp4a blocktiling 是平级对照，不是
它的优化版本。

依赖仓库自带的 `third_party/cutlass` submodule（头文件库，不需要预编译）：

    git submodule update --init third_party/cutlass
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

__all__ = ["int8_gemm", "select_tile", "load_extension"]

_NATIVE_DIR = Path(__file__).resolve().parent
_CUTLASS_INCLUDE = Path(__file__).resolve().parents[3] / "third_party" / "cutlass" / "include"
_EXTENSION_NAME = "nano_operators_gemm_cutlass"

_ext_lock = threading.Lock()
_ext = None


def load_extension(verbose: bool = False):
    """编译（或复用缓存）并返回 CUTLASS extension 模块。"""
    global _ext
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext

        if not torch.cuda.is_available():
            raise RuntimeError("operators.gemm.cutlass requires a CUDA device")

        major, minor = torch.cuda.get_device_capability()
        if major < 8:
            raise RuntimeError(
                "operators.gemm.cutlass 用 CUTLASS Sm80 tensor op (s8 IMMA)，需要 sm_80+，"
                f"当前设备是 sm_{major}{minor}"
            )
        if not _CUTLASS_INCLUDE.is_dir():
            raise RuntimeError(
                f"未找到 CUTLASS 头文件：{_CUTLASS_INCLUDE}。先执行 "
                "`git submodule update --init third_party/cutlass`"
            )
        arch = f"{major}{minor}"

        from torch.utils.cpp_extension import load

        _ext = load(
            name=_EXTENSION_NAME,
            sources=[str(_NATIVE_DIR / "int8_gemm_cutlass.cu")],
            extra_include_paths=[str(_CUTLASS_INCLUDE)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                # CUTLASS 大量使用 __CUDA_ARCH__ 分支模板，-Xptxas 关掉过度的
                # 寄存器溢出告警噪声；数值行为不受影响，仍由 correctness 矩阵把关。
                "-Xptxas=-w",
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
