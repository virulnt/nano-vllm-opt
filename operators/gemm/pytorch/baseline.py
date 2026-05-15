"""INT8 GEMM 的独立 PyTorch oracle。

用 float64 做整数 matmul：int8 乘积累加的最大量级约 ``127*127*K``，K 取到 Qwen3-4B
最大的 9728 时也只有 1.57e8，远在 float64 的精确整数范围（2^53）内，所以结果与 int32
累加**逐位一致**。这样既绕开了 CUDA 没有通用 int matmul 的问题，也绕开
``torch._int_mm`` 的尺寸下限（M >= 16，而 decode 路径 M=1）。

为什么不用 int32 张量直接乘：PyTorch 在 CUDA 上没有 int32 的 matmul 内核，逐元素
展开成 ``(a.unsqueeze * b.unsqueeze).sum`` 在 K=9728 时会物化一个 M*N*K 的中间张量，
oracle 自己先 OOM。

反量化顺序必须与 backend 一致：**先** int32 累加完，**再**乘两侧 scale。
先把 a 或 b 转成浮点再乘会引入额外舍入，拿它当判据会把 backend 的正确实现判成错的。
"""

from __future__ import annotations

import torch

__all__ = ["reference_int8_gemm"]


def reference_int8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """精确整数参考：``(a @ b.T) * a_scale[:, None] * b_scale[None, :]``。

    Args:
        a: ``[M, K]`` int8。
        b: ``[N, K]`` int8，与 ``nn.Linear`` 权重同布局（算 ``a @ b.T``）。
        a_scale: ``[M]``，per-row 激活 scale。
        b_scale: ``[N]``，per-row 权重 scale。
        out_dtype: 输出浮点类型，需与调用方激活 dtype 一致。

    Returns:
        ``[M, N]`` 的 ``out_dtype`` 张量。
    """
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError(f"a/b 必须为 int8，实际为 {a.dtype}/{b.dtype}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a/b 必须为二维")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"K 不匹配：a={tuple(a.shape)} b={tuple(b.shape)}")

    acc = a.to(torch.float64) @ b.to(torch.float64).t()  # [M, N]，精确整数
    out = acc * a_scale.to(torch.float64)[:, None] * b_scale.to(torch.float64)[None, :]
    return out.to(out_dtype)
