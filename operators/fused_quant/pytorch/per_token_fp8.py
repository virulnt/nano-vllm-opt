"""per-token 对称 FP8 E4M3 量化的独立 PyTorch oracle。

期望值由公式**直接**算出，不调用 triton backend 的任何 helper 或常量
（`.claude/rules/kernels.md` 的 oracle 独立性）；与 `per_token.py`（INT8 oracle）
同一套"先 `.float()` 再算 absmax/scale"的理由——直接在 FP16 上算，极小激活的
`absmax / 448` 会下溢成 0。

数值契约与 `operators/fused_quant/triton/per_token_fp8.py` 逐条对齐（该文件的
docstring 记录了各条契约的实测依据，这里只重申调用约定，不重复推导）：

* 全零行：``scale = 1.0``（不是 epsilon）；
* NaN 元素：只污染它自己，同行其它元素的 scale 按"忽略 NaN 的 absmax"计算
  （对应 kernel 里 ``tl.max`` 天然忽略 NaN 的归约行为）；
* ±Inf 元素：饱和到 ±448（FP8 E4M3 没有 inf 编码），不依赖除法/乘法自然产生的值——
  这两条都需要在这里独立用 ``torch.where`` 显式实现，不能偷懒依赖 PyTorch 默认的
  NaN/Inf 传播语义，否则 oracle 会跟 kernel 的既定策略对不上。

与 backend 的一处有意差异，构成量化边界上的对拍容差：oracle 用 ``x / scale``，
backend 用 ``x * (1/scale)``；FP8 E4M3 网格远比 FP32 尾数粗糙，这个差异只在极少数
恰好落在网格决策边界上的元素才可能改变结果，由测试用容差覆盖，不要求逐位相等。
"""

from __future__ import annotations

import torch

__all__ = ["fp8_quant_per_token_reference"]

# torch.finfo(torch.float8_e4m3fn).max；与 triton 版共享同一实测数值，
# 但刻意不 import 该模块的常量——oracle 独立性要求这里自己写一份字面量。
_FP8_MAX = 448.0


def fp8_quant_per_token_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维做 per-token 动态对称 FP8 E4M3 量化。

    Args:
        x: ``[..., K]`` FP16/BF16 tensor。与 backend 不同，oracle 不要求
            最后一维连续，也不要求在 CUDA 上——它同时被 CPU 用例使用。

    Returns:
        ``(q, scale)``：``q`` 是 ``torch.float8_e4m3fn`` 且与 ``x`` 同形；
        ``scale`` float32，形状为 ``x.shape[:-1]``。NaN/Inf/全零行策略见模块 docstring。
    """
    x_f32 = x.float()
    is_nan = torch.isnan(x_f32)

    # absmax 忽略 NaN（nanmax 语义）：把 NaN 位置临时视为 0，不参与该行 scale 的计算，
    # 与 kernel 里 tl.max 天然忽略 NaN 的行为对齐——避免单个 NaN 污染同行其它元素。
    abs_x = torch.where(is_nan, torch.zeros_like(x_f32), x_f32.abs())
    absmax = abs_x.amax(dim=-1)
    # 全零行（含"整行都是 NaN"这一退化情形，此时 absmax 同样算出 0）取 scale=1.0。
    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / _FP8_MAX)

    scaled = x_f32 / scale[..., None]
    # ±Inf 显式饱和到 ±448：FP8 E4M3 没有 inf 编码，不依赖除法在 scale=Inf 时
    # 自然产生的 inf/inf=NaN，而是直接给出该输入在网格里唯一合理的值。
    scaled = torch.where(x_f32 == float("inf"), torch.full_like(scaled, _FP8_MAX), scaled)
    scaled = torch.where(x_f32 == float("-inf"), torch.full_like(scaled, -_FP8_MAX), scaled)
    clamped = scaled.clamp(-_FP8_MAX, _FP8_MAX)
    # NaN 元素原样透传（FP8 E4M3 原生支持 NaN 编码），不经过上面的饱和/clamp 路径。
    result = torch.where(is_nan, x_f32, clamped)
    return result.to(torch.float8_e4m3fn), scale
