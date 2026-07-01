"""动态 per-token FP8 E4M3 激活量化（单 Triton kernel）。

结构与 `per_token.py`（INT8 版）逐条对齐：两遍分块归约（K 最大到 9728，一次展开
会造成寄存器 spill）、第二遍乘 scale 倒数而不是除法、全零行 scale 取 1.0。
唯一的算法差异是量化网格从整数 [-127,127] 换成 FP8 E4M3 的浮点网格 [-448,448]，
但网格本身的舍入由 `.to(tl.float8e4nv)` 原生完成，不需要 `rint`。

FP8 E4M3（``torch.float8_e4m3fn``）契约（Commit 0A/0B 实测钉死，不是假设）：
``torch.finfo(torch.float8_e4m3fn).max == 448.0``，往上没有 inf 编码——
标量探针实测：将 464.0 转 FP8 仍落在 448（正确饱和），但 468.0 起变成 NaN
（cast 本身不做饱和，只在网格内舍入，超出网格上界的值会变成 NaN）。这就是为什么
第二遍必须在 cast 前显式 `tl.clamp` 到 [-448, 448]，不能依赖 cast 自己饱和。

NaN/Inf 入参策略（同样是实测钉死，不是随意选择）：

* ``tl.max`` 归约会**跳过** NaN（等价 nanmax），而 ``tl.clamp(nan, lo, hi)`` 会把
  NaN 错误折成下界 ``lo``——这两条合起来意味着"什么都不做"会让一行里的单个 NaN
  静默污染成一个具体的负数，且不影响该行 scale。本 kernel 选择的策略是：
  单个 NaN 元素只污染它自己（输出仍是 NaN，FP8 原生支持 NaN 编码），不污染同行其它
  元素的 scale——这靠 `tl.max` 天然忽略 NaN 免费获得，但第二遍必须显式用
  `vals != vals` 探测并绕过那个会把 NaN 错误折成 -448 的 `tl.clamp`。
* Inf 元素：`tl.max` 会正确把 Inf 传播为该行 absmax，于是 scale 变成 Inf，
  `inv_scale = 1/scale = 0`；但 Inf 元素自己乘 0 是 IEEE `inf*0=NaN`，产生一个
  与"NaN 输入"无法区分的假 NaN。本 kernel 显式识别 ±Inf 输入并直接饱和到
  ±448（这是这类输入在 FP8 网格里唯一合理的值——FP8 E4M3 本身不能表示 Inf），
  而不是任由乘法产生的伪 NaN 泄漏出去。

两条策略都用一次额外的按位比较换取，K 已经在寄存器里，代价可忽略。
"""

import torch
import triton
import triton.language as tl

__all__ = ["fp8_quant_per_token"]

# torch.finfo(torch.float8_e4m3fn).max，见模块 docstring。写成字面量而非在 kernel
# 里查 finfo：Triton JIT 常量折叠需要 Python 端就是数值。
_FP8_MAX = 448.0
_FP8_MAX_TL = tl.constexpr(_FP8_MAX)


# 配置表由 operators/fused_quant/benchmark.py 筛选；性能数字仅记录在 results/。
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 512}, num_warps=4),
        triton.Config({"BLOCK_K": 512}, num_warps=8),
        triton.Config({"BLOCK_K": 1024}, num_warps=4),
        triton.Config({"BLOCK_K": 1024}, num_warps=8),
        triton.Config({"BLOCK_K": 2048}, num_warps=8),
    ],
    key=["K"],
)
@triton.jit
def _per_token_quant_fp8_kernel(
    x_ptr, q_ptr, scale_ptr,
    K,
    stride_xm, stride_qm,
    BLOCK_K: tl.constexpr,
):
    """每个 program 处理一行（一个 token）。K 维要求连续，故只按元素序偏移。"""
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    q_row = q_ptr + row * stride_qm

    # 第一遍：分块求整行 absmax。tl.max 天然忽略 NaN（等价 nanmax）、正确传播
    # Inf——这正是模块 docstring 里选定的 NaN/Inf 策略所依赖的归约行为。
    absmax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        vals = tl.load(x_row + offs, mask=offs < K, other=0.0).to(tl.float32)
        absmax = tl.maximum(absmax, tl.max(tl.abs(vals)))

    # 全零行：q 全 0、scale 取 1.0（与 INT8 版同一理由：避免 epsilon 在低精度下溢成 0）。
    scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    tl.store(scale_ptr + row, scale)

    # 第二遍：乘以 scale 的倒数而不是逐元素除法，理由同 INT8 版。
    # absmax 为 Inf 时 scale=Inf、inv_scale=0，Inf 元素自身会在下面被显式绕开。
    inv_scale = 1.0 / scale
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        vals = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)

        scaled = vals * inv_scale
        # Inf 输入：inv_scale 可能已经是 0，vals*0 会产生伪 NaN（IEEE inf*0=nan）；
        # 显式饱和到 ±448——FP8 E4M3 没有 inf 编码，这是该输入在网格里唯一合理的值。
        scaled = tl.where(vals == float("inf"), _FP8_MAX_TL, scaled)
        scaled = tl.where(vals == float("-inf"), -_FP8_MAX_TL, scaled)
        # NaN 输入：tl.clamp(nan, ...) 会把 NaN 错误折成下界，必须在 clamp 前绕开，
        # 让 NaN 原样透传到输出（FP8 E4M3 原生支持 NaN 编码）。
        is_nan = vals != vals
        clamped = tl.clamp(scaled, -_FP8_MAX_TL, _FP8_MAX_TL)
        q = tl.where(is_nan, vals, clamped)
        tl.store(q_row + offs, q.to(tl.float8e4nv), mask=mask)


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """per-token 动态对称 FP8 E4M3 量化 -> (float8_e4m3fn 同 shape, fp32 scale 为前导维)。

    支持任意前导维：内部展平成 ``[M, K]``，``q`` 恢复原 shape、``scale`` 恢复
    ``x.shape[:-1]``。数值契约（全零行、NaN/Inf 策略、饱和边界）见模块 docstring。

    全程无 ``.item()`` / ``.tolist()`` / host 分支，可被 CUDA graph 捕获。
    """
    assert x.is_cuda, "per-token 量化只在 GPU 上做"
    assert x.dtype in (torch.float16, torch.bfloat16), f"只支持 FP16/BF16 激活，收到 {x.dtype}"
    # K 维不连续时按元素序偏移会取到错误的元素，且没有任何运行期迹象，必须挡在门口
    assert x.stride(-1) == 1, "最后一维必须连续；请先 .contiguous()"

    k = x.shape[-1]
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    q = torch.empty_like(x_2d, dtype=torch.float8_e4m3fn)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)
    if m == 0:
        return q.reshape(x.shape), scale.reshape(x.shape[:-1])

    _per_token_quant_fp8_kernel[(m,)](
        x_2d, q, scale,
        k,
        x_2d.stride(0), q.stride(0),
    )
    return q.reshape(x.shape), scale.reshape(x.shape[:-1])
