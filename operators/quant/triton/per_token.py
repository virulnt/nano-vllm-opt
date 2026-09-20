"""Triton per-token 量化，每个 program 处理末维连续的一行。

    第一遍：分块读取 -> FP32 absmax -> scale
    第二遍：分块回读 -> 缩放 -> 舍入 / 钳位 -> payload

INT8 用 round-half-to-even，限制到 [-127, 127]；FP8 转换前限制到 [-448, 448]。
scale 忽略 NaN；全零行 scale=1。FP8 保留 NaN，将 Inf 饱和到 +/-448。
QUANT_FP8 编译期选择格式，两种格式分别调优。
"""

import torch
import triton
import triton.language as tl

from .. import SYM_MAX

__all__ = ["fp8_quant_per_token", "quant_per_token"]

# @jit 函数只能读 constexpr 全局量，故给同一个值做一层 constexpr 包装
_SYM_MAX_TL = tl.constexpr(SYM_MAX)
# torch.finfo(torch.float8_e4m3fn).max。写成字面量而非在 kernel 里查 finfo：Triton JIT 常量折叠
# 需要 Python 端就是数值。
_FP8_MAX = 448.0
_FP8_MAX_TL = tl.constexpr(_FP8_MAX)


# 配置表覆盖运行时 shape；数值正确性不依赖某个固定配置被选中。QUANT_FP8 进入 key，
# INT8 与 FP8 尾段分别选配置。
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 512}, num_warps=4),
        triton.Config({"BLOCK_K": 512}, num_warps=8),
        triton.Config({"BLOCK_K": 1024}, num_warps=4),
        triton.Config({"BLOCK_K": 1024}, num_warps=8),
        triton.Config({"BLOCK_K": 2048}, num_warps=8),
    ],
    key=["K", "QUANT_FP8"],
)
@triton.jit
def _per_token_quant_kernel(
    x_ptr, q_ptr, scale_ptr,
    K,
    stride_xm, stride_qm,
    QUANT_FP8: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    q_row = q_ptr + row * stride_qm

    # 第一遍：分块求整行 absmax。累加器显式用 FP32，避免 BF16 输入下丢精度；tl.max 天然
    # 忽略 NaN（等价 nanmax）、正确传播 Inf——FP8 的 NaN/Inf 策略依赖这一归约行为。
    absmax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        vals = tl.load(x_row + offs, mask=offs < K, other=0.0).to(tl.float32)
        absmax = tl.maximum(absmax, tl.max(tl.abs(vals)))

    # 全零行：q 全 0、scale 取 1.0，避免 epsilon 在低精度下溢成 0。
    if QUANT_FP8:
        scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    else:
        scale = tl.where(absmax == 0.0, 1.0, absmax / _SYM_MAX_TL)
    tl.store(scale_ptr + row, scale)

    # 第二遍：乘以 scale 的倒数（与 CUDA quant_ratio 同口径），一行只算一次倒数。
    # FP8 行的 absmax 为 Inf 时 scale=Inf、inv_scale=0，Inf 元素自身会在尾段被显式绕开。
    inv_scale = 1.0 / scale
    # 极小 scale 的倒数可能溢出；此时改用除法，避免小值饱和或 0*Inf 产生 NaN。
    # 分支在整行内一致，与 CUDA quant_ratio 相同。
    reciprocal_ok = inv_scale < float("inf")
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        vals = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        if reciprocal_ok:
            ratio = vals * inv_scale
        else:
            ratio = vals / scale

        if QUANT_FP8:
            # E4M3 无 Inf 编码；显式饱和到 +/-448，避免 Inf*0 产生 NaN。
            ratio = tl.where(vals == float("inf"), _FP8_MAX_TL, ratio)
            ratio = tl.where(vals == float("-inf"), -_FP8_MAX_TL, ratio)
            # NaN 输入：tl.clamp(nan, ...) 会把 NaN 错误折成下界，必须在 clamp 前绕开，
            # 让 NaN 原样透传到输出（FP8 E4M3 原生支持 NaN 编码）。
            is_nan = vals != vals
            clamped = tl.clamp(ratio, -_FP8_MAX_TL, _FP8_MAX_TL)
            q = tl.where(is_nan, vals, clamped)
            tl.store(q_row + offs, q.to(tl.float8e4nv), mask=mask)
        else:
            q = tl.extra.cuda.libdevice.rint(ratio)
            q = tl.clamp(q, -_SYM_MAX_TL, _SYM_MAX_TL)
            tl.store(q_row + offs, q.to(tl.int8), mask=mask)


def _quant_per_token(x: torch.Tensor, payload_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """两个公开入口共用的校验、展平与 launch；``payload_dtype`` 决定 kernel 尾段。"""
    assert x.is_cuda, "per-token 量化只在 GPU 上做"
    assert x.dtype in (torch.float16, torch.bfloat16), f"只支持 FP16/BF16 激活，收到 {x.dtype}"
    # kernel 不接收 K 维 stride，非连续输入会读错元素。
    assert x.stride(-1) == 1, "最后一维必须连续；请先 .contiguous()"

    k = x.shape[-1]
    x_2d = x.reshape(-1, k)                                                  # (M, K)
    m = x_2d.shape[0]
    q = torch.empty_like(x_2d, dtype=payload_dtype)                          # (M, K)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)             # (M,)
    if m == 0:
        return q.reshape(x.shape), scale.reshape(x.shape[:-1])

    _per_token_quant_kernel[(m,)](
        x_2d, q, scale,
        k,
        x_2d.stride(0), q.stride(0),
        QUANT_FP8=payload_dtype == torch.float8_e4m3fn,
    )
    return q.reshape(x.shape), scale.reshape(x.shape[:-1])


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """per-token 动态对称 INT8 量化 -> (int8 同 shape, fp32 scale 为前导维)。

    支持任意前导维：内部展平成 `[M, K]`，`q` 恢复原 shape、`scale` 恢复 `x.shape[:-1]`。
    Linear 热路径传进来的本来就是二维，高维支持是给 RMSNorm 与独立测试用的。

    不读取 device tensor 的值到 host，可被 CUDA graph 捕获。
    """
    return _quant_per_token(x, torch.int8)


def fp8_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """per-token 动态对称 FP8 E4M3 量化 -> (float8_e4m3fn 同 shape, fp32 scale 为前导维)。

    形状约定同 ``quant_per_token``；数值契约（全零行、NaN/Inf 策略、饱和边界）见模块 docstring。

    不读取 device tensor 的值到 host，可被 CUDA graph 捕获。
    """
    return _quant_per_token(x, torch.float8_e4m3fn)
