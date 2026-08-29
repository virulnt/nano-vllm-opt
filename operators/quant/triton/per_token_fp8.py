"""单 Triton kernel 对最后一维执行动态 per-token FP8 E4M3 量化，每个 program 产出一行 payload 与 FP32 scale。

两遍分块先归约 absmax 再量化，cast 前显式限制到 [-448, 448]；scale 忽略 NaN，NaN 保留、±Inf 饱和且零行 scale 为 1.0。
"""

import torch
import triton
import triton.language as tl

__all__ = ["fp8_quant_per_token"]

# torch.finfo(torch.float8_e4m3fn).max，见模块 docstring。写成字面量而非在 kernel
# 里查 finfo：Triton JIT 常量折叠需要 Python 端就是数值。
_FP8_MAX = 448.0
_FP8_MAX_TL = tl.constexpr(_FP8_MAX)


# 配置表覆盖运行时 shape；数值正确性不依赖某个固定配置被选中。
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

    # 全零行：q 全 0、scale 取 1.0，避免 epsilon 在低精度下溢成 0。
    scale = tl.where(absmax == 0.0, 1.0, absmax / _FP8_MAX_TL)
    tl.store(scale_ptr + row, scale)

    # 第二遍：乘以 scale 的倒数而不是逐元素除法——除法在 SM 上比乘法贵得多，
    # 一行只算一次倒数，引入的误差远小于 1 LSB。
    # absmax 为 Inf 时 scale=Inf、inv_scale=0，Inf 元素自身会在下面被显式绕开。
    inv_scale = 1.0 / scale
    # scale 小到 FP32 倒数溢出成 inf 时（BF16 subnormal 行，absmax ~1e-38）：vals*inf 把
    # 小值放大到满幅，0*inf 产生的 NaN 又被 clamp 折成 -448。条件是逐行标量，分支对整个
    # program 一致，正常行不承担除法开销；口径与 CUDA 的 quant_ratio 一致。
    reciprocal_ok = inv_scale < float("inf")
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        vals = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)

        if reciprocal_ok:
            scaled = vals * inv_scale
        else:
            scaled = vals / scale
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
