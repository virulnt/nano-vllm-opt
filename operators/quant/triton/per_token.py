"""单 Triton kernel 对最后一维执行动态 per-token 对称 INT8 量化，每个 program 产出一行 int8 payload 与 FP32 scale。

两遍分块先归约 absmax 再量化；使用 round-half-to-even，零行 scale 固定为 1.0。
"""

import torch
import triton
import triton.language as tl

from .. import SYM_MAX

# @jit 函数只能读 constexpr 全局量，故给同一个值做一层 constexpr 包装
_SYM_MAX_TL = tl.constexpr(SYM_MAX)

__all__ = ["quant_per_token"]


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
def _per_token_quant_int8_kernel(
    x_ptr, q_ptr, scale_ptr,
    K,
    stride_xm, stride_qm,
    BLOCK_K: tl.constexpr,
):
    """每个 program 处理一行（一个 token）。K 维要求连续，故只按元素序偏移。"""
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_xm
    q_row = q_ptr + row * stride_qm

    # 第一遍：分块求整行 absmax。累加器显式用 FP32，避免 BF16 输入下丢精度
    absmax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        vals = tl.load(x_row + offs, mask=offs < K, other=0.0).to(tl.float32)
        absmax = tl.maximum(absmax, tl.max(tl.abs(vals)))

    # 全零行：q 全 0、scale 取 1.0（见模块 docstring）
    scale = tl.where(absmax == 0.0, 1.0, absmax / _SYM_MAX_TL)
    tl.store(scale_ptr + row, scale)

    # 第二遍：乘以 scale 的倒数而不是逐元素除法——除法在 SM 上比乘法贵得多，
    # 而这里一行只算一次倒数，引入的误差远小于 1 LSB
    inv_scale = 1.0 / scale
    # scale 小到 FP32 倒数溢出成 inf 时（BF16 subnormal 行，absmax ~1e-38）：vals*inf 把
    # 小值放大到满幅，0*inf 产生的 NaN 又被 clamp 折成 -127。条件是逐行标量，分支对整个
    # program 一致，正常行不承担除法开销；口径与 CUDA 的 quant_ratio 一致。
    reciprocal_ok = inv_scale < float("inf")
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        vals = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        if reciprocal_ok:
            ratio = vals * inv_scale
        else:
            ratio = vals / scale
        q = tl.extra.cuda.libdevice.rint(ratio)
        q = tl.clamp(q, -_SYM_MAX_TL, _SYM_MAX_TL)
        tl.store(q_row + offs, q.to(tl.int8), mask=mask)


def quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """per-token 动态对称 INT8 量化 -> (int8 同 shape, fp32 scale 为前导维)。

    支持任意前导维：内部展平成 `[M, K]`，`q` 恢复原 shape、`scale` 恢复 `x.shape[:-1]`。
    Linear 热路径传进来的本来就是二维，高维支持是给 RMSNorm 与独立测试用的。

    全程无 `.item()` / `.tolist()` / host 分支，可被 CUDA graph 捕获。
    """
    assert x.is_cuda, "per-token 量化只在 GPU 上做"
    assert x.dtype in (torch.float16, torch.bfloat16), f"只支持 FP16/BF16 激活，收到 {x.dtype}"
    # K 维不连续时按元素序偏移会取到错误的元素，且没有任何运行期迹象，必须挡在门口
    assert x.stride(-1) == 1, "最后一维必须连续；请先 .contiguous()"

    k = x.shape[-1]
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    q = torch.empty_like(x_2d, dtype=torch.int8)
    scale = torch.empty(m, device=x.device, dtype=torch.float32)
    if m == 0:
        return q.reshape(x.shape), scale.reshape(x.shape[:-1])

    _per_token_quant_int8_kernel[(m,)](
        x_2d, q, scale,
        k,
        x_2d.stride(0), q.stride(0),
    )
    return q.reshape(x.shape), scale.reshape(x.shape[:-1])
