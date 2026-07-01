"""动态 per-token INT8 激活量化（单 Triton kernel）。

替代原来的 PyTorch 算子链 `abs -> amax -> div -> clamp -> div -> round -> clamp -> cast`：
那条链每一步都要往 HBM 落一份全尺寸中间张量，而这里每行由一个 program 负责，absmax
归约、scale 计算、舍入与 INT8 写回全在寄存器里完成，只向 HBM 写 `q` 和一个 FP32 scale。

两遍分块而不是一次读进寄存器：K 最大到 9728（Qwen3-4B 的 down_proj 输入），一次展开
会造成严重的寄存器压力甚至 spill。分块后第一遍求全局 absmax、第二遍量化，第二遍读到的
基本都还在 L2 里。结构参考本机 `w4a8_inference/awq_triton_int8.py` 的同名 kernel。

两处与该参考实现有意不同：

* 舍入用 `rint`（round-half-to-even）而不是 `floor(x + 0.5)`。后者对负数和 .5 的处理
  与 `torch.round` 不一致，会在参考对照里造成系统性偏差；
* 全零行的 scale 取 1.0 而不是 1e-8。1e-8 在 FP16 下直接下溢成 0，任何除以 scale 的
  下游都会炸；1.0 让整行退化成无害的恒等映射。

契约：激活 scale 是 FP32。这是对旧 FP16 activation scale 的有意升级——FP16 存不下
小 scale，而 `operators.gemm` 的 epilogue 本来就把 a_scale 提升到 FP32 再用，
不增加分支。
"""

import torch
import triton
import triton.language as tl

from .. import SYM_MAX

# @jit 函数只能读 constexpr 全局量，故给同一个值做一层 constexpr 包装
_SYM_MAX_TL = tl.constexpr(SYM_MAX)

__all__ = ["quant_per_token"]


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
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        vals = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(vals * inv_scale)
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
