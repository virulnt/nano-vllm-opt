"""GDN 检查点递归状态 INT8 量化的 Triton jit helper：每（层，头，v）列沿 K 归约一个 FP32 缩放因子。

舍入与 KV 的 per-token-head 量化（``operators/kv/triton/store_per_token_head.py``）同一套：``div.rn``、
round-half-up、缩放因子下限、非有限列写 0 负载与 1.0 缩放因子。数学 oracle 见
``operators/recurrent/gdn/pytorch/checkpoint_quant.py``，引擎的独立编解码是 CUDA 实现
（``operators/recurrent/gdn/cuda/checkpoint_quant.cu``），三者逐位一致。
"""

import triton
import triton.language as tl

from operators.common.triton_ops import div_rn_f32
from operators.recurrent.gdn.checkpoint_contracts import GDN_CKPT_QMAX, GDN_CKPT_SCALE_MIN

_QMAX = tl.constexpr(GDN_CKPT_QMAX)
_SCALE_MIN = tl.constexpr(GDN_CKPT_SCALE_MIN)


# 以下三个 jit helper 是 Triton 侧唯一的量化语义实现，供分块导出旁路（chunk_export.py 的
# EXPORT_INT8 收尾）使用。输入块形状为 (行, BV)，行对应 K。
@triton.jit
def column_absmax(x, mask):
    """沿 axis 0 的列 absmax；``tl.max`` 会忽略 NaN，所以非有限元素先换成 +inf 再参与归约。"""
    magnitude = tl.abs(x)
    nonfinite = (x != x) | (magnitude == float("inf"))
    return tl.max(tl.where(mask, tl.where(nonfinite, float("inf"), magnitude), 0.0), axis=0)


@triton.jit
def column_scale(amax):
    """列缩放因子与 invalid 标记：非有限列取 1.0，其余为 ``max(div_rn(amax, 127), 下限)``。"""
    invalid = amax == float("inf")
    scale = tl.where(invalid, 1.0, tl.maximum(div_rn_f32(amax, _QMAX), _SCALE_MIN))
    return scale, invalid


@triton.jit
def quantize_columns(x, scale, invalid):
    """round-half-up 量化 (行, BV) 块；非有限列负载写 0。"""
    normalized = div_rn_f32(x, tl.broadcast_to(scale[None, :], x.shape))
    payload = tl.clamp(tl.floor(normalized + 0.5), -_QMAX, _QMAX)
    return tl.where(invalid[None, :], 0.0, payload).to(tl.int8)

