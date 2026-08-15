"""GDN 检查点递归状态 INT8 / FP8 量化的 Triton jit helper：每（层，头，v）列沿 K 归约一个 FP32 缩放因子。

舍入与 KV 的 per-token-head 量化（``operators/kv/triton/store_per_token_head.py``）同一套：``div.rn``、
缩放因子下限、非有限列写 0 负载与 1.0 缩放因子；INT8 为 round-half-up，FP8 钳位到 ±448 后按 RTNE 转
E4M3FN。数学 oracle 见 ``operators/recurrent/gdn/pytorch/checkpoint_quant.py``，引擎的独立编解码是 CUDA
实现（``operators/recurrent/gdn/cuda/checkpoint_quant.cu``），三者逐位一致。
"""

import triton
import triton.language as tl

from operators.common.triton_ops import div_rn_f32
from operators.recurrent.gdn.checkpoint_contracts import GDN_CKPT_FP8_QMAX, GDN_CKPT_QMAX, GDN_CKPT_SCALE_MIN

_INT8_QMAX = tl.constexpr(GDN_CKPT_QMAX)
_FP8_QMAX = tl.constexpr(GDN_CKPT_FP8_QMAX)
_SCALE_MIN = tl.constexpr(GDN_CKPT_SCALE_MIN)


# 以下三个 jit helper 是 Triton 侧唯一的量化语义实现（原供已删除的 FLA 分块导出旁路使用，现仅保留
# 作 Triton 参照；生产路径用 CUDA checkpoint_quant.cu）。输入块形状为 (行, BV)，行对应 K；FP8 为 constexpr，选负载格式。
@triton.jit
def column_absmax(x, mask):
    """沿 axis 0 的列 absmax；``tl.max`` 会忽略 NaN，所以非有限元素先换成 +inf 再参与归约。"""
    magnitude = tl.abs(x)
    nonfinite = (x != x) | (magnitude == float("inf"))
    return tl.max(tl.where(mask, tl.where(nonfinite, float("inf"), magnitude), 0.0), axis=0)


@triton.jit
def column_scale(amax, FP8: tl.constexpr):
    """列缩放因子与 invalid 标记：非有限列取 1.0，其余为 ``max(div_rn(amax, qmax), 下限)``。"""
    invalid = amax == float("inf")
    if FP8:
        scale = tl.where(invalid, 1.0, tl.maximum(div_rn_f32(amax, _FP8_QMAX), _SCALE_MIN))
    else:
        scale = tl.where(invalid, 1.0, tl.maximum(div_rn_f32(amax, _INT8_QMAX), _SCALE_MIN))
    return scale, invalid


@triton.jit
def quantize_columns(x, scale, invalid, FP8: tl.constexpr):
    """量化 (行, BV) 块：INT8 round-half-up，FP8 钳位后 RTNE 转 E4M3FN；非有限列负载写 0。"""
    normalized = div_rn_f32(x, tl.broadcast_to(scale[None, :], x.shape))
    if FP8:
        payload = tl.clamp(normalized, -_FP8_QMAX, _FP8_QMAX)
        payload = tl.where(invalid[None, :], 0.0, payload).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    else:
        payload = tl.clamp(tl.floor(normalized + 0.5), -_INT8_QMAX, _INT8_QMAX)
        payload = tl.where(invalid[None, :], 0.0, payload).to(tl.int8)
    return payload
