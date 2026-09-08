"""GDN 检查点递归状态的 INT8 量化与反量化：每（层，头，v）列沿 K 归约一个 FP32 缩放因子。

舍入与 KV 的 per-token-head 量化（``operators/kv/triton/store_per_token_head.py``）同一套：``div.rn``、
round-half-up、缩放因子下限、非有限列写 0 负载与 1.0 缩放因子。数学 oracle 见
``operators/recurrent/gdn/pytorch/checkpoint_quant.py``，两者逐位一致。

程序 ``(i_lh, i_v)`` 处理第 ``i_lh // HV`` 层、第 ``i_lh % HV`` 头的一段 BV 宽 V 列；整列 K 在寄存器里，
归约不跨程序。层维允许任意步长（检查点池 ``[:, slot]`` 视图），层内 ``(HV, K, V)`` 必须连续。
不在 CUDA graph 中调用；固定 BV，不 autotune。

引擎执行路径使用 CUDA 实现（``operators/recurrent/gdn/cuda/checkpoint_quant.cu``）；本实现不接入引擎，
与 CUDA 实现对同一 oracle 逐位对拍（``tests/kernels/test_gdn_checkpoint_quant.py``）。
"""

import math

import torch
import triton
import triton.language as tl

from operators.kv.triton.store_per_token_head import _div_rn_f32
from operators.recurrent.gdn.checkpoint_contracts import GDN_CKPT_QMAX, GDN_CKPT_SCALE_MIN

_QMAX = tl.constexpr(GDN_CKPT_QMAX)
_SCALE_MIN = tl.constexpr(GDN_CKPT_SCALE_MIN)
# BK = next_power_of_2(K) 覆盖整列 K（mask 补 0，不影响 absmax）；BV 固定，V 的尾段由 m_v 屏蔽。
_BV = 32


# 以下三个 jit helper 是 Triton 侧唯一的量化语义实现，独立 kernel 与分块导出旁路
# （chunk_export.py 的 EXPORT_INT8 收尾）共用。输入块形状为 (行, BV)，行对应 K。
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
    scale = tl.where(invalid, 1.0, tl.maximum(_div_rn_f32(amax, _QMAX), _SCALE_MIN))
    return scale, invalid


@triton.jit
def quantize_columns(x, scale, invalid):
    """round-half-up 量化 (行, BV) 块；非有限列负载写 0。"""
    normalized = _div_rn_f32(x, tl.broadcast_to(scale[None, :], x.shape))
    payload = tl.clamp(tl.floor(normalized + 0.5), -_QMAX, _QMAX)
    return tl.where(invalid[None, :], 0.0, payload).to(tl.int8)


@triton.jit
def _quantize_state_kernel(
    src,  # (L, HV, K, V):(src_layer_stride, K*V, V, 1)     FP32
    q,  # (L, HV, K, V):(q_layer_stride, K*V, V, 1)         int8
    scale,  # (L, HV, V):(scale_layer_stride, V, 1)         FP32
    src_layer_stride,
    q_layer_stride,
    scale_layer_stride,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_lh = tl.program_id(0)
    i_v = tl.program_id(1)
    i_l = (i_lh // HV).to(tl.int64)
    i_h = i_lh % HV
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    mask = (o_k[:, None] < K) & m_v[None, :]
    offsets = i_h * K * V + o_k[:, None] * V + o_v[None, :]
    x = tl.load(src + i_l * src_layer_stride + offsets, mask=mask, other=0.0)

    # 阶段 1: 沿 K 归约每列 absmax 并求缩放因子。
    scales, invalid = column_scale(column_absmax(x, mask))

    # 阶段 2: 量化写回。
    tl.store(q + i_l * q_layer_stride + offsets, quantize_columns(x, scales, invalid), mask=mask)
    tl.store(scale + i_l * scale_layer_stride + i_h * V + o_v, scales, mask=m_v)


@triton.jit
def _dequantize_state_kernel(
    q,  # (L, HV, K, V):(q_layer_stride, K*V, V, 1)         int8
    scale,  # (L, HV, V):(scale_layer_stride, V, 1)         FP32
    dst,  # (L, HV, K, V):(dst_layer_stride, K*V, V, 1)     FP32
    q_layer_stride,
    scale_layer_stride,
    dst_layer_stride,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_lh = tl.program_id(0)
    i_v = tl.program_id(1)
    i_l = (i_lh // HV).to(tl.int64)
    i_h = i_lh % HV
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    mask = (o_k[:, None] < K) & m_v[None, :]
    offsets = i_h * K * V + o_k[:, None] * V + o_v[None, :]
    payload = tl.load(q + i_l * q_layer_stride + offsets, mask=mask, other=0)
    column_scale = tl.load(scale + i_l * scale_layer_stride + i_h * V + o_v, mask=m_v, other=0.0)
    tl.store(dst + i_l * dst_layer_stride + offsets, payload.to(tl.float32) * column_scale[None, :], mask=mask)


def _check_state(name: str, tensor: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    if tensor.dtype != dtype:
        raise ValueError(f"{name} 必须是 {'FP32' if dtype == torch.float32 else dtype}，实际 {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} 形状应为 {shape}，实际 {tuple(tensor.shape)}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} 必须在 CUDA 上")
    inner = shape[1:]
    expected = tuple(math.prod(inner[i + 1 :]) for i in range(len(inner)))
    if tuple(tensor.stride()[1:]) != expected:
        raise ValueError(f"{name} 层内维度必须连续，stride {tensor.stride()}")


def _launch_shape(state: torch.Tensor) -> tuple[int, int, int, int]:
    if state.dim() != 4:
        raise ValueError(f"GDN 检查点递归状态应为 (层, 头, K, V)，实际形状 {tuple(state.shape)}")
    return tuple(state.shape)


def quantize_state_into(src: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> None:
    """把 FP32 递归状态量化写入 ``q``（int8，同形状）与 ``scale``（``(层, 头, V)`` FP32）。

    Args:
        src: ``(层, 头, K, V)`` FP32，层内连续；层维可带步长。
        q: 与 ``src`` 同形状的 int8 目标。
        scale: ``(层, 头, V)`` FP32 目标。

    Raises:
        ValueError: dtype、形状、设备或层内布局不符。
    """
    layers, heads, key_dim, value_dim = _launch_shape(src)
    _check_state("src", src, torch.float32, (layers, heads, key_dim, value_dim))
    _check_state("q", q, torch.int8, (layers, heads, key_dim, value_dim))
    _check_state("scale", scale, torch.float32, (layers, heads, value_dim))
    grid = (layers * heads, triton.cdiv(value_dim, _BV))
    _quantize_state_kernel[grid](
        src,
        q,
        scale,
        src.stride(0),
        q.stride(0),
        scale.stride(0),
        HV=heads,
        K=key_dim,
        V=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=_BV,
    )


def dequantize_state_into(q: torch.Tensor, scale: torch.Tensor, dst: torch.Tensor) -> None:
    """``quantize_state_into`` 的逆，结果写入 FP32 ``dst``（形状同 ``q``）。

    Raises:
        ValueError: dtype、形状、设备或层内布局不符。
    """
    layers, heads, key_dim, value_dim = _launch_shape(q)
    _check_state("q", q, torch.int8, (layers, heads, key_dim, value_dim))
    _check_state("scale", scale, torch.float32, (layers, heads, value_dim))
    _check_state("dst", dst, torch.float32, (layers, heads, key_dim, value_dim))
    grid = (layers * heads, triton.cdiv(value_dim, _BV))
    _dequantize_state_kernel[grid](
        q,
        scale,
        dst,
        q.stride(0),
        scale.stride(0),
        dst.stride(0),
        HV=heads,
        K=key_dim,
        V=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=_BV,
    )
