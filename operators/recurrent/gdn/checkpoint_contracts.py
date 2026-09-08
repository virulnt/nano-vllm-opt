"""GDN 前缀检查点的存储格式契约：各格式的字段、每槽形状与 INT8 量化常量；不依赖引擎或 kernel。

只量化递归状态；卷积状态在两种格式下都按模型 dtype 原样存。INT8 负载与缩放因子、卷积状态属于同一个
槽位身份，由引擎侧按同一字段表分配 GPU 池、host 池与 staging。
"""

import torch

CHECKPOINT_DTYPES = ("fp32", "int8")

GDN_CKPT_QMAX = 127.0
# 每（层，头，v）列的缩放因子下限：数值与 KV 的 KV_SCALE_MIN 相同，单独立常量以便两者分别调整。
GDN_CKPT_SCALE_MIN = 1e-6


def checkpoint_fields(
    dtype: str,
    num_layers: int,
    conv_dim: int,
    conv_kernel: int,
    value_heads: int,
    key_dim: int,
    value_dim: int,
    conv_dtype: torch.dtype,
) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
    """返回 ``(字段名, 每槽形状, dtype)``；每槽形状以层维开头，槽维位置由分配方决定。

    Raises:
        ValueError: ``dtype`` 不在 ``CHECKPOINT_DTYPES`` 内。
    """
    conv = ("conv_states", (num_layers, conv_dim, conv_kernel), conv_dtype)
    state_shape = (num_layers, value_heads, key_dim, value_dim)
    if dtype == "fp32":
        return conv, ("recurrent_states", state_shape, torch.float32)
    if dtype == "int8":
        return (
            conv,
            ("recurrent_q", state_shape, torch.int8),
            # 沿 K 归约：每（层，头，v 通道）一个缩放因子。
            ("recurrent_scale", (num_layers, value_heads, value_dim), torch.float32),
        )
    raise ValueError(f"GDN 检查点格式必须是 {CHECKPOINT_DTYPES} 之一，实际 {dtype!r}")
