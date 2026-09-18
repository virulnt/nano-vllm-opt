"""GDN 前缀检查点的存储格式契约：各格式的字段、每槽形状与 8-bit 量化常量；不依赖引擎或 kernel。

只量化递归状态；卷积状态在各格式下都按模型 dtype 原样存。8-bit 负载（INT8 或 FP8 E4M3FN）与缩放因子、
卷积状态属于同一个槽位身份，由引擎侧按同一字段表分配 GPU 池、host 池与 staging。
"""

import torch

CHECKPOINT_DTYPES = ("fp32", "int8", "fp8")
# 带「负载 + 每（层，头，v）列缩放因子」字段表的格式；两者只差负载 dtype 与 qmax。
QUANTIZED_CHECKPOINT_DTYPES = ("int8", "fp8")

GDN_CKPT_QMAX = 127.0
# E4M3FN 最大有限值；FP8 没有 Inf 编码，量化前钳位到 ±448（同 FP8 KV）。
GDN_CKPT_FP8_QMAX = 448.0
# 每（层，头，v）列的缩放因子下限：数值与 KV 的 KV_SCALE_MIN 相同，单独立常量以便两者分别调整。
GDN_CKPT_SCALE_MIN = 1e-6

_PAYLOAD_DTYPES = {"int8": torch.int8, "fp8": torch.float8_e4m3fn}


def checkpoint_payload_dtype(dtype: str) -> torch.dtype:
    """量化格式 ``dtype`` 的递归状态负载 dtype。

    Raises:
        ValueError: ``dtype`` 不在 ``QUANTIZED_CHECKPOINT_DTYPES`` 内。
    """
    if dtype not in _PAYLOAD_DTYPES:
        raise ValueError(f"GDN 量化状态格式必须是 {QUANTIZED_CHECKPOINT_DTYPES} 之一，实际 {dtype!r}")
    return _PAYLOAD_DTYPES[dtype]


def state_qmax(payload_dtype: torch.dtype) -> float:
    """按负载 dtype 取量化上界：int8 为 127，float8_e4m3fn 为 448。

    Raises:
        TypeError: 负载既不是 int8 也不是 float8_e4m3fn。
    """
    if payload_dtype == torch.int8:
        return GDN_CKPT_QMAX
    if payload_dtype == torch.float8_e4m3fn:
        return GDN_CKPT_FP8_QMAX
    raise TypeError(f"GDN 量化状态负载必须是 int8 或 float8_e4m3fn，实际 {payload_dtype}")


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
    if dtype in QUANTIZED_CHECKPOINT_DTYPES:
        return (
            conv,
            ("recurrent_q", state_shape, checkpoint_payload_dtype(dtype)),
            # 沿 K 归约：每（层，头，v 通道）一个缩放因子。
            ("recurrent_scale", (num_layers, value_heads, value_dim), torch.float32),
        )
    raise ValueError(f"GDN 检查点格式必须是 {CHECKPOINT_DTYPES} 之一，实际 {dtype!r}")
