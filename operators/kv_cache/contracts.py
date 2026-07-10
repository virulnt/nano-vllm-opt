"""KV Cache 的后端中立量化契约，不依赖引擎或 kernel 实现。"""

from enum import Enum

import torch


class KVQuantMode(Enum):
    """KV payload 的存储与量化语义。"""

    NONE = 0
    INT8_PER_TOKEN_HEAD = 1
    FP8_PER_TOKEN_HEAD = 2


def payload_dtype(mode: KVQuantMode, model_dtype: torch.dtype) -> torch.dtype:
    """返回该模式下 KV payload 的存储 dtype。"""
    if mode is KVQuantMode.NONE:
        return model_dtype
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        return torch.int8
    return torch.float8_e4m3fn


def quant_bounds(mode: KVQuantMode) -> tuple[float, float]:
    """返回写入 scale-only payload 的逻辑钳位区间。"""
    if mode is KVQuantMode.NONE:
        raise ValueError("原精度 KV 没有量化边界")
    if mode is KVQuantMode.INT8_PER_TOKEN_HEAD:
        qmax = float(torch.iinfo(torch.int8).max)
        return -qmax, qmax
    info = torch.finfo(torch.float8_e4m3fn)
    return -float(info.max), float(info.max)


def has_scale_cache(mode: KVQuantMode) -> bool:
    """该模式是否需要与 payload 同生命周期的缩放页。"""
    return mode is not KVQuantMode.NONE


# 驱逐分数 ‖V‖₂/(‖K‖₂+ε) 的分母下限。
SCORE_EPS = 1e-6
# per-token-per-head scale 下限；极小向量钳位后 payload 收敛到 0。
KV_SCALE_MIN = 1e-6

__all__ = [
    "KV_SCALE_MIN",
    "KVQuantMode",
    "SCORE_EPS",
    "has_scale_cache",
    "payload_dtype",
    "quant_bounds",
]
