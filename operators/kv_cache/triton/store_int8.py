"""INT8 写入的兼容导入入口，具体实现位于 ``store_per_token_head.py``。
FP8 调用方必须使用泛化入口，不能经由此模块路由。"""

from .store_per_token_head import (
    KV_SCALE_MIN,
    SCORE_EPS,
    quantize_and_scatter_int8,
)

__all__ = ["KV_SCALE_MIN", "SCORE_EPS", "quantize_and_scatter_int8"]
