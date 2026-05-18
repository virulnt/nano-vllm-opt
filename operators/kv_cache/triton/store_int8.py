"""INT8 写入兼容入口。

实际的 per-token-per-head 8-bit 写入实现位于 ``store_per_token_head.py``；本模块仅保留
既有 INT8 import 路径，避免 operator-local benchmark 与历史测试因文件改名断裂。FP8 调用方
必须导入泛化入口，不得把 FP8 storage 送进这里。
"""

from .store_per_token_head import (
    KV_SCALE_MIN,
    SCORE_EPS,
    quantize_and_scatter_int8,
)

__all__ = ["KV_SCALE_MIN", "SCORE_EPS", "quantize_and_scatter_int8"]
