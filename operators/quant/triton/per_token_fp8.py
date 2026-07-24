"""兼容导入路径：FP8 per-token 量化已与 INT8 合并到 ``per_token.py``（``QUANT_FP8`` constexpr）。"""

from .per_token import _FP8_MAX, fp8_quant_per_token

__all__ = ["_FP8_MAX", "fp8_quant_per_token"]
