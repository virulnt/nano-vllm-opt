"""Per-token INT8/FP8 量化及 producer-fused 算子（RMSNorm / SiLU·mul / attention gate 的量化输出融合）。"""

from operators.quant.contracts import SYM_MAX

__all__ = ["SYM_MAX"]
