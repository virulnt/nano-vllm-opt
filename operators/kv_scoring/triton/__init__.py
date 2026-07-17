"""驱逐分数页的 Triton backend：原精度 K/V 独立归约，量化路径复用 kv 融合写核的分数分支。"""

from .store_fp16_score import store_fp16_score
from .store_per_token_head import quantize_and_scatter_per_token_head_with_score

__all__ = ["store_fp16_score", "quantize_and_scatter_per_token_head_with_score"]
