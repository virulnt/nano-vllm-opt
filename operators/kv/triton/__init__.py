"""KV cache 的 Triton store/dequant backend。"""

from .materialize_quantized import materialize_paged_quantized_kv as materialize_paged_quantized_kv
from .store_fp16 import store_kvcache
from .store_per_token_head import (
    quantize_and_scatter_int8,
    quantize_and_scatter_per_token_head,
)

# materialize_paged_quantized_kv 仅供测试和调试显式导入，不导出给引擎。
# 生产 flash-attn prefill 使用 CUDA 版本。
__all__ = [
    "store_kvcache",
    "quantize_and_scatter_int8",
    "quantize_and_scatter_per_token_head",
]
