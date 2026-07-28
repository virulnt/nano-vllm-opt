"""KV cache 的 Triton store/dequant backend。"""

from .materialize_quantized import materialize_paged_quantized_kv as materialize_paged_quantized_kv
from .store_fp16 import store_kvcache
from .store_per_token_head import (
    quantize_and_scatter_int8,
    quantize_and_scatter_per_token_head,
)

# materialize_paged_quantized_kv 刻意不进 __all__：它只是「先物化再走原精度 attention」的
# 对照基线（见 materialize_quantized.py 模块 docstring），不进生产推理路径。只允许
# benchmark、正确性对照与调试代码显式 import 该符号；myvllm/** 不得引用它，由
# tests/engine/kv_cache/test_kv_backend.py 的静态检查断言守住。
__all__ = [
    "store_kvcache",
    "quantize_and_scatter_int8",
    "quantize_and_scatter_per_token_head",
]
