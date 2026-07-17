"""CuTe attention、量化 paged-attention 与 Qwen3 Q/K preprocess CUDA backend 的符号导出。
Import 不加载或编译 extension；Q/K preprocess 保持独立的轻量 extension，首次调用时才构建。"""

from .qk_norm_rope_store import fused_qk_norm_rope_quant_store
from .kernel import (
    cutlass_include_dir,
    flash_attn_func_cuda,
    flash_attn_varlen_func_cuda,
    flash_attn_with_kvcache_cuda,
    load_extension,
    paged_decode_quantized_cuda,
    paged_decode_quantized_cuda_auto,
    paged_decode_quantized_fp8_cuda,
    paged_decode_quantized_fp8_cuda_auto,
    paged_prefill_quantized_cuda,
)

__all__ = [
    "fused_qk_norm_rope_quant_store",
    "flash_attn_func_cuda",
    "flash_attn_varlen_func_cuda",
    "flash_attn_with_kvcache_cuda",
    "paged_prefill_quantized_cuda",
    "paged_decode_quantized_cuda",
    "paged_decode_quantized_cuda_auto",
    "paged_decode_quantized_fp8_cuda",
    "paged_decode_quantized_fp8_cuda_auto",
    "cutlass_include_dir",
    "load_extension",
]
