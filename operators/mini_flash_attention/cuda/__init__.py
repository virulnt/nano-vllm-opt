"""CuTe FP16/BF16 attention 与原生 INT8/FP8 量化 paged-attention CUDA backend 的符号导出。
Import 不加载或编译 extension，首次调用时构建；不支持的路径由 wrapper 显式拒绝。"""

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
