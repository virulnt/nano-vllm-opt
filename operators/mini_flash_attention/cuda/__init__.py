"""native CUDA backend：CuTe FlashAttention（FP16/BF16）+ 原生 CUDA 融合量化 decode
（INT8，T9/T10/T11）。两条实现完全独立编译单元，共用同一个 extension 与 Python
包装模块，见 `kernel.py` 与 `paged_decode_quantized.cu` 文件头的边界说明。

顶层只导出符号，不在 import 时加载或编译 extension——CPU-only 环境、pytest 收集阶段和
`compileall` 都不应该触发 nvcc。第一次调用 kernel 时才构建（见 `kernel.py`）。
"""

from .kernel import (
    cutlass_include_dir,
    flash_attn_func_cuda,
    flash_attn_varlen_func_cuda,
    flash_attn_with_kvcache_cuda,
    load_extension,
    paged_prefill_quantized_cuda,
    paged_decode_quantized_cuda,
    paged_decode_quantized_cuda_auto,
    paged_decode_quantized_fp8_cuda,
    paged_decode_quantized_fp8_cuda_auto,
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
