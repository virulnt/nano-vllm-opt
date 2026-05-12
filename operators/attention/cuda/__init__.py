"""native CUDA/CuTe attention backend。

顶层只导出符号，不在 import 时加载或编译 extension——CPU-only 环境、pytest 收集阶段和
`compileall` 都不应该触发 nvcc。第一次调用 kernel 时才构建（见 `kernel.py`）。
"""

from .kernel import (
    cutlass_include_dir,
    flash_attn_func_cuda,
    flash_attn_varlen_func_cuda,
    flash_attn_with_kvcache_cuda,
    load_extension,
)

__all__ = [
    "flash_attn_func_cuda",
    "flash_attn_varlen_func_cuda",
    "flash_attn_with_kvcache_cuda",
    "cutlass_include_dir",
    "load_extension",
]
