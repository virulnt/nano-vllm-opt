"""Qwen3 decode Q/K Norm、RoPE 与量化 KV 分页写入融合的 native CUDA backend。

顶层只导出符号，不在 import 时编译 extension。
"""

from .kernel import fused_qk_norm_rope_quant_store, load_extension

__all__ = ["fused_qk_norm_rope_quant_store", "load_extension"]
