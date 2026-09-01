"""Qwen3.5 Gated DeltaNet 的手写 CUDA backend。"""

from .kernel import (
    causal_conv_update_packed,
    causal_conv_update_qkv,
    gated_rmsnorm_quantized,
    gated_rmsnorm_quantized_fp8,
    gdn_decode_core_gated_norm_kernel_attributes,
    gdn_decode_core_gated_norm_packed,
    gdn_decode_core_kernel_attributes,
    gdn_decode_core_packed,
    gdn_decode_core_quant_prep_kernel_attributes,
    gdn_decode_core_quantized_fp8_packed,
    gdn_decode_core_quantized_packed,
    load_extension,
)

__all__ = [
    "causal_conv_update_packed",
    "causal_conv_update_qkv",
    "gated_rmsnorm_quantized",
    "gated_rmsnorm_quantized_fp8",
    "gdn_decode_core_gated_norm_kernel_attributes",
    "gdn_decode_core_gated_norm_packed",
    "gdn_decode_core_kernel_attributes",
    "gdn_decode_core_packed",
    "gdn_decode_core_quant_prep_kernel_attributes",
    "gdn_decode_core_quantized_fp8_packed",
    "gdn_decode_core_quantized_packed",
    "load_extension",
]
