// CuTe FP16/BF16 attention 的按 dtype 公共分派入口。
// 模板实例化位于独立 translation unit；量化 paged 路径不经过此文件。
#include <cutlass/numeric_types.h>
#include "flash.h"
#include "flash_dtype_entry.h"
#include "static_switch.h"

namespace mfa {

// 公共入口只做 dtype 分发；head_dim / varlen / split / paged-kBlockN 的实例化在按 dtype
// 拆分的 TU 内完成（见 flash_dtype_entry.h）。
void run_flash_attention_forward(ForwardParams &params, cudaStream_t stream) {
    FP16_SWITCH(!params.is_bf16, [&] { run_prefill_dtype<elem_type>(params, stream); });
}

void run_flash_attention_with_kv_cache(ForwardParams &params, cudaStream_t stream) {
    FP16_SWITCH(!params.is_bf16, [&] { run_decode_dtype<elem_type>(params, stream); });
}

}  // namespace mfa
