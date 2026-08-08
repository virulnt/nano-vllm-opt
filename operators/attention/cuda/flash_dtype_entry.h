#pragma once

#include "flash.h"

namespace mfa {

// 按 dtype 和 prefill/decode 拆成四个编译单元，供 ninja 并行编译 CuTe 模板。
// 对外入口仍是 flash.h 中的两个函数。
template <typename Element>
void run_prefill_dtype(const ForwardParams &params, cudaStream_t stream);

template <typename Element>
void run_decode_dtype(const ForwardParams &params, cudaStream_t stream);

}  // namespace mfa
