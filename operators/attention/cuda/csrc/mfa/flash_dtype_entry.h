#pragma once

#include "mfa/flash.h"

namespace mfa {

// 按 Element 分 TU 的内部入口。上游把 dtype / head_dim / varlen / split 的全部 switch
// 塞在同一个 flash.cu 里，加上本仓库新增的 paged kBlockN 特化后单个 TU 要实例化数十个
// CuTe kernel，串行编译是构建时间的主要来源。这里按 dtype 与 prefill/decode 拆成四个
// TU，让 ninja 并行编译；public 入口仍只有 flash.h 里那两个函数。
template <typename Element>
void run_prefill_dtype(const ForwardParams& params, cudaStream_t stream);

template <typename Element>
void run_decode_dtype(const ForwardParams& params, cudaStream_t stream);

} // namespace mfa
