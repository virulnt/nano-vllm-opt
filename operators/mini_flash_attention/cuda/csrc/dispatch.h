#pragma once

#include "static_switch.h"
#include <c10/util/Exception.h>

namespace mfa {

// nano-vLLM 主线只用 head_dim 64 / 128（Qwen3-4B 是 128）。上游 HEAD_DIM_SWITCH 覆盖
// 32~256 共 8 档，配合 dtype / varlen / paged-BlockN 的组合会让 CuTe 模板实例化数量与
// 编译时间成倍上升，因此这里显式收窄到两档。其余 head_dim 在 wrapper 处报错而不是
// 悄悄走近似档位——静默 fallback 会让 correctness 结论失真。
#define MFA_HEAD_DIM_SWITCH(HEADDIM, ...)                                                                              \
    [&] {                                                                                                              \
        if ((HEADDIM) == 64) {                                                                                         \
            constexpr static int kHeadDim = 64;                                                                        \
            return __VA_ARGS__();                                                                                      \
        } else if ((HEADDIM) == 128) {                                                                                 \
            constexpr static int kHeadDim = 128;                                                                       \
            return __VA_ARGS__();                                                                                      \
        } else {                                                                                                       \
            TORCH_CHECK(false, "operators.mini_flash_attention.cuda: head_dim must be 64 or 128, got ", (HEADDIM));                \
        }                                                                                                              \
    }()

// 供 host 侧计算 n_block 数量用：必须与 kernel 实际实例化的 kBlockN 一致，否则
// split-KV 的 num_splits 启发式会按错误的 block 数切分。
inline int paged_block_n(int page_block_size) {
    if (page_block_size >= 64) {
        return 64;
    }
    return page_block_size == 32 ? 32 : 16;
}

} // namespace mfa
