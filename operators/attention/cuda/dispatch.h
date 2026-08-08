#pragma once

#include <c10/util/Exception.h>
#include "static_switch.h"

namespace mfa {

// 只实例化 head_dim=64/128/256，减少模板编译量；其它值报错。
// D=256、tile=64x64 时 Q/K/V 共占 96 KiB smem，sm_89 每 SM 只能驻留一个 CTA。
#define MFA_HEAD_DIM_SWITCH(HEADDIM, ...)                                                                    \
    [&] {                                                                                                    \
        if ((HEADDIM) == 64) {                                                                               \
            constexpr static int kHeadDim = 64;                                                              \
            return __VA_ARGS__();                                                                            \
        } else if ((HEADDIM) == 128) {                                                                       \
            constexpr static int kHeadDim = 128;                                                             \
            return __VA_ARGS__();                                                                            \
        } else if ((HEADDIM) == 256) {                                                                       \
            constexpr static int kHeadDim = 256;                                                             \
            return __VA_ARGS__();                                                                            \
        } else {                                                                                             \
            TORCH_CHECK(false, "operators.attention.cuda: head_dim must be 64, 128 or 256, got ", \
                        (HEADDIM));                                                                          \
        }                                                                                                    \
    }()

// 供 host 侧计算 n_block 数量用：必须与 kernel 实际实例化的 kBlockN 一致，否则
// split-KV 的 num_splits 启发式会按错误的 block 数切分。
inline int paged_block_n(int page_block_size) {
    if (page_block_size >= 64) {
        return 64;
    }
    return page_block_size == 32 ? 32 : 16;
}

}  // namespace mfa
