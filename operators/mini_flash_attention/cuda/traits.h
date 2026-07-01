#pragma once

#include <bit>
#include <cute/arch/mma_sm80.hpp>
#include <cute/layout.hpp>
#include <cute/swizzle.hpp>
#include <cute/tensor.hpp>

namespace mfa {

template <typename Element_, int kHeadDim_, int kBlockM_, int kBlockN_, int kNWarps_, bool IsVarlen_ = false>
struct ForwardKernelTraits {
    using Element = Element_;
    using ElementAccum = float;
    using index_t = int64_t;

    using MMA = std::conditional_t<std::is_same_v<Element, cutlass::half_t>, cute::SM80_16x8x16_F32F16F16F32_TN,
                                   cute::SM80_16x8x16_F32BF16BF16F32_TN>;

    static constexpr bool CpAsyncSupported = true;
    static constexpr bool is_varlen = IsVarlen_;

    static constexpr int kNWarps = kNWarps_;
    static constexpr int kNThreads = kNWarps * 32;
    static constexpr int kBlockSize = kNThreads;

    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kHeadDim = kHeadDim_;
    static_assert(kHeadDim % 32 == 0);
    static_assert(kBlockM == kNWarps * 16);  // 每个 warp 处理 16 行

    // Swizzle<BBits, MBase, SShift>. 按 head_dim 对应的行字节数选模式,
    // 使 shared memory 访问避免 bank conflict.
    using SmemSwizzle =
        std::conditional_t<kHeadDim <= 64, cute::Swizzle<3, 3, 3>,  // head_dim=32,64: 行宽 64-128 bytes
                           std::conditional_t<kHeadDim == 128, cute::Swizzle<3, 3, 4>,  // head_dim=128: 行宽 256 bytes
                                              cute::Swizzle<3, 3, 5>  // head_dim>=256: 行宽至少 512 bytes
                                              > >;
};

}  // namespace mfa
