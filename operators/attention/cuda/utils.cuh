// 本地 CuTe attention 模板共用的 warp XOR 归约辅助函数，不承载上游 kernel 或调度逻辑。
// 每个调用者在单个 warp 内映射并同步；不支持跨 warp/CTA 归约。
#pragma once

#include <cuda_runtime.h>
namespace mfa {

template <typename T, int THREADS>
__device__ __forceinline__ T warp_reduce_sum(T x) {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4 || THREADS == 2);

    for (int offset = THREADS / 2; offset > 0; offset /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
};

template <typename T, int THREADS>
__device__ __forceinline__ T warp_reduce_max(T x) {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4 || THREADS == 2);

    for (int offset = THREADS / 2; offset > 0; offset /= 2) {
        x = max(x, __shfl_xor_sync(0xffffffff, x, offset));
    }
    return x;
}

}  // namespace mfa
