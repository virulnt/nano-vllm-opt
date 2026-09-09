#pragma once

#include <algorithm>
#include <cstdint>

// 为 INT8/FP8 warp store 提供 lane 局部定宽拷贝及 host 侧公共地址对齐查询。
// lane l 搬运 [l*count, (l+1)*count)；所有行基址和 lane 步长须对齐到所选 1--16 B 宽度。
// 拷贝逐字节等价；调用方必须在 count 非 2 次幂或对齐不足时拒绝 warp dispatch，helper 不作运行期降级。

namespace nano_kv_cache {

/// \brief 由地址、stride 与长度的按位或求共同保证的最大访问宽度，取 1..16 的 2 的幂。
///
/// 调用方把所有会加进地址的量（基址、各维 stride 的字节数、每 lane 的字节数）或在
/// 一起：结果的末尾零位数即所有可能地址的公共对齐位数。
inline int lane_vector_bytes(uintptr_t mask) {
    if ((mask & 15u) == 0u) return 16;
    if ((mask & 7u) == 0u) return 8;
    if ((mask & 3u) == 0u) return 4;
    if ((mask & 1u) == 0u) return 2;
    return 1;
}

/// \brief copy_lane_vector 在 count 个 T 元素上实际会用到的最宽访问，单位字节。
///
/// count 为 2 的幂时级联恰好整除，只会用到这一个宽度；因此调用方还须自行确认
/// `count` 是 2 的幂，否则级联会降到更窄的宽度、需求与实际不再是同一个数。
inline int lane_vector_required_bytes(int count, int elem_bytes) {
    return std::min(16, count * elem_bytes);
}

/// \brief 把 src 起的 count 个 T 元素搬进 dst，按固定级联取最宽粒度。
/// \param dst 目标首地址；与 src 至少一侧是 lane 局部数组（alignas(16)，不构成约束）。
/// \param src 源首地址。
/// \param count 本次搬运的元素数，调用方须保证是 2 的幂且 count * sizeof(T) >= 2（级联最窄
///        一级是 2 字节，1 字节元素 count=1 时不会搬运任何数据），两侧地址都已对齐到
///        lane_vector_required_bytes(count, sizeof(T))。
///
/// 各宽度分支搬运的字节完全相同，只是访问粒度不同，因此结果逐位相等；宽度级联不是
/// "kernel 不可用时的 fallback"，不改变任何数值语义。
template <typename T>
__device__ __forceinline__ void copy_lane_vector(T *dst, const T *src, int count) {
    constexpr int kPerU4 = 16 / static_cast<int>(sizeof(T));
    constexpr int kPerU2 = 8 / static_cast<int>(sizeof(T));
    constexpr int kPerU32 = 4 / static_cast<int>(sizeof(T));
    constexpr int kPerU16 = 2 / static_cast<int>(sizeof(T));
    char *out = reinterpret_cast<char *>(dst);
    const char *in = reinterpret_cast<const char *>(src);

    int i = 0;
    for (; i + kPerU4 <= count; i += kPerU4) {
        *reinterpret_cast<uint4 *>(out + i * sizeof(T)) = *reinterpret_cast<const uint4 *>(in + i * sizeof(T));
    }
    if (i + kPerU2 <= count) {
        *reinterpret_cast<uint2 *>(out + i * sizeof(T)) = *reinterpret_cast<const uint2 *>(in + i * sizeof(T));
        i += kPerU2;
    }
    if (i + kPerU32 <= count) {
        *reinterpret_cast<uint32_t *>(out + i * sizeof(T)) = *reinterpret_cast<const uint32_t *>(in + i * sizeof(T));
        i += kPerU32;
    }
    if (kPerU16 >= 1 && i + kPerU16 <= count) {
        *reinterpret_cast<uint16_t *>(out + i * sizeof(T)) = *reinterpret_cast<const uint16_t *>(in + i * sizeof(T));
    }
}

}  // namespace nano_kv_cache
