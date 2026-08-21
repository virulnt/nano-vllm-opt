#pragma once

#include <algorithm>
#include <cstdint>

// FP8 warp store 的向量搬运：lane l 独占 [l*count,(l+1)*count)。
// host 检查共同对齐 -> 选 16/8/4/2 B 拷贝，不改变内容。
// count 须为 2 的幂；不满足长度或对齐条件时，调用方不能选择 warp 路径。

namespace nano_kv_cache {

/// \brief 基址、stride 字节数与 lane 字节数按位或；末尾零位给出共同对齐，最多 16 B。
inline int lane_vector_bytes(uintptr_t mask) {
    if ((mask & 15u) == 0u) return 16;
    if ((mask & 7u) == 0u) return 8;
    if ((mask & 3u) == 0u) return 4;
    if ((mask & 1u) == 0u) return 2;
    return 1;
}

/// \brief count 为 2 的幂时，整段拷贝所需的对齐字节数，最多 16 B；调用方校验 count。
inline int lane_vector_required_bytes(int count, int elem_bytes) {
    return std::min(16, count * elem_bytes);
}

/// \brief 按 16/8/4/2 B 级联拷贝 count 个 T，不改变内容。
/// count 须为 2 的幂且总长至少 2 B（不支持单字节拷贝）。
/// src/dst 均按 lane_vector_required_bytes 对齐；至少一侧是 alignas(16) 的 lane 局部数组。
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
