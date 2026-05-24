#pragma once

#define FP16_SWITCH(COND, ...)                                                                                         \
    [&] {                                                                                                              \
        if (COND) {                                                                                                    \
            using elem_type = cutlass::half_t;                                                                         \
            return __VA_ARGS__();                                                                                      \
        } else {                                                                                                       \
            using elem_type = cutlass::bfloat16_t;                                                                     \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
    }()

#define BOOL_SWITCH(COND, CONST_NAME, ...)                                                                             \
    [&] {                                                                                                              \
        if (COND) {                                                                                                    \
            constexpr static bool CONST_NAME = true;                                                                   \
            return __VA_ARGS__();                                                                                      \
        } else {                                                                                                       \
            constexpr static bool CONST_NAME = false;                                                                  \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
    }()

// paged KV 的 tile 宽度必须整除 page_block_size，否则一个 kBlockN tile 会跨越多个物理
// block，而 Key/Value 的 gmem->smem 拷贝只按一个基址 + 固定 row stride 连续读 kBlockN 行
// （prefill.cuh / decode.cuh 的 get_{k,v}_gmem_ptr 每个 tile 只解一次 block table）。
//
// 传进来的 TILE_N 必须是 dispatch.h 里 `paged_block_n()` 的返回值，不要直接传
// page_block_size：host 侧的 split 启发式也按同一个函数算 n_block 数量，两处若各自
// 编码一遍"page size → tile 宽度"的映射，改其中一个就会静默失配。
#define PAGED_BLOCK_N_SWITCH(TILE_N, CONST_NAME, ...)                                                                  \
    [&] {                                                                                                              \
        if ((TILE_N) == 64) {                                                                                          \
            constexpr static int CONST_NAME = 64;                                                                      \
            return __VA_ARGS__();                                                                                      \
        } else if ((TILE_N) == 32) {                                                                                   \
            constexpr static int CONST_NAME = 32;                                                                      \
            return __VA_ARGS__();                                                                                      \
        } else {                                                                                                       \
            constexpr static int CONST_NAME = 16;                                                                      \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
    }()

#define HEAD_DIM_SWITCH(HEADDIM, ...)                                                                                  \
    [&] {                                                                                                              \
        if (HEADDIM <= 32) {                                                                                           \
            constexpr static int kHeadDim = 32;                                                                        \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 64) {                                                                                    \
            constexpr static int kHeadDim = 64;                                                                        \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 96) {                                                                                    \
            constexpr static int kHeadDim = 96;                                                                        \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 128) {                                                                                   \
            constexpr static int kHeadDim = 128;                                                                       \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 160) {                                                                                   \
            constexpr static int kHeadDim = 160;                                                                       \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 192) {                                                                                   \
            constexpr static int kHeadDim = 192;                                                                       \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 224) {                                                                                   \
            constexpr static int kHeadDim = 224;                                                                       \
            return __VA_ARGS__();                                                                                      \
        } else if (HEADDIM <= 256) {                                                                                   \
            constexpr static int kHeadDim = 256;                                                                       \
            return __VA_ARGS__();                                                                                      \
        }                                                                                                              \
    }()
