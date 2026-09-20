#pragma once

#define FP16_SWITCH(COND, ...)                     \
    [&] {                                          \
        if (COND) {                                \
            using elem_type = cutlass::half_t;     \
            return __VA_ARGS__();                  \
        } else {                                   \
            using elem_type = cutlass::bfloat16_t; \
            return __VA_ARGS__();                  \
        }                                          \
    }()

#define BOOL_SWITCH(COND, CONST_NAME, ...)            \
    [&] {                                             \
        if (COND) {                                   \
            constexpr static bool CONST_NAME = true;  \
            return __VA_ARGS__();                     \
        } else {                                      \
            constexpr static bool CONST_NAME = false; \
            return __VA_ARGS__();                     \
        }                                             \
    }()

// 原精度 K/V 每 tile 只查一次 block table，因此 tile 宽度必须整除页长。
// TILE_N 必须来自 dispatch.h 的 paged_block_n()，与 host split 划分使用同一规则。
#define PAGED_BLOCK_N_SWITCH(TILE_N, CONST_NAME, ...) \
    [&] {                                             \
        if ((TILE_N) == 64) {                         \
            constexpr static int CONST_NAME = 64;     \
            return __VA_ARGS__();                     \
        } else if ((TILE_N) == 32) {                  \
            constexpr static int CONST_NAME = 32;     \
            return __VA_ARGS__();                     \
        } else {                                      \
            constexpr static int CONST_NAME = 16;     \
            return __VA_ARGS__();                     \
        }                                             \
    }()
