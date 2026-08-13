#pragma once

#include <cuda_runtime.h>

#include <cfloat>

// 归约实现按 family 各自持有一份（同 operators/fused_quant 的
// reduce.cuh 头部说明）：跨 family 共享会让任何一边改 tile 策略时都要考虑另一边。
// 本文件是 INT8/FP8 store 共用的 KV cache family 层：两档量化只需 absmax 与
// sumsq 归约（MaxOp / SumOp），以及由二者派生的驱逐分数比值（score_ratio）。

namespace nano_kv_cache {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;

/// \brief warp 内归约，结果广播给 warp 内全部 lane。
/// \tparam Op 二元归约算子，须满足结合律。
/// \param value 本线程的局部值。
/// \param op 归约算子实例。
/// \return warp 内 32 个 value 的归约结果。
///
/// 掩码固定 0xffffffff：调用方（block_reduce）保证整个 block 无分支地到达这里，
/// 尾部元素靠中性初值（identity）而不是提前 return 处理，所以 warp 恒满。
template <typename Op>
__device__ __forceinline__ float warp_reduce(float value, Op op) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = op(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/// \brief block 级归约：先 warp 内 shuffle，再由 warp 0 归约各 warp 结果并广播回全 block。
/// \tparam Op 二元归约算子，须满足结合律；本文件只用 SumOp / MaxOp。
/// \param value 本线程的局部值。
/// \param identity warp 0 归约阶段填充空槽用的中性元。
/// \param scratch 调用方提供的 shared memory，长度至少 kMaxWarps。
/// \param op 归约算子实例。
/// \return 全 block 的归约结果，每个线程拿到同一个值。
///
/// 内部含两次 __syncthreads，必须由整个 block 无分支地进入。store_int8_kernel
/// 对 key/value 各做 min/max/sumsq 三次归约（共六次），六次共用同一块 scratch——
/// 每次调用内部的两次 __syncthreads 保证下一次归约开始前，上一次的读者已经读完，
/// 覆盖 scratch 是安全的。
template <typename Op>
__device__ __forceinline__ float block_reduce(float value, float identity, float *scratch, Op op) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    value = warp_reduce(value, op);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float result = (threadIdx.x < num_warps) ? scratch[threadIdx.x] : identity;
    if (warp == 0) {
        result = warp_reduce(result, op);
        if (lane == 0) {
            scratch[0] = result;
        }
    }
    __syncthreads();
    result = scratch[0];
    __syncthreads();  // 保证所有人读完再允许下一轮覆盖 scratch
    return result;
}

/// \brief 驱逐分数 value_norm/(key_norm+eps) 的溢出安全实现，norm=absmax*rms。
/// \param key_absmax key 向量的 absmax；0 表示 key 恒零。
/// \param value_absmax value 向量的 absmax。
/// \param key_rms sqrt(Σ(k/key_absmax)²)，key_absmax<=0 时该项被 0 权重乘掉，不影响结果。
/// \param value_rms sqrt(Σ(v/value_absmax)²)，同上（value_absmax<=0 时）。
/// \param score_eps 分母下限，必须与 Triton/PyTorch oracle 使用同一常量。
/// \return 与 `value_norm/(key_norm+score_eps)` 代数等价的分数，但避免直接相乘
/// absmax*rms——bf16/fp32 极值输入下该中间量会先溢出成 inf 再参与除法，产出
/// NaN（`tests/kernels/test_store_kvcache_int8.py::test_int8_finite_bf16_extrema_produce_finite_stable_score`
/// 实测触发）。早期版本按 key_absmax 单边归一
/// （`(value_absmax/key_absmax)*rms` 之比），key_absmax 极小时该单边比值本身
/// 会越界溢出，把真实有限值（如 key_absmax=1e-38, value_absmax=1.0，真值约
/// 1.13e7）算成 inf——是比 NaN 更隐蔽的回归
/// （`test_int8_small_key_absmax_produces_finite_stable_score` 实测触发）。
/// 现按两个 absmax 中较大者 `m` 归一：两个比值 absmax/m 都落在 [0,1]，不会
/// 反向放大。key_absmax<=0（key 恒零）时 m=value_absmax、key_absmax/m=0，
/// 与旧的零 key 分支代数等价，不再需要单独分支。真值超出 FP32 值域时
/// 饱和到 FLT_MAX：score 页是持久排序元数据，有限模型输入不得留下 inf。
__device__ __forceinline__ float score_ratio(float key_absmax, float value_absmax, float key_rms, float value_rms,
                                             float score_eps) {
    const float m = fmaxf(key_absmax, value_absmax);
    if (m <= 0.0f) {
        return 0.0f;
    }
    const float key_ratio = key_absmax / m;
    const float value_ratio = value_absmax / m;
    const float score = (value_ratio * value_rms) / (key_ratio * key_rms + score_eps / m);
    return fminf(score, FLT_MAX);
}

/// \brief FP32 score 饱和原子加；有限贡献和现值不会因跨层累加溢出成 inf。
__device__ __forceinline__ void atomic_add_score(float *address, float contribution) {
    auto *bits = reinterpret_cast<unsigned int *>(address);
    unsigned int observed = *bits;
    unsigned int expected;
    do {
        expected = observed;
        const float current = __uint_as_float(expected);
        const float updated = fminf(current + contribution, FLT_MAX);
        observed = atomicCAS(bits, expected, __float_as_uint(updated));
    } while (observed != expected);
}

struct SumOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};

struct MaxOp {
    __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

}  // namespace nano_kv_cache
