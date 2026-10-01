// Qwen3.5 full attention 的 Q/K 预处理：每 head 1-centered RMSNorm + 部分 RoPE，一个 warp 处理一个 (token, head)。
//
//   q/k 投影 (BF16, 可带 stride) -> FP32 -> sum(x^2) -> x * inv_rms * (1 + w) -> BF16
//                                                                              |
//                         rotary 区按 (i, i + rotary_dim/2) 成对旋转 -> BF16 -> 连续输出
//
// 替换 Qwen3_5RMSNorm(q/k) + RotaryEmbedding 的约 20 个 torch kernel。舍入点与 eager 路径一致：norm 结果先舍到
// BF16 再进 RoPE，RoPE 的两次乘法分别舍入（__fmul_rn）再相减，不收缩成 FMA。平方和按 lane 内顺序累加后 warp
// 归约，与 torch mean 的归约次序不同，norm 输出可差 1 个 BF16 ulp。
// 与 norm producer 同属「投影后、消费前」的激活预处理，放在本 extension 复用其 JIT 与 binding。

#include <cuda_bf16.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

namespace nano_fused_quant {

namespace {

constexpr int kWarpsPerBlock = 8;

template <int kPerLane>
struct BF16Vec;

template <>
struct BF16Vec<8> {
    using type = uint4;
};

template <>
struct BF16Vec<4> {
    using type = uint2;
};

// 一个 warp = 一个 (token, head)，每 lane 持 kPerLane = head_dim / 32 个连续元素。
// rotary 区 [0, rotary_dim) 的元素 i 与 i + rotary_dim/2 配对，partner 恰在 lane ± rotary_dim/(2*kPerLane)。
template <int kPerLane>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
    qk_rmsnorm_rope_kernel(const __nv_bfloat16 *__restrict__ q_src,  // [T, NQ, D]:(q_token_stride, q_head_stride, 1)
                           const __nv_bfloat16 *__restrict__ k_src,  // [T, NK, D]:(k_token_stride, k_head_stride, 1)
                           const __nv_bfloat16 *__restrict__ q_weight,  // [D]
                           const __nv_bfloat16 *__restrict__ k_weight,  // [D]
                           const float *__restrict__ cos_sin,           // [max_pos, rotary_dim]，前半 cos、后半 sin
                           const int64_t *__restrict__ positions,       // [T]
                           __nv_bfloat16 *__restrict__ q_out,           // [T, NQ, D] 连续
                           __nv_bfloat16 *__restrict__ k_out,           // [T, NK, D] 连续
                           int64_t num_tokens, int num_q_heads, int num_k_heads, int64_t q_token_stride,
                           int64_t q_head_stride, int64_t k_token_stride, int64_t k_head_stride, int rotary_dim,
                           int64_t max_position, float eps) {
    using Vec = typename BF16Vec<kPerLane>::type;
    constexpr int kHeadDim = 32 * kPerLane;
    const int lane = threadIdx.x % 32;
    const int64_t item = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
    const int heads = num_q_heads + num_k_heads;
    if (item >= num_tokens * heads) {
        return;  // 整个 warp 一起退出，下面的 shuffle 仍是满 warp
    }
    const int64_t token = item / heads;
    const int head = static_cast<int>(item % heads);
    const bool is_q = head < num_q_heads;
    const int local_head = is_q ? head : head - num_q_heads;
    const __nv_bfloat16 *src = is_q ? q_src + token * q_token_stride + local_head * q_head_stride
                                    : k_src + token * k_token_stride + local_head * k_head_stride;
    const __nv_bfloat16 *weight = is_q ? q_weight : k_weight;
    __nv_bfloat16 *dst = (is_q ? q_out + (token * num_q_heads + local_head) * kHeadDim
                               : k_out + (token * num_k_heads + local_head) * kHeadDim);
    const int first = lane * kPerLane;

    // 阶段 1: RMSNorm。FP32 平方和 -> warp 归约 -> (x * inv_rms) * (1 + w) -> BF16。
    const Vec packed = *reinterpret_cast<const Vec *>(src + first);
    const __nv_bfloat16 *raw = reinterpret_cast<const __nv_bfloat16 *>(&packed);
    const Vec weight_packed = *reinterpret_cast<const Vec *>(weight + first);
    const __nv_bfloat16 *w = reinterpret_cast<const __nv_bfloat16 *>(&weight_packed);
    float x[kPerLane];
    float sumsq = 0.0f;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        x[j] = __bfloat162float(raw[j]);
        sumsq += x[j] * x[j];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumsq += __shfl_xor_sync(0xffffffffu, sumsq, offset);
    }
    const float inv_rms = rsqrtf(sumsq / static_cast<float>(kHeadDim) + eps);
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const float scaled = __fmul_rn(x[j], inv_rms);
        x[j] = __bfloat162float(__float2bfloat16(__fmul_rn(scaled, 1.0f + __bfloat162float(w[j]))));
    }

    // 阶段 2: 部分 RoPE。前半 y1 = x1*cos - x2*sin，后半 y2 = x2*cos + x1*sin；rotary 区外原样输出。
    const int half = rotary_dim / 2;
    const int lane_offset = half / kPerLane;
    const int partner_lane = lane < lane_offset ? lane + lane_offset : lane - lane_offset;
    const int64_t position = positions[token];
    // 越界位置无法在 host 校验（positions 在 device），读 cache 前显式失败而不是读到别的行。
    assert(position >= 0 && position < max_position && "RoPE position 越界");
    const float *row = cos_sin + position * rotary_dim;
    __align__(16) __nv_bfloat16 out[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const float partner = __shfl_sync(0xffffffffu, x[j], partner_lane);
        const int dim = first + j;
        float value = x[j];
        if (dim < rotary_dim) {
            const int freq = dim < half ? dim : dim - half;
            const float c = row[freq];
            const float s = row[half + freq];
            value = dim < half ? __fsub_rn(__fmul_rn(x[j], c), __fmul_rn(partner, s))
                               : __fadd_rn(__fmul_rn(x[j], c), __fmul_rn(partner, s));
        }
        out[j] = __float2bfloat16(value);
    }
    *reinterpret_cast<Vec *>(dst + first) = *reinterpret_cast<const Vec *>(out);
}

void check_projection(const at::Tensor &t, const char *name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 3,
                "qk_rmsnorm_rope: ", name, " 必须是 [T, H, D] BF16 CUDA tensor");
    TORCH_CHECK(t.stride(2) == 1, "qk_rmsnorm_rope: ", name, " 末维必须连续");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 && t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0,
                "qk_rmsnorm_rope: ", name, " 的基址与 token/head stride 必须 16 字节对齐（向量化读取）");
}

}  // namespace

/// \brief Qwen3.5 attention 的 Q/K 1-centered RMSNorm + 部分 RoPE，输出连续 BF16 Q/K。
/// \param query [T, NQ, D] BF16 CUDA，末维连续，token/head stride 可大于紧凑值（q_proj 输出 split gate 后的 view）。
/// \param key [T, NK, D] BF16 CUDA，约束同 query。
/// \param q_weight / k_weight [D] BF16 连续，1-centered（实际乘 1 + w）。
/// \param cos_sin_cache [max_pos, 1, rotary_dim] FP32 连续，前半 cos、后半 sin（RotaryEmbedding.cos_sin_cache）。
/// \param positions [T] int64 CUDA；越界由 device assert 拒绝。
/// \param rotary_dim 偶数，且 rotary_dim/2 必须是 D/32 的倍数（成对元素落在整 lane 上）。
/// \return {query_out [T, NQ, D], key_out [T, NK, D]}，新分配、连续；不修改输入。在当前 stream 发射，可被 graph 捕获。
std::vector<at::Tensor> qk_rmsnorm_rope_cuda(const at::Tensor &query, const at::Tensor &key, const at::Tensor &q_weight,
                                             const at::Tensor &k_weight, const at::Tensor &cos_sin_cache,
                                             const at::Tensor &positions, int64_t rotary_dim, double eps) {
    check_projection(query, "query");
    check_projection(key, "key");
    const int64_t tokens = query.size(0);
    const int64_t head_dim = query.size(2);
    TORCH_CHECK(key.size(0) == tokens && key.size(2) == head_dim, "qk_rmsnorm_rope: query/key 的 T 或 D 不一致");
    TORCH_CHECK(head_dim == 128 || head_dim == 256, "qk_rmsnorm_rope 只支持 head_dim 128 / 256，got ", head_dim);
    const int per_lane = static_cast<int>(head_dim / 32);
    for (const at::Tensor *w : {&q_weight, &k_weight}) {
        TORCH_CHECK(w->is_cuda() && w->scalar_type() == at::kBFloat16 && w->is_contiguous() && w->numel() == head_dim,
                    "qk_rmsnorm_rope: q/k weight 必须是 [D] 连续 BF16 CUDA tensor");
    }
    TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && rotary_dim % 2 == 0 && (rotary_dim / 2) % per_lane == 0,
                "qk_rmsnorm_rope: rotary_dim=", rotary_dim, " 必须是 (0, D] 内的偶数，且 rotary_dim/2 是 D/32 的倍数");
    TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.is_contiguous() &&
                    cos_sin_cache.size(-1) == rotary_dim && cos_sin_cache.numel() % rotary_dim == 0,
                "qk_rmsnorm_rope: cos_sin_cache 必须是 [max_pos, 1, rotary_dim] 连续 FP32 CUDA tensor");
    TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == at::kLong && positions.dim() == 1 &&
                    positions.size(0) == tokens && positions.is_contiguous(),
                "qk_rmsnorm_rope: positions 必须是 [T] 连续 int64 CUDA tensor");
    for (const at::Tensor *t : {&key, &q_weight, &k_weight, &cos_sin_cache, &positions}) {
        TORCH_CHECK(t->device() == query.device(), "qk_rmsnorm_rope: 所有 tensor 必须在同一 CUDA 设备");
    }

    const c10::cuda::CUDAGuard guard(query.device());
    auto query_out = at::empty({tokens, query.size(1), head_dim}, query.options().memory_format(at::MemoryFormat::Contiguous));
    auto key_out = at::empty({tokens, key.size(1), head_dim}, key.options().memory_format(at::MemoryFormat::Contiguous));
    const int64_t items = tokens * (query.size(1) + key.size(1));
    if (items == 0) {
        return {query_out, key_out};
    }
    const int64_t blocks = (items + kWarpsPerBlock - 1) / kWarpsPerBlock;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "qk_rmsnorm_rope: token 数过大");
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel) {
        kernel<<<static_cast<unsigned int>(blocks), kWarpsPerBlock * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(query.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16 *>(key.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16 *>(q_weight.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16 *>(k_weight.data_ptr<at::BFloat16>()), cos_sin_cache.data_ptr<float>(),
            positions.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16 *>(query_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16 *>(key_out.data_ptr<at::BFloat16>()), tokens, static_cast<int>(query.size(1)),
            static_cast<int>(key.size(1)), query.stride(0), query.stride(1), key.stride(0), key.stride(1),
            static_cast<int>(rotary_dim), cos_sin_cache.numel() / rotary_dim, static_cast<float>(eps));
    };
    if (per_lane == 8) {
        launch(qk_rmsnorm_rope_kernel<8>);
    } else {
        launch(qk_rmsnorm_rope_kernel<4>);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {query_out, key_out};
}

}  // namespace nano_fused_quant
