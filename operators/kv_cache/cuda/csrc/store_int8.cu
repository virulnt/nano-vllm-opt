// INT8 KV cache 融合量化 + 分页 scatter 写入（native CUDA），可选驱逐分数统计。
//
// 线程映射：一个 block 处理一个 (token, kv_head) 对，grid = (num_tokens,
//   num_kv_heads)。block 内 kThreads 个线程按 grid-stride 分摊 head_dim 个元素，
//   每线程最多缓存 kMaxPerThread 个 (key,value) 值在寄存器里（host 侧
//   TORCH_CHECK head_dim <= kThreads*kMaxPerThread，超出显式报错，不做多轮
//   re-read 的静默降级）。
//
// 布局假设：key/value 是 [tokens, kv_heads, head_dim] fp16/bf16，head_dim 维
//   连续；k_cache/v_cache 是 [num_blocks, block_size, kv_heads, head_dim]
//   uint8，全程按连续张量寻址（host 侧要求 is_contiguous）；k_qparams/v_qparams
//   是 [num_blocks, block_size, kv_heads, 2]，dtype 跟随 key/value，
//   [...,0]=scale、[...,1]=zero；score_sum 是可选的 [num_blocks] float32。
//   slot_mapping 是 [tokens] int32，-1 表示该 token 跳过写入（padding）。
//
// 访存策略：每个 block 只读一次 key/value（grid-stride 缓存进寄存器），做两轮
//   block 归约（min/max 定 scale/zero，可选的 sumsq 定驱逐分数），量化时直接用
//   寄存器里的缓存值重算 payload，不再回读 HBM。payload/qparams 只写一次。
//
// 同步不变式：block_reduce 内部的 __syncthreads 要求整个 block 无分支到达；
//   本 kernel 唯一的分支退出点是 kernel 入口的 slot==-1 提前 return，发生在
//   任何一次归约调用之前，因此不违反"整个 block 无分支进入归约"的前提
//   （slot 是按 token 广播的 block 级常量，一个 block 内不会出现部分线程走
//   provider 分支）。
//
// 非整除边界：head_dim 不是 kThreads 整数倍时，grid-stride 循环的最后一轮天然
//   越界的线程不参与（循环条件 d < head_dim），本地缓存计数 local_count 因此
//   在各线程间可能不同，量化/写回阶段都用 local_count 而不是固定的
//   kMaxPerThread 控制循环上界。
//
// 数值口径：与 operators/kv_cache/pytorch/baseline.py、
//   operators/kv_cache/triton/store_int8.py 的 quantize_asymmetric_uint8 同一
//   算法——先除后减求 scale 避免 BF16 极值相减溢出 FP32、scale/zero 先经存储
//   dtype 的舍入再转回 FP32 参与 payload 计算、除法用 IEEE round-to-nearest
//   （CUDA `/` 默认即 `div.rn.f32`，本 extension 的 build 不开
//   `--use_fast_math`/`--prec-div=false`，因此不需要像 Triton 那样另外调用
//   PTX 内联汇编）、退化情形（max==min 或 scale/zero 经舍入后非有限/超出
//   QPARAM_MAX）固定 scale=1、payload=0。QPARAM_MAX 取存储 dtype 的
//   `std::numeric_limits<scalar_t>::max()`。
//
// 驱逐分数口径：score_sum 非空时，对每个 (token, kv_head) 把量化前
//   ‖V‖₂/(‖K‖₂+SCORE_EPS) 原子加到 `score_sum[slot / block_size]`——与
//   `operators.kv_cache.triton.store_int8.SCORE_EPS` 是同一个常量，跨语言
//   共用一份数值定义（C++ 侧在 bindings.cpp 里由 Python 传入，不在 .cu 里
//   重复硬编码，避免两处漂移）。

#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <limits>

namespace nano_kv_cache {

namespace {

constexpr int kThreads = 128;
constexpr int kMaxPerThread = 8;  // 支持 head_dim <= kThreads * kMaxPerThread = 1024

template <typename scalar_t>
__device__ __forceinline__ float roundtrip(float x) {
    // 模拟"算出 FP32 scale/zero -> 存进模型 dtype -> 读回参与计算"这一趟精度损失，
    // 与 Triton 版 `.to(qparam_dtype).to(tl.float32)` 同语义：scalar_t 的转换
    // 遵循 IEEE round-to-nearest-even，和 PyTorch/Triton 的 cast 行为一致。
    return static_cast<float>(static_cast<scalar_t>(x));
}

template <typename scalar_t>
__global__ void store_int8_kernel(
    const scalar_t* __restrict__ key, const scalar_t* __restrict__ value,
    const int32_t* __restrict__ slot_mapping, uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache, scalar_t* __restrict__ k_qparams,
    scalar_t* __restrict__ v_qparams, float* __restrict__ score_sum, int num_kv_heads,
    int head_dim, int64_t stride_kt, int64_t stride_kh, int64_t stride_vt, int64_t stride_vh,
    int cache_block, float qparam_max, float score_eps, bool has_score) {
    __shared__ float scratch[kMaxWarps];

    const int token = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int32_t slot = slot_mapping[token];
    if (slot == -1) {
        return;
    }

    const scalar_t* key_row = key + static_cast<int64_t>(token) * stride_kt +
                              static_cast<int64_t>(kv_head) * stride_kh;
    const scalar_t* value_row = value + static_cast<int64_t>(token) * stride_vt +
                                static_cast<int64_t>(kv_head) * stride_vh;

    float key_local[kMaxPerThread];
    float value_local[kMaxPerThread];
    int local_count = 0;
    float key_min = FLT_MAX, key_max = -FLT_MAX, key_sumsq = 0.0f;
    float value_min = FLT_MAX, value_max = -FLT_MAX, value_sumsq = 0.0f;

#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kThreads) {
        const float kv = static_cast<float>(key_row[d]);
        const float vv = static_cast<float>(value_row[d]);
        key_local[local_count] = kv;
        value_local[local_count] = vv;
        ++local_count;
        key_min = fminf(key_min, kv);
        key_max = fmaxf(key_max, kv);
        key_sumsq += kv * kv;
        value_min = fminf(value_min, vv);
        value_max = fmaxf(value_max, vv);
        value_sumsq += vv * vv;
    }

    key_min = block_reduce(key_min, FLT_MAX, scratch, MinOp{});
    key_max = block_reduce(key_max, -FLT_MAX, scratch, MaxOp{});
    value_min = block_reduce(value_min, FLT_MAX, scratch, MinOp{});
    value_max = block_reduce(value_max, -FLT_MAX, scratch, MaxOp{});

    // 先除后减：xmax/255 - xmin/255，避免 BF16 正负极值相减直接溢出 FP32
    // （模块头部注释、operators/kv_cache/pytorch/baseline.py 同一理由）。
    auto solve_qparams = [qparam_max] __device__(float xmin, float xmax, float* out_scale,
                                                 float* out_zero, bool* out_invalid) {
        const bool dynamic = xmax != xmin;
        const float scale_fp32 = xmax / 255.0f - xmin / 255.0f;
        const float safe_scale = dynamic ? scale_fp32 : 1.0f;
        const float zero_fp32 = -xmin / safe_scale;
        const float stored_scale = roundtrip<scalar_t>(safe_scale);
        const float stored_zero = roundtrip<scalar_t>(zero_fp32);
        const bool invalid = !dynamic || stored_scale == 0.0f || !isfinite(stored_scale) ||
                             !isfinite(stored_zero) || fabsf(stored_scale) > qparam_max ||
                             fabsf(stored_zero) > qparam_max;
        *out_scale = invalid ? 1.0f : stored_scale;
        *out_zero = invalid ? -xmin : stored_zero;
        *out_invalid = invalid;
    };

    float key_scale, key_zero, value_scale, value_zero;
    bool key_invalid, value_invalid;
    solve_qparams(key_min, key_max, &key_scale, &key_zero, &key_invalid);
    solve_qparams(value_min, value_max, &value_scale, &value_zero, &value_invalid);

    if (has_score) {
        key_sumsq = block_reduce(key_sumsq, 0.0f, scratch, SumOp{});
        value_sumsq = block_reduce(value_sumsq, 0.0f, scratch, SumOp{});
        if (threadIdx.x == 0) {
            const float key_norm = sqrtf(key_sumsq);
            const float value_norm = sqrtf(value_sumsq);
            atomicAdd(&score_sum[slot / cache_block], value_norm / (key_norm + score_eps));
        }
    }

    const int64_t payload_base =
        (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * head_dim;
    const int64_t qparams_base = (static_cast<int64_t>(slot) * num_kv_heads + kv_head) * 2;

    int idx = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kThreads, ++idx) {
        float kp = key_invalid ? 0.0f
                               : floorf(key_local[idx] / key_scale + key_zero + 0.5f);
        float vp = value_invalid ? 0.0f
                                 : floorf(value_local[idx] / value_scale + value_zero + 0.5f);
        kp = fminf(fmaxf(kp, 0.0f), 255.0f);
        vp = fminf(fmaxf(vp, 0.0f), 255.0f);
        k_cache[payload_base + d] = static_cast<uint8_t>(kp);
        v_cache[payload_base + d] = static_cast<uint8_t>(vp);
    }
    if (threadIdx.x == 0) {
        k_qparams[qparams_base] = static_cast<scalar_t>(key_scale);
        k_qparams[qparams_base + 1] = static_cast<scalar_t>(key_zero);
        v_qparams[qparams_base] = static_cast<scalar_t>(value_scale);
        v_qparams[qparams_base + 1] = static_cast<scalar_t>(value_zero);
    }
}

}  // namespace

/// \brief 融合量化 key/value 并按 slot_mapping 写入 INT8 KV payload/qparams，
///        可选原子累加驱逐分数。
/// \param key [tokens, kv_heads, head_dim] fp16/bf16，最后一维连续。
/// \param value 同 key 的 shape/dtype/连续性要求。
/// \param slot_mapping [tokens] int32，-1 表示跳过该 token。
/// \param k_cache [num_blocks, block_size, kv_heads, head_dim] uint8，连续。
/// \param v_cache 同 k_cache 的 shape/dtype/连续性要求。
/// \param k_qparams [num_blocks, block_size, kv_heads, 2]，dtype 跟随 key。
/// \param v_qparams 同 k_qparams 的 shape/dtype 要求，dtype 跟随 value。
/// \param score_sum 可选，[num_blocks] float32，原子累加驱逐分数；传空 tensor
///        表示不统计。
/// \param score_eps 驱逐分数分母下限，须与调用方
///        `operators.kv_cache.triton.store_int8.SCORE_EPS` 取同一个值。
///
/// 全程在当前 CUDA stream 上执行，无 host 同步（`score_sum` 的原子加不需要
/// host 读回），可被 CUDA graph 捕获。
void store_int8_cuda(const at::Tensor& key, const at::Tensor& value,
                     const at::Tensor& slot_mapping, at::Tensor& k_cache, at::Tensor& v_cache,
                     at::Tensor& k_qparams, at::Tensor& v_qparams,
                     const c10::optional<at::Tensor>& score_sum, double score_eps) {
    const at::cuda::CUDAGuard guard(key.device());

    TORCH_CHECK(key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() &&
                    v_cache.is_cuda() && k_qparams.is_cuda() && v_qparams.is_cuda(),
                "所有输入必须在 CUDA 上");
    TORCH_CHECK(key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
                "key/value 必须同为 FP16 或 BF16");
    TORCH_CHECK(value.scalar_type() == key.scalar_type(), "key/value dtype 必须一致");
    TORCH_CHECK(key.sizes() == value.sizes() && key.dim() == 3,
                "key/value 必须同 shape 且为 [tokens, heads, dim]");
    TORCH_CHECK(key.stride(-1) == 1 && value.stride(-1) == 1, "key/value 最后一维必须连续");
    TORCH_CHECK(k_cache.scalar_type() == at::kByte && v_cache.scalar_type() == at::kByte,
                "INT8 KV payload 必须为 torch.uint8，拒绝 signed torch.int8");
    TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4,
                "K/V payload 必须同 shape 且为四维");
    TORCH_CHECK(k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2),
                "key/value 的 heads、dim 必须匹配 payload");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "INT8 KV payload 必须连续");
    auto expect_qparams_shape = [&](const at::Tensor& q, const char* name) {
        TORCH_CHECK(q.dim() == 4 && q.size(0) == k_cache.size(0) && q.size(1) == k_cache.size(1) &&
                        q.size(2) == k_cache.size(2) && q.size(3) == 2,
                    name, " shape 必须等于 payload.shape[:-1] + (2,)");
    };
    expect_qparams_shape(k_qparams, "k_qparams");
    expect_qparams_shape(v_qparams, "v_qparams");
    TORCH_CHECK(k_qparams.scalar_type() == key.scalar_type() &&
                    v_qparams.scalar_type() == value.scalar_type() && k_qparams.is_contiguous() &&
                    v_qparams.is_contiguous(),
                "K/V qparams 必须连续且 dtype 跟随 key/value");
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt && slot_mapping.numel() == key.size(0),
                "slot_mapping 必须为长度等于 token 数的 int32 tensor");

    const int num_tokens = static_cast<int>(key.size(0));
    const int num_kv_heads = static_cast<int>(key.size(1));
    const int head_dim = static_cast<int>(key.size(2));
    TORCH_CHECK(head_dim <= kThreads * kMaxPerThread, "head_dim=", head_dim,
                " 超出 CUDA backend 单线程寄存器缓存上限 ", kThreads * kMaxPerThread);

    const bool has_score = score_sum.has_value();
    at::Tensor score_sum_tensor;
    if (has_score) {
        score_sum_tensor = score_sum.value();
        TORCH_CHECK(score_sum_tensor.scalar_type() == at::kFloat, "score_sum 必须为 float32");
        TORCH_CHECK(score_sum_tensor.dim() == 1 && score_sum_tensor.is_contiguous() &&
                        score_sum_tensor.size(0) == k_cache.size(0),
                    "score_sum 必须为长度等于物理块数的一维连续 tensor");
        TORCH_CHECK(score_sum_tensor.device() == key.device(),
                    "score_sum 必须与输入位于同一 CUDA device");
    }

    if (num_tokens == 0) {
        return;
    }

    const dim3 grid(num_tokens, num_kv_heads);
    const dim3 block(kThreads);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int cache_block = static_cast<int>(k_cache.size(1));

    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_int8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            const float qparam_max = static_cast<float>(std::numeric_limits<scalar_t>::max());
            store_int8_kernel<scalar_t><<<grid, block, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
                slot_mapping.data_ptr<int32_t>(), k_cache.data_ptr<uint8_t>(),
                v_cache.data_ptr<uint8_t>(), k_qparams.data_ptr<scalar_t>(),
                v_qparams.data_ptr<scalar_t>(),
                has_score ? score_sum_tensor.data_ptr<float>() : nullptr, num_kv_heads, head_dim,
                key.stride(0), key.stride(1), value.stride(0), value.stride(1), cache_block,
                qparam_max, static_cast<float>(score_eps), has_score);
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache
