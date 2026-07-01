// Scale-only symmetric INT8 KV cache fused quantize + paged scatter write.
//
// 线程映射: 一个 CUDA block 处理一个 (token, kv_head), grid=(tokens, kv_heads).
// 128 个线程按 grid-stride 覆盖 head_dim; 每线程把 K/V 元素留在最多 8 项的寄存器
// 数组中, 因此 host 显式拒绝 head_dim > 1024, 不做第二次 HBM 读取的静默降级。
//
// 布局: key/value=(tokens, kv_heads, head_dim) fp16/bf16, head_dim 连续;
// k_cache/v_cache=(num_blocks, block_size, kv_heads, head_dim) signed int8, 连续;
// k_scales/v_scales=payload.shape[:-1] float32; slot_mapping=(tokens,) int32, -1
// 表示不写入 padding token; score_sum 可选为 (num_blocks,) float32。
//
// 访存与同步: K/V 只从 global memory 读一次到寄存器, block_reduce 使用 shared
// scratch 完成 absmax 和可选 sumsq 归约。每次 block_reduce 内有三次 __syncthreads,
// 所有线程只在 slot==-1 时于任意归约之前共同退出; 其他路径无分歧地进入归约。
// tail 元素由 grid-stride 的 d < head_dim 条件排除, local_count 控制每线程写回数。
//
// 数值口径: 与 operators/kv_cache/pytorch/baseline.py::quantize_symmetric_int8
// 和 operators/kv_cache/triton/store_per_token_head.py 对齐: scale=max(absmax/qmax,
// KV_SCALE_MIN), payload=clamp(floor(x/scale+0.5), qmin, qmax). qmin/qmax 由
// Python wrapper 按 myvllm.engine.kv_quant.quant_bounds() 传入 (INT8 为
// (-127, 127)), 不在本文件重复硬编码逻辑区间常量。__fdiv_rn 强制 IEEE FP32
// round-to-nearest, 防止编译器倒数近似改变 half-up 边界。
//
// 非有限输入: key/value 某个 (token, kv_head) 向量内任一元素为 NaN/Inf 时,
// 该向量整体收敛到 scale=1, payload=0 (与 PyTorch oracle、Triton 写核同一定义)。
// `fmaxf` 对 NaN 是 ignore-NaN (minNum/maxNum) 语义, 逐元素累加 absmax 时必须先
// 用 isfinite 把 NaN 转成 +Inf 再参与 fmaxf, 否则 NaN 会被 fmaxf 悄悄丢弃、
// 只有对应 lane 的 payload 在 clamp 后变成 qmin 而其余 lane 仍按错误的有限
// scale 计算 (真实发生过的缺陷, 见迁移 spec §1.4/§2.2)。Python wrapper 不再做
// launch 前的主机同步拒绝, 因而本 backend 可以被 CUDA graph capture。
//
// 性能取舍: 每 block 写两个 INT8 payload 向量和两个 FP32 scale, 不物化反量化
// 临时张量; 性能结论由 operators/kv_cache/benchmark.py 与 Commit 10 结果给出。

#include "reduce.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cfloat>
#include <cstdint>
#include <cmath>

namespace nano_kv_cache {

namespace {

constexpr int kThreads = 128;
constexpr int kMaxPerThread = 8;

// 一个 block 负责一个 (token, kv_head); see 文件头 for layout, synchronization,
// edge handling and numerical contract.
template <typename scalar_t>
__global__ void store_int8_kernel(
    const scalar_t* __restrict__ key,            // (tokens, kv_heads, head_dim) fp16/bf16
    const scalar_t* __restrict__ value,          // 同 key
    const int32_t* __restrict__ slot_mapping,    // (tokens,) int32
    int8_t* __restrict__ k_cache,                // (num_blocks, block_size, kv_heads, head_dim) int8
    int8_t* __restrict__ v_cache,                // 同 k_cache
    float* __restrict__ k_scales,                // payload.shape[:-1] fp32
    float* __restrict__ v_scales,                // 同 k_scales
    float* __restrict__ score_sum,               // (num_blocks,) fp32, has_score=false 时不解引用
    int num_kv_heads,
    int head_dim,
    int64_t stride_kt,
    int64_t stride_kh,
    int64_t stride_vt,
    int64_t stride_vh,
    int cache_block,
    float qmin,
    float qmax,
    float scale_min,
    float score_eps,
    bool has_score) {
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
    float key_absmax = 0.0f;
    float value_absmax = 0.0f;
    float key_sumsq = 0.0f;
    float value_sumsq = 0.0f;

#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kThreads) {
        const float key_value = static_cast<float>(key_row[d]);
        const float value_value = static_cast<float>(value_row[d]);
        key_local[local_count] = key_value;
        value_local[local_count] = value_value;
        ++local_count;
        // isfinite 门控: `fmaxf` 对 NaN 是 ignore-NaN 语义, 直接喂 NaN 会被静默
        // 丢弃而不会让 absmax 变 non-finite; 先把非有限元素转成 +Inf 再参与
        // fmaxf, Inf 不是 NaN, 后续的 fmaxf/block_reduce 会正确传播它。
        key_absmax = isfinite(key_value) ? fmaxf(key_absmax, fabsf(key_value)) : HUGE_VALF;
        value_absmax = isfinite(value_value) ? fmaxf(value_absmax, fabsf(value_value)) : HUGE_VALF;
        key_sumsq += key_value * key_value;
        value_sumsq += value_value * value_value;
    }

    key_absmax = block_reduce(key_absmax, 0.0f, scratch, MaxOp{});
    value_absmax = block_reduce(value_absmax, 0.0f, scratch, MaxOp{});
    const bool key_invalid = !isfinite(key_absmax);
    const bool value_invalid = !isfinite(value_absmax);
    const float key_scale = key_invalid ? 1.0f : fmaxf(__fdiv_rn(key_absmax, qmax), scale_min);
    const float value_scale = value_invalid ? 1.0f : fmaxf(__fdiv_rn(value_absmax, qmax), scale_min);

    // 无效 K/V 向量的 payload/scale 已收敛到 0/1，驱逐分数也必须不贡献；否则
    // NaN 的 sumsq 会经 atomicAdd 污染整个物理块，令后续 argsort 没有排序语义。
    if (has_score && !key_invalid && !value_invalid) {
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
    const int64_t scale_offset = static_cast<int64_t>(slot) * num_kv_heads + kv_head;

    int index = 0;
#pragma unroll
    for (int d = threadIdx.x; d < head_dim; d += kThreads, ++index) {
        float quantized_key = key_invalid ? 0.0f :
            floorf(__fdiv_rn(key_local[index], key_scale) + 0.5f);
        float quantized_value = value_invalid ? 0.0f :
            floorf(__fdiv_rn(value_local[index], value_scale) + 0.5f);
        quantized_key = fminf(fmaxf(quantized_key, qmin), qmax);
        quantized_value = fminf(fmaxf(quantized_value, qmin), qmax);
        k_cache[payload_base + d] = static_cast<int8_t>(quantized_key);
        v_cache[payload_base + d] = static_cast<int8_t>(quantized_value);
    }
    if (threadIdx.x == 0) {
        k_scales[scale_offset] = key_scale;
        v_scales[scale_offset] = value_scale;
    }
}

}  // namespace

/// \brief 融合量化 key/value 并按 slot_mapping 写入对称 INT8 payload 与 FP32 缩放页。
/// \param key (tokens, kv_heads, head_dim) fp16/bf16, 最后一维连续。
/// \param value 同 key 的 shape/dtype/连续性要求。
/// \param slot_mapping (tokens) int32, -1 表示跳过 token。
/// \param k_cache (num_blocks, block_size, kv_heads, head_dim) signed int8, 连续。
/// \param v_cache 同 k_cache 的 shape/dtype/连续性要求。
/// \param k_scales payload.shape[:-1] float32, 连续。
/// \param v_scales 同 k_scales 的 shape/dtype/连续性要求。
/// \param score_sum 可选 (num_blocks) float32; 非空时原子累加驱逐分数。
/// \param qmin 逻辑量化区间下界, 必须与 Triton/PyTorch oracle 同源
///     (myvllm.engine.kv_quant.quant_bounds)。
/// \param qmax 逻辑量化区间上界, 同上。
/// \param score_eps 驱逐分母下限, 必须与 Triton/PyTorch oracle 一致。
/// \param scale_min 对称量化 scale 下限, 必须与 Triton/PyTorch oracle 一致。
///
/// extension 调用本身在当前 CUDA stream 异步执行; kernel 内部已定义非有限
/// key/value 的行为 (scale=1, payload=0, 见文件头), wrapper 不再做 launch 前的
/// 主机同步拒绝, 因而可以被 CUDA graph 捕获。
void store_int8_cuda(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& slot_mapping,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    at::Tensor& k_scales,
    at::Tensor& v_scales,
    const c10::optional<at::Tensor>& score_sum,
    double qmin,
    double qmax,
    double score_eps,
    double scale_min) {
    const at::cuda::CUDAGuard guard(key.device());

    TORCH_CHECK(
        key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && k_cache.is_cuda() &&
            v_cache.is_cuda() && k_scales.is_cuda() && v_scales.is_cuda(),
        "所有输入必须在 CUDA 上");
    TORCH_CHECK(std::isfinite(qmin) && std::isfinite(qmax) && qmin < qmax,
        "qmin/qmax 必须是有限数且 qmin < qmax");
    TORCH_CHECK(
        key.scalar_type() == at::kHalf || key.scalar_type() == at::kBFloat16,
        "key/value 必须同为 FP16 或 BF16");
    TORCH_CHECK(value.scalar_type() == key.scalar_type(), "key/value dtype 必须一致");
    TORCH_CHECK(
        key.sizes() == value.sizes() && key.dim() == 3,
        "key/value 必须同 shape 且为 [tokens, heads, dim]");
    TORCH_CHECK(key.stride(-1) == 1 && value.stride(-1) == 1, "key/value 最后一维必须连续");
    TORCH_CHECK(
        k_cache.scalar_type() == at::kChar && v_cache.scalar_type() == at::kChar,
        "INT8 KV payload 必须为 signed torch.int8");
    TORCH_CHECK(
        k_cache.sizes() == v_cache.sizes() && k_cache.dim() == 4,
        "K/V payload 必须同 shape 且为四维");
    TORCH_CHECK(
        k_cache.size(2) == key.size(1) && k_cache.size(3) == key.size(2),
        "key/value 的 heads、dim 必须匹配 payload");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "INT8 KV payload 必须连续");
    auto expect_scale_shape = [&](const at::Tensor& scales, const char* name) {
        TORCH_CHECK(
            scales.dim() == 3 && scales.size(0) == k_cache.size(0) &&
                scales.size(1) == k_cache.size(1) && scales.size(2) == k_cache.size(2),
            name, " shape 必须等于 payload.shape[:-1]");
    };
    expect_scale_shape(k_scales, "k_scales");
    expect_scale_shape(v_scales, "v_scales");
    TORCH_CHECK(
        k_scales.scalar_type() == at::kFloat && v_scales.scalar_type() == at::kFloat &&
            k_scales.is_contiguous() && v_scales.is_contiguous(),
        "K/V 缩放页必须连续且为 float32");
    TORCH_CHECK(
        slot_mapping.scalar_type() == at::kInt && slot_mapping.numel() == key.size(0),
        "slot_mapping 必须为长度等于 token 数的 int32 tensor");
    TORCH_CHECK(std::isfinite(score_eps) && score_eps > 0.0, "score_eps 必须是正有限数");
    TORCH_CHECK(std::isfinite(scale_min) && scale_min > 0.0, "scale_min 必须是正有限数");

    const int num_tokens = static_cast<int>(key.size(0));
    const int num_kv_heads = static_cast<int>(key.size(1));
    const int head_dim = static_cast<int>(key.size(2));
    TORCH_CHECK(
        head_dim <= kThreads * kMaxPerThread,
        "head_dim=", head_dim, " 超出 CUDA backend 单线程寄存器缓存上限 ",
        kThreads * kMaxPerThread);

    const bool has_score = score_sum.has_value();
    at::Tensor score_sum_tensor;
    if (has_score) {
        score_sum_tensor = score_sum.value();
        TORCH_CHECK(score_sum_tensor.scalar_type() == at::kFloat, "score_sum 必须为 float32");
        TORCH_CHECK(
            score_sum_tensor.dim() == 1 && score_sum_tensor.is_contiguous() &&
                score_sum_tensor.size(0) == k_cache.size(0),
            "score_sum 必须为长度等于物理块数的一维连续 tensor");
        TORCH_CHECK(score_sum_tensor.device() == key.device(), "score_sum 必须与输入位于同一 CUDA device");
    }
    if (num_tokens == 0) {
        return;
    }

    const dim3 grid(num_tokens, num_kv_heads);
    const dim3 block(kThreads);
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int cache_block = static_cast<int>(k_cache.size(1));

    AT_DISPATCH_SWITCH(
        key.scalar_type(), "store_int8_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            store_int8_kernel<scalar_t><<<grid, block, 0, stream>>>(
                key.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
                slot_mapping.data_ptr<int32_t>(), k_cache.data_ptr<int8_t>(),
                v_cache.data_ptr<int8_t>(), k_scales.data_ptr<float>(), v_scales.data_ptr<float>(),
                has_score ? score_sum_tensor.data_ptr<float>() : nullptr, num_kv_heads, head_dim,
                key.stride(0), key.stride(1), value.stride(0), value.stride(1), cache_block,
                static_cast<float>(qmin), static_cast<float>(qmax),
                static_cast<float>(scale_min), static_cast<float>(score_eps), has_score);
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_kv_cache


// operators.kv_cache.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_kv_cache {

/// \brief Materialize int8/E4M3FN paged KV plus scales to fp16/bf16 contiguous blocks.
std::tuple<at::Tensor, at::Tensor> materialize_quantized_cuda(
    const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& k_scales,
    const at::Tensor& v_scales, const at::Tensor& block_table, at::ScalarType out_dtype);

/// \brief Scatter FP16/BF16 K/V 到分页 KV cache。
/// \param key/value (tokens, kv_heads, head_dim) fp16/bf16。
/// \param slot_mapping (tokens) int32, -1 表示不写入。
/// \param k_cache/v_cache (num_blocks, block_size, kv_heads, head_dim)，与 key/value 同 dtype。
void store_fp16_cuda(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& slot_mapping,
    at::Tensor& k_cache,
    at::Tensor& v_cache);

/// \brief 融合量化 K/V 到 scale-only FP8 E4M3FN 分页 KV cache。
void store_fp8_cuda(
    const at::Tensor& key, const at::Tensor& value, const at::Tensor& slot_mapping,
    at::Tensor& k_cache, at::Tensor& v_cache, at::Tensor& k_scales, at::Tensor& v_scales,
    const c10::optional<at::Tensor>& score_sum, double qmin, double qmax,
    double score_eps, double scale_min);

/// \brief 融合量化 K/V 到 scale-only 对称 INT8 分页 KV cache。
/// \param key/value (tokens, kv_heads, head_dim) fp16/bf16。
/// \param slot_mapping (tokens) int32, -1 表示不写入。
/// \param k_cache/v_cache (num_blocks, block_size, kv_heads, head_dim) signed int8。
/// \param k_scales/v_scales payload.shape[:-1] float32。
/// \param score_sum 可选 (num_blocks) float32 驱逐分数旁挂表。
/// \param qmin 逻辑量化区间下界，由 Python 侧 myvllm.engine.kv_quant.quant_bounds()
///     传入，本文件不重复硬编码。
/// \param qmax 逻辑量化区间上界，同上。
/// \param score_eps 驱逐分母下限。
/// \param scale_min 对称量化 scale 下限。
void store_int8_cuda(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& slot_mapping,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    at::Tensor& k_scales,
    at::Tensor& v_scales,
    const c10::optional<at::Tensor>& score_sum,
    double qmin,
    double qmax,
    double score_eps,
    double scale_min);

}  // namespace nano_kv_cache

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.kv_cache CUDA backend (symmetric INT8 store + score_sum)";
    m.def("materialize_quantized", &nano_kv_cache::materialize_quantized_cuda,
          py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"), py::arg("v_scales"),
          py::arg("block_table"), py::arg("out_dtype"));
    m.def("store_fp16", &nano_kv_cache::store_fp16_cuda, py::arg("key"), py::arg("value"),
          py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"));
    m.def(
        "store_fp8", &nano_kv_cache::store_fp8_cuda, py::arg("key"), py::arg("value"),
        py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"),
        py::arg("v_scales"), py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"),
        py::arg("score_eps"), py::arg("scale_min"));
    m.def(
        "store_int8", &nano_kv_cache::store_int8_cuda, py::arg("key"), py::arg("value"),
        py::arg("slot_mapping"), py::arg("k_cache"), py::arg("v_cache"), py::arg("k_scales"),
        py::arg("v_scales"), py::arg("score_sum") = py::none(), py::arg("qmin"), py::arg("qmax"),
        py::arg("score_eps"), py::arg("scale_min"));
}
