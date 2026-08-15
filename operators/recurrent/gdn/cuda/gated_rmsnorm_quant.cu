// Qwen3.5 GDN：per-head Gated RMSNorm + per-token INT8/FP8 量化。
//
//   x [M,H,K] + gate
//          |
//   Gated RMSNorm
//          |
//   per-token INT8/FP8 quant
//          |
//   (A8, scale)
//          |
//       out_proj
//
// INT8/FP8 共用线程与共享内存布局，由 activation_quant_policy.cuh 决定量化规则。
// 归约复用 block_reduce.cuh；不在两种格式之间自动切换。

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "../../../common/cuda/activation_quant_policy.cuh"
#include "../../../common/cuda/block_reduce.cuh"

namespace nano_gdn {

using nano_activation_quant::Fp8Policy;
using nano_activation_quant::Int8Policy;
using nano_reduce::block_reduce;
using nano_reduce::MaxOp;
using nano_reduce::SumOp;
using nano_reduce::warp_reduce;

namespace {

constexpr int kThreads = 256;
// warp 数同时决定 head 轮转步长与 block_reduce 的 scratch 长度（ceil(blockDim.x / 32)）。
constexpr int kWarps = kThreads / 32;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "torch 与 CUDA 的 E4M3 标量宽度必须一致，否则 payload 会错位");

// GDN per-head RMSNorm + token-wide INT8/FP8 quant kernel。
// 该 kernel 替代「per-head RMSNorm -> model dtype 写回 -> SiLU gate -> model dtype 写回 ->
// per-token 量化」链。一个 CTA 映射一个 [H, K] token，warp 以步长 8 轮转 heads；
// row[H, K] 保存最终 model-dtype 值的 FP32 表示，供 token-wide absmax 与量化复用。
// 量化尾段由 QuantPolicy 注入，INT8/FP8 共用同一份线程映射与 shared memory 布局。
template <typename scalar_t, typename QuantPolicy>
__global__ void gated_rmsnorm_quant_kernel(const scalar_t *__restrict__ x, const scalar_t *__restrict__ gate,
                                           const scalar_t *__restrict__ weight,
                                           typename QuantPolicy::payload_t *__restrict__ q, float *__restrict__ scale,
                                           int heads, int k, float eps, int64_t stride_x_token,
                                           int64_t stride_x_head, int64_t stride_gate_token, int64_t stride_gate_head,
                                           int64_t stride_q_token, int64_t stride_q_head) {
    extern __shared__ float shared[];
    float *row = shared;                            // [H, K]
    float *inv_rms_by_head = row + heads * k;       // [H]
    float *warp_scratch = inv_rms_by_head + heads;  // [kWarps], 纳入同一份 dynamic smem 预算

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int64_t token = blockIdx.x;
    const scalar_t *x_token = x + token * stride_x_token;           // [H, K]
    const scalar_t *gate_token = gate + token * stride_gate_token;  // [H, K]
    typename QuantPolicy::payload_t *q_token = q + token * stride_q_token;  // [H, K]

    // 阶段 1: 每个 warp 独立归约所负责 head 的 RMS，同时缓存 x，head 间不得混合分母。
    for (int head = warp; head < heads; head += kWarps) {
        float sumsq = 0.0f;
        for (int column = lane; column < k; column += 32) {
            const float value = static_cast<float>(x_token[head * stride_x_head + column]);
            row[head * k + column] = value;
            sumsq += value * value;
        }
        sumsq = warp_reduce(sumsq, SumOp{});
        if (lane == 0) {
            inv_rms_by_head[head] = rsqrtf(sumsq / static_cast<float>(k) + eps);
        }
    }
    __syncthreads();  // 所有 warp 必须先发布各 head 的 x 与 inv_rms，才能计算 gated 输出。

    // 阶段 2: 归一化、权重乘法、gate 乘法分别舍回 model dtype，跨全部 heads 求 absmax。
    float absmax = 0.0f;
    for (int head = warp; head < heads; head += kWarps) {
        const float inv_rms = inv_rms_by_head[head];
        for (int column = lane; column < k; column += 32) {
            const int row_offset = head * k + column;
            const scalar_t normalized = static_cast<scalar_t>(row[row_offset] * inv_rms);
            const scalar_t weighted =
                static_cast<scalar_t>(static_cast<float>(normalized) * static_cast<float>(weight[column]));
            const float gate_value = static_cast<float>(gate_token[head * stride_gate_head + column]);
            const float silu = gate_value / (1.0f + expf(-gate_value));
            const scalar_t output = static_cast<scalar_t>(static_cast<float>(weighted) * silu);
            const float output_f32 = static_cast<float>(output);
            row[row_offset] = output_f32;
            // fmaxf 的 NaN 口径是 nanmax：NaN payload 不污染同 token 的 scale。
            absmax = fmaxf(absmax, fabsf(output_f32));
        }
    }

    // 阶段 3: token-wide scale 与 out_proj 的 per-row ABI 一致；归约同步也保护 row 的最终写入。
    const float token_absmax = block_reduce(absmax, 0.0f, warp_scratch, MaxOp{});
    const float token_scale = QuantPolicy::scale(token_absmax);
    if (threadIdx.x == 0) {
        scale[token] = token_scale;
    }
    const float inv_scale = 1.0f / token_scale;
    for (int index = threadIdx.x; index < heads * k; index += blockDim.x) {
        const int head = index / k;
        const int column = index - head * k;
        q_token[head * stride_q_head + column] = QuantPolicy::quantize(row[index], token_scale, inv_scale);
    }
}

void check_common_inputs(const at::Tensor &x, const at::Tensor &gate, const at::Tensor &weight) {
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(gate.is_cuda() && weight.is_cuda(), "gate and weight must be on CUDA");
    TORCH_CHECK(x.device() == gate.device() && x.device() == weight.device(),
                "x, gate, and weight must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "operators.recurrent.gdn.cuda only supports fp16/bf16 x, got ", x.scalar_type());
    TORCH_CHECK(gate.scalar_type() == x.scalar_type() && weight.scalar_type() == x.scalar_type(),
                "gate and weight dtypes must match x");
    TORCH_CHECK(x.dim() == 3, "x must have shape [M, H, K]");
    TORCH_CHECK(x.sizes() == gate.sizes(), "x and gate must have identical shapes");
    TORCH_CHECK(x.stride(2) == 1 && gate.stride(2) == 1, "x and gate must have a contiguous last dimension");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(2), "weight must have shape [K]");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(x.size(1) > 0, "H must be positive");
    TORCH_CHECK(x.size(2) > 0, "K must be positive");
}

// INT8/FP8 入口共用的 host skeleton：校验、smem 预算、dispatch 与 launch 只随 payload dtype 和
// QuantPolicy 变化。
template <typename QuantPolicy>
std::vector<at::Tensor> gated_rmsnorm_quant_cuda_impl(const at::Tensor &x, const at::Tensor &gate,
                                                      const at::Tensor &weight, double eps,
                                                      at::ScalarType payload_dtype) {
    check_common_inputs(x, gate, weight);
    const at::cuda::CUDAGuard guard(x.device());

    const int64_t m = x.size(0);
    const int64_t heads = x.size(1);
    const int64_t k = x.size(2);
    TORCH_CHECK(heads <= std::numeric_limits<int>::max(), "H exceeds CUDA kernel index range: ", heads);
    TORCH_CHECK(k <= std::numeric_limits<int>::max(), "K exceeds CUDA kernel index range: ", k);

    auto q = at::empty(x.sizes(), x.options().dtype(payload_dtype));  // [M, H, K]
    auto scale = at::empty({m}, x.options().dtype(at::kFloat));       // [M]
    if (m > 0) {
        const size_t row_elements = static_cast<size_t>(heads) * static_cast<size_t>(k);
        const size_t smem = (row_elements + static_cast<size_t>(heads) + kWarps) * sizeof(float);
        int max_smem = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, x.device().index()));
        TORCH_CHECK(smem <= static_cast<size_t>(max_smem), "operators.recurrent.gdn.cuda needs ", smem,
                    " bytes of dynamic shared memory for H=", heads, ", K=", k, " but this device allows ", max_smem);

        auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_SWITCH(
            x.scalar_type(), "gated_rmsnorm_quant_cuda_impl", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                auto kernel = gated_rmsnorm_quant_kernel<scalar_t, QuantPolicy>;
                C10_CUDA_CHECK(
                    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
                const auto *x_ptr = x.data_ptr<scalar_t>();
                const auto *gate_ptr = gate.data_ptr<scalar_t>();
                const auto *weight_ptr = weight.data_ptr<scalar_t>();
                auto *q_ptr = reinterpret_cast<typename QuantPolicy::payload_t *>(q.data_ptr());
                kernel<<<static_cast<unsigned int>(m), kThreads, smem, stream>>>(
                    x_ptr, gate_ptr, weight_ptr, q_ptr, scale.data_ptr<float>(), static_cast<int>(heads),
                    static_cast<int>(k), static_cast<float>(eps), x.stride(0), x.stride(1), gate.stride(0),
                    gate.stride(1), q.stride(0), q.stride(1));
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {q, scale};
}

}  // namespace

/// \brief 融合 Qwen3.5 GDN Gated RMSNorm 与 per-token FP8 E4M3 动态量化。
/// \param x [M, H, K] FP16/BF16 CUDA recurrent readout，最后一维连续。
/// \param gate [M, H, K] FP16/BF16 CUDA gate z，与 x 同 shape/dtype/device/末维 layout。
/// \param weight [K] FP16/BF16 CUDA RMSNorm weight，与 x 同 dtype/device 且连续。
/// \param eps RMSNorm epsilon。
/// \return {q, scale}：q 为 [M, H, K] float8_e4m3fn，scale 为 [M] float32。
///
/// 每个 head 独立 RMSNorm，单个 token 的全部 heads 共用一个 FP8 scale，因而 q 可直接展平为
/// [M, H*K] 交给 out_proj。入口在当前 CUDA stream 异步执行，无 host 同步且可被 CUDA graph
/// 捕获；[H, K] 过大而无法容纳 FP32 shared memory 时显式报错，不提供精度或 backend fallback。
/// NaN 不进入 absmax 但保留 payload；Inf gated 输出饱和到 +/-448，scale 可为 Inf。
/// BF16 极小非零 scale 保留 FP32 subnormal；reciprocal 溢出时以直接除法量化。
std::vector<at::Tensor> gated_rmsnorm_quantized_fp8_cuda(const at::Tensor &x, const at::Tensor &gate,
                                                         const at::Tensor &weight, double eps) {
    return gated_rmsnorm_quant_cuda_impl<Fp8Policy>(x, gate, weight, eps, at::kFloat8_e4m3fn);
}

/// \brief 融合 Qwen3.5 GDN Gated RMSNorm 与 per-token 对称 INT8 动态量化。
/// \param x [M, H, K] FP16/BF16 CUDA recurrent readout，最后一维连续。
/// \param gate [M, H, K] FP16/BF16 CUDA gate z，与 x 同 shape/dtype/device/末维 layout。
/// \param weight [K] FP16/BF16 CUDA RMSNorm weight，与 x 同 dtype/device 且连续。
/// \param eps RMSNorm epsilon。
/// \return {q, scale}：q 为 [M, H, K] int8，scale 为 [M] float32。
///
/// 与 FP8 版本共用同一 kernel 模板、host skeleton 与 shared memory 布局，只有量化尾段不同
/// （Int8Policy）；每个 head 独立 RMSNorm，单个 token 的全部 heads 共用一个 scale。
std::vector<at::Tensor> gated_rmsnorm_quantized_cuda(const at::Tensor &x, const at::Tensor &gate,
                                                     const at::Tensor &weight, double eps) {
    return gated_rmsnorm_quant_cuda_impl<Int8Policy>(x, gate, weight, eps, at::kChar);
}

}  // namespace nano_gdn

namespace nano_gdn {
// 定义在 causal_conv_update_qkv.cu；整个 extension 只能有一处 PYBIND11_MODULE，新入口在这里
// 前置声明后注册。
std::vector<at::Tensor> causal_conv_update_qkv_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                                    const at::Tensor &weight, const at::Tensor &state_slots,
                                                    int64_t num_key_heads, int64_t head_dim);
at::Tensor causal_conv_update_packed_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                          const at::Tensor &weight, const at::Tensor &state_slots, bool programmatic);
at::Tensor causal_conv_update_packed_multi_cuda(const at::Tensor &projected_qkv, const at::Tensor &conv_state,
                                                const at::Tensor &weight, const at::Tensor &state_slots,
                                                const at::Tensor &out_slots, const at::Tensor &verify_cu,
                                                bool programmatic);
// 定义在 causal_conv_prefill.cu。
at::Tensor causal_conv1d_prefill_varlen_cuda(const at::Tensor &x, const at::Tensor &weight, const at::Tensor &cu,
                                            const c10::optional<at::Tensor> &state,
                                            const c10::optional<at::Tensor> &slots);
// 定义在 gdn_decode_core.cu。
at::Tensor gdn_decode_core_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &A_log,
                                       const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                       const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                       double state_scale_min, const at::Tensor &state_slots, int64_t num_key_heads,
                                       int64_t head_dim, double scale, double eps);
at::Tensor gdn_decode_core_gated_norm_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                  const at::Tensor &output_gate, const at::Tensor &A_log,
                                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                  const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                                  double state_scale_min, const at::Tensor &state_slots,
                                                  const at::Tensor &norm_weight, int64_t num_key_heads,
                                                  int64_t head_dim, double scale, double recurrence_eps,
                                                  double norm_eps, const c10::optional<at::Tensor> &conv_state,
                                                  const c10::optional<at::Tensor> &conv_weight, bool programmatic);
std::map<std::string, int64_t> gdn_decode_core_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_fp8_kernel_attributes();
at::Tensor gdn_decode_core_gated_norm_multi_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                        const at::Tensor &output_gate, const at::Tensor &A_log,
                                                        const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                        const c10::optional<at::Tensor> &state_scale,
                                                        double state_qmax, double state_scale_min,
                                                        const at::Tensor &state_slots, const at::Tensor &out_slots,
                                                        const at::Tensor &verify_cu, const at::Tensor &norm_weight,
                                                        int64_t num_key_heads, int64_t head_dim, double scale,
                                                        double recurrence_eps, double norm_eps, bool programmatic);
std::vector<at::Tensor> gdn_decode_core_gated_norm_quant_packed_cuda(
    const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &output_gate, const at::Tensor &A_log,
    const at::Tensor &dt_bias, const at::Tensor &recurrent_state, const c10::optional<at::Tensor> &state_scale,
    double state_qmax, double state_scale_min, const at::Tensor &state_slots, const at::Tensor &norm_weight,
    const at::Tensor &token_counters, int64_t num_key_heads, int64_t head_dim, double scale, double recurrence_eps,
    double norm_eps, bool fp8, const c10::optional<at::Tensor> &conv_state,
    const c10::optional<at::Tensor> &conv_weight, bool programmatic);
std::vector<at::Tensor> gdn_decode_core_gated_norm_quant_multi_packed_cuda(
    const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &output_gate, const at::Tensor &A_log,
    const at::Tensor &dt_bias, const at::Tensor &recurrent_state, const c10::optional<at::Tensor> &state_scale,
    double state_qmax, double state_scale_min, const at::Tensor &state_slots, const at::Tensor &out_slots,
    const at::Tensor &verify_cu, const at::Tensor &norm_weight, const at::Tensor &token_counters,
    int64_t num_key_heads, int64_t head_dim, double scale, double recurrence_eps, double norm_eps, bool fp8,
    bool programmatic);
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_int8_kernel_attributes();
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_fp8_kernel_attributes();
// 定义在 checkpoint_quant.cu。
void checkpoint_quantize_state_cuda(const at::Tensor &src, const at::Tensor &q, const at::Tensor &scale, double qmax,
                                    double scale_min);
void checkpoint_dequantize_state_cuda(const at::Tensor &q, const at::Tensor &scale, const at::Tensor &dst);
void checkpoint_gather_flashinfer_cuda(const at::Tensor &pool, const c10::optional<at::Tensor> &scales,
                                       const at::Tensor &rows, const at::Tensor &dst);
void checkpoint_scatter_flashinfer_cuda(const at::Tensor &src, const at::Tensor &pool,
                                        const c10::optional<at::Tensor> &scales, const at::Tensor &rows,
                                        double qmax, double scale_min);
}  // namespace nano_gdn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.recurrent.gdn CUDA backend";
    m.def("causal_conv1d_prefill_varlen", &nano_gdn::causal_conv1d_prefill_varlen_cuda, py::arg("x"), py::arg("weight"),
          py::arg("cu_seqlens"), py::arg("conv_state"), py::arg("state_slots"));
    m.def("gated_rmsnorm_quantized_fp8", &nano_gdn::gated_rmsnorm_quantized_fp8_cuda, py::arg("x"), py::arg("gate"),
          py::arg("weight"), py::arg("eps"));
    m.def("gated_rmsnorm_quantized", &nano_gdn::gated_rmsnorm_quantized_cuda, py::arg("x"), py::arg("gate"),
          py::arg("weight"), py::arg("eps"));
    m.def("causal_conv_update_qkv", &nano_gdn::causal_conv_update_qkv_cuda, py::arg("projected_qkv"),
          py::arg("conv_state"), py::arg("weight"), py::arg("state_slots"), py::arg("num_key_heads"),
          py::arg("head_dim"));
    m.def("causal_conv_update_packed", &nano_gdn::causal_conv_update_packed_cuda, py::arg("projected_qkv"),
          py::arg("conv_state"), py::arg("weight"), py::arg("state_slots"), py::arg("programmatic"));
    m.def("gdn_decode_core_packed", &nano_gdn::gdn_decode_core_packed_cuda, py::arg("mixed_qkv"), py::arg("ba"),
          py::arg("A_log"), py::arg("dt_bias"), py::arg("recurrent_state"), py::arg("state_scale"),
          py::arg("state_qmax"), py::arg("state_scale_min"), py::arg("state_slots"), py::arg("num_key_heads"),
          py::arg("head_dim"), py::arg("scale"), py::arg("eps"));
    m.def("gdn_decode_core_gated_norm_packed", &nano_gdn::gdn_decode_core_gated_norm_packed_cuda,
          py::arg("mixed_qkv"), py::arg("ba"), py::arg("output_gate"), py::arg("A_log"), py::arg("dt_bias"),
          py::arg("recurrent_state"), py::arg("state_scale"), py::arg("state_qmax"), py::arg("state_scale_min"),
          py::arg("state_slots"), py::arg("norm_weight"), py::arg("num_key_heads"), py::arg("head_dim"),
          py::arg("scale"), py::arg("recurrence_eps"), py::arg("norm_eps"), py::arg("conv_state"),
          py::arg("conv_weight"), py::arg("programmatic"));
    m.def("causal_conv_update_packed_multi", &nano_gdn::causal_conv_update_packed_multi_cuda,
          py::arg("projected_qkv"), py::arg("conv_state"), py::arg("weight"), py::arg("state_slots"),
          py::arg("out_slots"), py::arg("verify_cu"), py::arg("programmatic"));
    m.def("gdn_decode_core_gated_norm_multi_packed", &nano_gdn::gdn_decode_core_gated_norm_multi_packed_cuda,
          py::arg("mixed_qkv"), py::arg("ba"), py::arg("output_gate"), py::arg("A_log"), py::arg("dt_bias"),
          py::arg("recurrent_state"), py::arg("state_scale"), py::arg("state_qmax"), py::arg("state_scale_min"),
          py::arg("state_slots"), py::arg("out_slots"), py::arg("verify_cu"), py::arg("norm_weight"),
          py::arg("num_key_heads"), py::arg("head_dim"), py::arg("scale"), py::arg("recurrence_eps"),
          py::arg("norm_eps"), py::arg("programmatic"));
    m.def("gdn_decode_core_gated_norm_quant_packed", &nano_gdn::gdn_decode_core_gated_norm_quant_packed_cuda,
          py::arg("mixed_qkv"), py::arg("ba"), py::arg("output_gate"), py::arg("A_log"), py::arg("dt_bias"),
          py::arg("recurrent_state"), py::arg("state_scale"), py::arg("state_qmax"), py::arg("state_scale_min"),
          py::arg("state_slots"), py::arg("norm_weight"), py::arg("token_counters"), py::arg("num_key_heads"),
          py::arg("head_dim"), py::arg("scale"), py::arg("recurrence_eps"), py::arg("norm_eps"), py::arg("fp8"),
          py::arg("conv_state"), py::arg("conv_weight"), py::arg("programmatic"));
    m.def("gdn_decode_core_gated_norm_quant_multi_packed",
          &nano_gdn::gdn_decode_core_gated_norm_quant_multi_packed_cuda, py::arg("mixed_qkv"), py::arg("ba"),
          py::arg("output_gate"), py::arg("A_log"), py::arg("dt_bias"), py::arg("recurrent_state"),
          py::arg("state_scale"), py::arg("state_qmax"), py::arg("state_scale_min"), py::arg("state_slots"),
          py::arg("out_slots"), py::arg("verify_cu"), py::arg("norm_weight"), py::arg("token_counters"),
          py::arg("num_key_heads"), py::arg("head_dim"), py::arg("scale"), py::arg("recurrence_eps"),
          py::arg("norm_eps"), py::arg("fp8"), py::arg("programmatic"));
    m.def("gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_multi_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_multi_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_multi_int8_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_multi_int8_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_multi_fp8_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_multi_fp8_kernel_attributes);
    m.def("gdn_decode_core_kernel_attributes", &nano_gdn::gdn_decode_core_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_kernel_attributes", &nano_gdn::gdn_decode_core_gated_norm_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_int8_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_int8_kernel_attributes);
    m.def("gdn_decode_core_gated_norm_fp8_kernel_attributes",
          &nano_gdn::gdn_decode_core_gated_norm_fp8_kernel_attributes);
    m.def("checkpoint_quantize_state", &nano_gdn::checkpoint_quantize_state_cuda, py::arg("src"), py::arg("q"),
          py::arg("scale"), py::arg("qmax"), py::arg("scale_min"));
    m.def("checkpoint_dequantize_state", &nano_gdn::checkpoint_dequantize_state_cuda, py::arg("q"),
          py::arg("scale"), py::arg("dst"));
    m.def("checkpoint_gather_flashinfer", &nano_gdn::checkpoint_gather_flashinfer_cuda, py::arg("pool"),
          py::arg("scales"), py::arg("rows"), py::arg("dst"));
    m.def("checkpoint_scatter_flashinfer", &nano_gdn::checkpoint_scatter_flashinfer_cuda, py::arg("src"),
          py::arg("pool"), py::arg("scales"), py::arg("rows"), py::arg("qmax"), py::arg("scale_min"));
}
