// GDN 前缀检查点递归状态的 INT8 / FP8 量化与反量化：每（层，头，v）列沿 K 归约一个 FP32 缩放因子。
//
//   FP32 state (L, HV, K, V) --列 absmax over K--> scale (L, HV, V) --KVInt8Policy / KVFp8Policy--> payload
//
// 每个 warp 处理一个（层，头）的 32 列 V 段，lane 独占一列、顺序扫完整列 K：列 absmax 不需要跨线程
// 归约，每一行 32 个 lane 的访问是连续的 128 B。舍入、缩放因子下限与非有限列收敛沿用 KV 的 policy
// （__fdiv_rn；INT8 round-half-up，FP8 钳位到 ±qmax 后 RN 转 E4M3），与 PyTorch oracle
// （operators/recurrent/gdn/pytorch/checkpoint_quant.py）逐位一致。负载格式由目标张量 dtype 决定。
// 层维允许任意步长（检查点池 [:, slot] 视图），层内 (HV, K, V) 连续。

#include "../../../kv/cuda/kv_quant_policy.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <cstdint>

namespace nano_gdn {

namespace {

using nano_kv_cache::absmax_with_nonfinite;
using nano_kv_cache::KVFp8Policy;
using nano_kv_cache::KVInt8Policy;

constexpr int kLanes = 32;
constexpr int kWarpsPerBlock = 4;

/// \brief 一个 lane 对应的列：warp 号决定（层，头，V 段），lane 决定段内列。
struct ColumnIndex {
    int64_t layer;
    int64_t head_offset;  // 头内首行该列的元素偏移：head * K * V + v
    int64_t scale_offset;  // 缩放因子页内偏移：head * V + v
    bool valid;
};

__device__ __forceinline__ ColumnIndex column_index(int heads, int key_dim, int value_dim, int value_tiles,
                                                    int64_t num_tiles) {
    const int64_t tile = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kLanes;
    const int v = static_cast<int>(tile % value_tiles) * kLanes + threadIdx.x % kLanes;
    const int64_t layer_head = tile / value_tiles;
    const int64_t head = layer_head % heads;
    return {layer_head / heads, head * key_dim * value_dim + v, head * value_dim + v,
            tile < num_tiles && v < value_dim};
}

// 检查点量化：一个 lane 两遍扫同一列 K，第一遍求 absmax，第二遍按 Policy 写 8-bit 负载。
// 列之间没有 warp 级同步，尾段（v >= V）与多余 warp 直接退出。
template <typename Policy>
__global__ void quantize_state_kernel(const float *__restrict__ src,  // (L, HV, K, V):(src_layer_stride, K*V, V, 1)
                                      typename Policy::payload_t *__restrict__ q,  // (L, HV, K, V):(q_layer_stride, K*V, V, 1)
                                      float *__restrict__ scale,      // (L, HV, V):(scale_layer_stride, V, 1)
                                      int64_t src_layer_stride, int64_t q_layer_stride, int64_t scale_layer_stride,
                                      int heads, int key_dim, int value_dim, int value_tiles, int64_t num_tiles,
                                      float qmax, float scale_min) {
    const ColumnIndex col = column_index(heads, key_dim, value_dim, value_tiles, num_tiles);
    if (!col.valid) {
        return;
    }
    const float *column = src + col.layer * src_layer_stride + col.head_offset;

    // 阶段 1: 列 absmax；任一非有限元素使整列 invalid（负载 0、缩放因子 1）。
    float absmax = 0.0f;
    for (int k = 0; k < key_dim; ++k) {
        absmax = absmax_with_nonfinite(absmax, column[static_cast<int64_t>(k) * value_dim]);
    }
    const bool invalid = !isfinite(absmax);
    const float column_scale = Policy::scale(absmax, qmax, scale_min, invalid);

    // 阶段 2: 按列缩放因子量化；第二遍读同一列，命中 L1/L2。
    typename Policy::payload_t *out = q + col.layer * q_layer_stride + col.head_offset;
    for (int k = 0; k < key_dim; ++k) {
        const int64_t offset = static_cast<int64_t>(k) * value_dim;
        out[offset] = Policy::quantize(column[offset], column_scale, -qmax, qmax, invalid);
    }
    scale[col.layer * scale_layer_stride + col.scale_offset] = column_scale;
}

// 检查点反量化：映射与 quantize_state_kernel 相同，每列一次载入缩放因子，逐行 float(负载) × scale 写 FP32。
template <typename Payload>
__global__ void dequantize_state_kernel(const Payload *__restrict__ q,    // (L, HV, K, V):(q_layer_stride, K*V, V, 1)
                                        const float *__restrict__ scale,  // (L, HV, V):(scale_layer_stride, V, 1)
                                        float *__restrict__ dst,  // (L, HV, K, V):(dst_layer_stride, K*V, V, 1)
                                        int64_t q_layer_stride, int64_t scale_layer_stride, int64_t dst_layer_stride,
                                        int heads, int key_dim, int value_dim, int value_tiles, int64_t num_tiles) {
    const ColumnIndex col = column_index(heads, key_dim, value_dim, value_tiles, num_tiles);
    if (!col.valid) {
        return;
    }
    const float column_scale = scale[col.layer * scale_layer_stride + col.scale_offset];
    const Payload *column = q + col.layer * q_layer_stride + col.head_offset;
    float *out = dst + col.layer * dst_layer_stride + col.head_offset;
    for (int k = 0; k < key_dim; ++k) {
        const int64_t offset = static_cast<int64_t>(k) * value_dim;
        out[offset] = static_cast<float>(column[offset]) * column_scale;
    }
}

/// \brief 校验 (L, HV, K, V) 或 (L, HV, V) 视图：dtype、形状、设备，以及层内连续（层维步长任意）。
void check_state_view(const char *name, const at::Tensor &tensor, at::ScalarType dtype, at::IntArrayRef shape,
                      const at::Device &device) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == device, name, " must be on ", device, ", got ",
                tensor.device());
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " must be ", dtype, ", got ", tensor.scalar_type());
    TORCH_CHECK(tensor.sizes() == shape, name, " must have shape ", shape, ", got ", tensor.sizes());
    int64_t expected = 1;
    for (int64_t dim = tensor.dim() - 1; dim >= 1; --dim) {
        TORCH_CHECK(tensor.size(dim) == 1 || tensor.stride(dim) == expected, name,
                    " must be contiguous within a layer, got strides ", tensor.strides());
        expected *= tensor.size(dim);
    }
}

struct LaunchShape {
    int heads, key_dim, value_dim, value_tiles;
    int64_t num_tiles;
    dim3 grid;
};

LaunchShape launch_shape(const at::Tensor &state) {
    TORCH_CHECK(state.dim() == 4, "GDN checkpoint recurrent state must be (layers, heads, K, V), got ",
                state.sizes());
    const int heads = static_cast<int>(state.size(1));
    const int key_dim = static_cast<int>(state.size(2));
    const int value_dim = static_cast<int>(state.size(3));
    const int value_tiles = (value_dim + kLanes - 1) / kLanes;
    const int64_t num_tiles = state.size(0) * heads * value_tiles;
    return {heads, key_dim, value_dim, value_tiles, num_tiles,
            dim3(static_cast<unsigned int>((num_tiles + kWarpsPerBlock - 1) / kWarpsPerBlock))};
}

}  // namespace

/// \brief 量化 GDN 检查点递归状态：每（层，头，v）列沿 K 一个 FP32 缩放因子。
/// \param src (L, HV, K, V) FP32 CUDA，层内连续（strides[1:] = (K*V, V, 1)），层维步长任意。
/// \param q 与 src 同形状、同布局约束的 int8 或 float8_e4m3fn 目标，原地写入；dtype 决定负载格式。
/// \param scale (L, HV, V) FP32 目标，层内连续，原地写入。
/// \param qmax 对称量化上界（INT8 为 127，FP8 为 448）；负载钳位到 [-qmax, qmax]。
/// \param scale_min 缩放因子下限。
///
/// 在调用方当前 CUDA stream 上 launch，无同步、无内部分配，可进入 CUDA graph；引擎只在 graph 外调用。
/// 任一张量设备、dtype、形状或层内布局不符时 TORCH_CHECK 失败。
void checkpoint_quantize_state_cuda(const at::Tensor &src, const at::Tensor &q, const at::Tensor &scale, double qmax,
                                    double scale_min) {
    const LaunchShape shape = launch_shape(src);
    const int64_t layers = src.size(0);
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8 || q.scalar_type() == at::kChar, "q must be int8 or float8_e4m3fn, got ", q.scalar_type());
    check_state_view("src", src, at::kFloat, src.sizes(), src.device());
    check_state_view("q", q, q.scalar_type(), src.sizes(), src.device());
    check_state_view("scale", scale, at::kFloat, {layers, shape.heads, shape.value_dim}, src.device());
    if (shape.num_tiles == 0 || shape.key_dim == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(src.device());
    auto launch = [&](auto kernel, auto *payload) {
        kernel<<<shape.grid, kLanes * kWarpsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
            src.data_ptr<float>(), payload, scale.data_ptr<float>(), src.stride(0), q.stride(0), scale.stride(0),
            shape.heads, shape.key_dim, shape.value_dim, shape.value_tiles, shape.num_tiles,
            static_cast<float>(qmax), static_cast<float>(scale_min));
    };
    if (fp8) {
        launch(quantize_state_kernel<KVFp8Policy>, static_cast<__nv_fp8_e4m3 *>(q.data_ptr()));
    } else {
        launch(quantize_state_kernel<KVInt8Policy>, q.data_ptr<int8_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/// \brief checkpoint_quantize_state_cuda 的逆：dst = float(q) * scale，按列广播缩放因子。
/// \param q (L, HV, K, V) int8 或 float8_e4m3fn CUDA，层内连续，层维步长任意。
/// \param scale (L, HV, V) FP32，层内连续。
/// \param dst 与 q 同形状的 FP32 目标（通常是活动池 [:, slot] 视图），原地写入。
///
/// stream、graph 与报错口径同 checkpoint_quantize_state_cuda。
void checkpoint_dequantize_state_cuda(const at::Tensor &q, const at::Tensor &scale, const at::Tensor &dst) {
    const LaunchShape shape = launch_shape(q);
    const int64_t layers = q.size(0);
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8 || q.scalar_type() == at::kChar, "q must be int8 or float8_e4m3fn, got ", q.scalar_type());
    check_state_view("q", q, q.scalar_type(), q.sizes(), q.device());
    check_state_view("scale", scale, at::kFloat, {layers, shape.heads, shape.value_dim}, q.device());
    check_state_view("dst", dst, at::kFloat, q.sizes(), q.device());
    if (shape.num_tiles == 0 || shape.key_dim == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(q.device());
    auto launch = [&](auto kernel, const auto *payload) {
        kernel<<<shape.grid, kLanes * kWarpsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
            payload, scale.data_ptr<float>(), dst.data_ptr<float>(), q.stride(0), scale.stride(0), dst.stride(0),
            shape.heads, shape.key_dim, shape.value_dim, shape.value_tiles, shape.num_tiles);
    };
    if (fp8) {
        launch(dequantize_state_kernel<__nv_fp8_e4m3>, static_cast<const __nv_fp8_e4m3 *>(q.data_ptr()));
    } else {
        launch(dequantize_state_kernel<int8_t>, q.data_ptr<int8_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_gdn
