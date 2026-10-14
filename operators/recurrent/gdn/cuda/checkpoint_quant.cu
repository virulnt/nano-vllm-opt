// GDN FP8 状态：检查点编解码，以及 FlashInfer 与状态池之间的布局转换。
//
//   FP32/BF16 [L,HV,K,V] -> 沿 K 求列 absmax -> FP8 payload + FP32 scale [L,HV,V]
//   pool [N,H,K,V] <-> gather/scatter + 转置 <-> FlashInfer [N,H,V,K]
//
// 量化复用 KVFp8Policy：scale 有下限，非有限列写 payload=0、scale=1。
// 检查点层内连续，层维可带步长；数值对照见 tests/oracles/gdn/checkpoint_quant.py。

#include "../../../kv/cuda/kv_quant_policy.cuh"
#include "fp8_state_codec.cuh"

#include <cassert>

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

// 一个 lane 独占一列：扫 K 求 absmax -> 再扫 K 量化，无跨线程归约。
// warp 访问相邻 V 列；尾列和多余 warp 可直接退出。
template <typename Policy, typename Src>
__global__ void quantize_state_kernel(const Src *__restrict__ src,  // (L, HV, K, V):(src_layer_stride, K*V, V, 1)
                                      typename Policy::payload_t *__restrict__ q,  // (L, HV, K, V):(q_layer_stride, K*V, V, 1)
                                      float *__restrict__ scale,      // (L, HV, V):(scale_layer_stride, V, 1)
                                      int64_t src_layer_stride, int64_t q_layer_stride, int64_t scale_layer_stride,
                                      int heads, int key_dim, int value_dim, int value_tiles, int64_t num_tiles,
                                      float qmax, float scale_min) {
    const ColumnIndex col = column_index(heads, key_dim, value_dim, value_tiles, num_tiles);
    if (!col.valid) {
        return;
    }
    const Src *column = src + col.layer * src_layer_stride + col.head_offset;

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

// 检查点反量化：映射与 quantize_state_kernel 相同，每列一次载入缩放因子，逐行 float(负载) × scale 写 FP32/BF16。
template <typename Payload, typename Dst>
__global__ void dequantize_state_kernel(const Payload *__restrict__ q,    // (L, HV, K, V):(q_layer_stride, K*V, V, 1)
                                        const float *__restrict__ scale,  // (L, HV, V):(scale_layer_stride, V, 1)
                                        Dst *__restrict__ dst,  // (L, HV, K, V):(dst_layer_stride, K*V, V, 1)
                                        int64_t q_layer_stride, int64_t scale_layer_stride, int64_t dst_layer_stride,
                                        int heads, int key_dim, int value_dim, int value_tiles, int64_t num_tiles) {
    const ColumnIndex col = column_index(heads, key_dim, value_dim, value_tiles, num_tiles);
    if (!col.valid) {
        return;
    }
    const float column_scale = scale[col.layer * scale_layer_stride + col.scale_offset];
    const Payload *column = q + col.layer * q_layer_stride + col.head_offset;
    Dst *out = dst + col.layer * dst_layer_stride + col.head_offset;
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
/// \param src (L, HV, K, V) FP32/BF16 CUDA，层内连续（strides[1:] = (K*V, V, 1)），层维步长任意。
/// \param q 与 src 同形状、同布局约束的 float8_e4m3fn 目标，原地写入；dtype 决定负载格式。
/// \param scale (L, HV, V) FP32 目标，层内连续，原地写入。
/// \param qmax 对称量化上界（FP8 为 448）；负载钳位到 [-qmax, qmax]。
/// \param scale_min 缩放因子下限。
///
/// 在调用方当前 CUDA stream 上 launch，无同步、无内部分配，可进入 CUDA graph；引擎只在 graph 外调用。
/// 任一张量设备、dtype、形状或层内布局不符时 TORCH_CHECK 失败。
void checkpoint_quantize_state_cuda(const at::Tensor &src, const at::Tensor &q, const at::Tensor &scale, double qmax,
                                    double scale_min) {
    const LaunchShape shape = launch_shape(src);
    const int64_t layers = src.size(0);
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8, "q must be float8_e4m3fn, got ", q.scalar_type());
    TORCH_CHECK(src.scalar_type() == at::kFloat || src.scalar_type() == at::kBFloat16, "src must be FP32/BF16");
    check_state_view("src", src, src.scalar_type(), src.sizes(), src.device());
    check_state_view("q", q, q.scalar_type(), src.sizes(), src.device());
    check_state_view("scale", scale, at::kFloat, {layers, shape.heads, shape.value_dim}, src.device());
    if (shape.num_tiles == 0 || shape.key_dim == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(src.device());
    auto launch = [&](auto kernel, const auto *input) {
        kernel<<<shape.grid, kLanes * kWarpsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
            input, static_cast<__nv_fp8_e4m3 *>(q.data_ptr()), scale.data_ptr<float>(),
            src.stride(0), q.stride(0), scale.stride(0),
            shape.heads, shape.key_dim, shape.value_dim, shape.value_tiles, shape.num_tiles,
            static_cast<float>(qmax), static_cast<float>(scale_min));
    };
        if (src.scalar_type() == at::kBFloat16)
        launch(quantize_state_kernel<KVFp8Policy, at::BFloat16>, src.data_ptr<at::BFloat16>());
    else
        launch(quantize_state_kernel<KVFp8Policy, float>, src.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/// \brief checkpoint_quantize_state_cuda 的逆：dst = float(q) * scale，按列广播缩放因子。
/// \param q (L, HV, K, V) float8_e4m3fn CUDA，层内连续，层维步长任意。
/// \param scale (L, HV, V) FP32，层内连续。
/// \param dst 与 q 同形状的 FP32/BF16 目标（通常是活动池 [:, slot] 视图），原地写入。
///
/// stream、graph 与报错口径同 checkpoint_quantize_state_cuda。
void checkpoint_dequantize_state_cuda(const at::Tensor &q, const at::Tensor &scale, const at::Tensor &dst) {
    const LaunchShape shape = launch_shape(q);
    const int64_t layers = q.size(0);
    const bool fp8 = q.scalar_type() == at::kFloat8_e4m3fn;
    TORCH_CHECK(fp8, "q must be float8_e4m3fn, got ", q.scalar_type());
    check_state_view("q", q, q.scalar_type(), q.sizes(), q.device());
    check_state_view("scale", scale, at::kFloat, {layers, shape.heads, shape.value_dim}, q.device());
    TORCH_CHECK(dst.scalar_type() == at::kFloat || dst.scalar_type() == at::kBFloat16, "dst must be FP32/BF16");
    check_state_view("dst", dst, dst.scalar_type(), q.sizes(), q.device());
    if (shape.num_tiles == 0 || shape.key_dim == 0) {
        return;
    }
    const c10::cuda::CUDAGuard guard(q.device());
    auto launch = [&](auto kernel, auto *output) {
        kernel<<<shape.grid, kLanes * kWarpsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
            static_cast<const __nv_fp8_e4m3 *>(q.data_ptr()), scale.data_ptr<float>(), output,
            q.stride(0), scale.stride(0), dst.stride(0),
            shape.heads, shape.key_dim, shape.value_dim, shape.value_tiles, shape.num_tiles);
    };
        if (dst.scalar_type() == at::kBFloat16)
        launch(dequantize_state_kernel<__nv_fp8_e4m3, at::BFloat16>, dst.data_ptr<at::BFloat16>());
    else
        launch(dequantize_state_kernel<__nv_fp8_e4m3, float>, dst.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_gdn

namespace nano_gdn {
namespace {
// FP8 scatter：[V,K] -> warp 沿 K 量化 -> shared 转置 -> 池 [K,V]。
// 每 CTA 32 列，各 warp 轮转四列；数值复用 decode codec 与 KV policy。
__global__ void fi_quantize_scatter(const float* src, uint8_t* dst, float* scales,
                                    const int64_t* rows, int64_t pool_rows, int heads, int kd, int vd,
                                    int64_t src_stride, int64_t dst_stride, int64_t scale_stride,
                                    float qmax, float scale_min) {
    // lane 写 k=4*lane 的四个字节；行宽 33 让相邻 lane 落在不同 bank，避免 32 路冲突。
    __shared__ uint8_t tile[128][33];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int n = blockIdx.z, h = blockIdx.y, v0 = blockIdx.x * 32;
    const int64_t row = rows[n];
    assert(row >= 0 && row < pool_rows);
    for (int j = warp; j < 32; j += 8) {
        const int v = v0 + j;
        const int k0 = lane * 4;
        float4 x = make_float4(0, 0, 0, 0);
        if (v < vd) {
            const float* p = src + n * src_stride + (int64_t(h) * vd + v) * kd;
            if (k0 + 3 < kd) x = *reinterpret_cast<const float4*>(p + k0);
            else {
                if (k0 < kd) x.x = p[k0];
                if (k0 + 1 < kd) x.y = p[k0 + 1];
                if (k0 + 2 < kd) x.z = p[k0 + 2];
            }
        }
        float a = fp8_state::max_nan(fabsf(x.x), fabsf(x.y));
        a = fp8_state::max_nan(a, fabsf(x.z));
        a = fp8_state::max_nan(a, fabsf(x.w));
        for (int delta = 16; delta; delta /= 2) a = fp8_state::max_nan(a, __shfl_xor_sync(0xffffffff, a, delta));
        const bool invalid = !isfinite(a);
        const float s = nano_kv_cache::KVFp8Policy::scale(a, qmax, scale_min, invalid);
        const float r = fp8_state::refined_reciprocal(s);
        const float4 ss = make_float4(s, s, s, s), rr = make_float4(r, r, r, r);
        const uint32_t keep = invalid ? 0u : 0xffffffffu;
        uint32_t word;
        word = fp8_state::quantize_x4(x, ss, rr, keep);
        #pragma unroll
        for (int z = 0; z < 4; ++z) tile[k0 + z][j] = (word >> (8 * z)) & 255;
        if (lane == 0 && v < vd) scales[row * scale_stride + h * vd + v] = s;
    }
    // 归约阶段各 warp 独占列；转置写出需要看见全部 warp 的 shared 写入。
    __syncthreads();
    for (int i = threadIdx.x; i < kd * 32; i += blockDim.x) {
        const int k = i / 32, v = v0 + i % 32;
        if (v < vd) dst[row * dst_stride + (int64_t(h) * kd + k) * vd + v] = tile[k][i % 32];
    }
}

// 32x32 shared tile 转置：池侧沿 V，FlashInfer 侧沿 K，保证两侧连续访问。
// gather 同时反量化；BF16 状态在转置时与 FlashInfer FP32 缓冲互转。
template<typename Payload, bool Gather, bool FP8>
__global__ void fi_transpose_pool(const Payload* pool_in, Payload* pool_out, const float* scales,
                                 const float* fi_in, float* fi_out, const int64_t* rows, int64_t pool_rows,
                                 int heads, int kd, int vd, int64_t pool_stride, int64_t scale_stride,
                                 int64_t fi_stride) {
    __shared__ float tile[32][33];
    const int vtile = blockIdx.x % ((vd + 31) / 32), ktile = blockIdx.x / ((vd + 31) / 32);
    const int n = blockIdx.z, h = blockIdx.y;
    const int64_t row = rows[n];
    assert(row >= 0 && row < pool_rows);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        const int k = ktile * 32 + i / 32, v = vtile * 32 + i % 32;
        if (k < kd && v < vd) {
            if constexpr (Gather) {
                float value;
                if constexpr (FP8) value = fp8_state::dequant_x4(uint32_t(pool_in[row * pool_stride + (int64_t(h) * kd + k) * vd + v])).x;
                else value = float(pool_in[row * pool_stride + (int64_t(h) * kd + k) * vd + v]);
                if (scales) value *= scales[row * scale_stride + h * vd + v];
                tile[i / 32][i % 32] = value;
            }
        }
        if constexpr (!Gather) {
            const int vk_v = vtile * 32 + i / 32, vk_k = ktile * 32 + i % 32;
            if (vk_v < vd && vk_k < kd)
                tile[i / 32][i % 32] = fi_in[n * fi_stride + (int64_t(h) * vd + vk_v) * kd + vk_k];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        if constexpr (Gather) {
            const int v = vtile * 32 + i / 32, k = ktile * 32 + i % 32;
            if (v < vd && k < kd) fi_out[n * fi_stride + (int64_t(h) * vd + v) * kd + k] = tile[i % 32][i / 32];
        } else {
            const int k = ktile * 32 + i / 32, v = vtile * 32 + i % 32;
            if (k < kd && v < vd) pool_out[row * pool_stride + (int64_t(h) * kd + k) * vd + v] = tile[i % 32][i / 32];
        }
    }
}

void check_fi_io(const at::Tensor& fi, const at::Tensor& pool, const c10::optional<at::Tensor>& scales,
                 const at::Tensor& rows) {
    TORCH_CHECK(fi.is_cuda() && pool.is_cuda() && fi.device() == pool.device(), "state tensors must share CUDA device");
    TORCH_CHECK(fi.scalar_type() == at::kFloat && fi.dim() == 4 && fi.is_contiguous(), "FlashInfer state must be contiguous FP32 (N,H,V,K)");
    TORCH_CHECK(pool.dim() == 4 && pool.size(1) == fi.size(1) && pool.size(2) == fi.size(3) && pool.size(3) == fi.size(2), "pool must be (capacity,H,K,V)");
    TORCH_CHECK(pool.stride(3) == 1 && pool.stride(2) == pool.size(3) && pool.stride(1) == pool.size(2) * pool.size(3), "pool rows must be contiguous");
    TORCH_CHECK(rows.is_cuda() && rows.device() == fi.device() && rows.scalar_type() == at::kLong && rows.is_contiguous() && rows.dim() == 1 && rows.numel() == fi.size(0), "rows must be CUDA int64 (N,)");
    const auto dtype = pool.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kFloat8_e4m3fn,
                "pool must be FP32/BF16/FP8");
    if (dtype == at::kFloat8_e4m3fn) {
        TORCH_CHECK(scales.has_value(), "8-bit state requires scales");
        const auto& s = *scales;
        TORCH_CHECK(s.is_cuda() && s.device() == fi.device() && s.scalar_type() == at::kFloat && s.dim() == 3 && s.size(0) == pool.size(0) && s.size(1) == pool.size(1) && s.size(2) == pool.size(3) && s.stride(2) == 1 && s.stride(1) == s.size(2), "scales must be row-contiguous FP32 (capacity,H,V)");
    } else TORCH_CHECK(!scales.has_value(), "FP32/BF16 pool must not carry scales");
}
} // namespace

/// \brief 池行直接 gather 并反量化/转置到 FlashInfer FP32 (N,H,V,K)。
/// \param pool CUDA (capacity,H,K,V)，FP32/BF16/FP8，行内连续；scales 为可选 FP32 (capacity,H,V)。
/// \param rows 同设备 int64 (N,)，索引越界由 device assert 拒绝。
/// \param dst 连续 FP32 (N,H,V,K)，原地写入；当前 stream，无同步、分配，可捕获 graph。
void checkpoint_gather_flashinfer_cuda(const at::Tensor& pool, const c10::optional<at::Tensor>& scales,
                                       const at::Tensor& rows, const at::Tensor& dst) {
    check_fi_io(dst, pool, scales, rows);
    if (!dst.numel()) return;
    const c10::cuda::CUDAGuard guard(dst.device());
    const int h = pool.size(1), k = pool.size(2), v = pool.size(3);
    const dim3 grid(((k + 31) / 32) * ((v + 31) / 32), h, dst.size(0));
    const float* s = scales ? scales->data_ptr<float>() : nullptr;
    const int64_t ss = scales ? scales->stride(0) : 0;
    auto launch = [&](auto payload, auto kernel) {
        kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(payload, nullptr, s, nullptr, dst.data_ptr<float>(), rows.data_ptr<int64_t>(), pool.size(0), h, k, v, pool.stride(0), ss, dst.stride(0));
    };
    if (pool.scalar_type() == at::kFloat) launch(pool.data_ptr<float>(), fi_transpose_pool<float, true, false>);
    else if (pool.scalar_type() == at::kBFloat16)
        launch(pool.data_ptr<at::BFloat16>(), fi_transpose_pool<at::BFloat16, true, false>);
    else launch(static_cast<const uint8_t*>(pool.data_ptr()), fi_transpose_pool<uint8_t, true, true>);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/// \brief FlashInfer FP32 (N,H,V,K) 直接量化/转置 scatter 到池行，复用状态 codec。
/// \param src 连续 FP32 CUDA (N,H,V,K)；8-bit 路径要求 K=128，其余形状显式拒绝。
/// \param pool CUDA (capacity,H,K,V)，FP32/BF16/FP8；rows 必须唯一，未选择池行保持不变。
/// \param scales 可选 FP32 (capacity,H,V)，8-bit 必填；其余契约同 gather，当前 stream、可捕获 graph。
void checkpoint_scatter_flashinfer_cuda(const at::Tensor& src, const at::Tensor& pool,
                                        const c10::optional<at::Tensor>& scales, const at::Tensor& rows,
                                        double qmax, double scale_min) {
    check_fi_io(src, pool, scales, rows);
    const auto dtype = pool.scalar_type();
    TORCH_CHECK(dtype != at::kFloat8_e4m3fn || src.size(3) == 128, "quantized FlashInfer scatter requires K=128");
    if (!src.numel()) return;
    const c10::cuda::CUDAGuard guard(src.device());
    const int h = pool.size(1), k = pool.size(2), v = pool.size(3);
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (dtype != at::kFloat8_e4m3fn) {
        const dim3 grid(((k + 31) / 32) * ((v + 31) / 32), h, src.size(0));
        auto launch = [&](auto kernel, auto *output) {
            kernel<<<grid, 256, 0, stream>>>(nullptr, output, nullptr, src.data_ptr<float>(), nullptr,
                                            rows.data_ptr<int64_t>(), pool.size(0), h, k, v, pool.stride(0), 0,
                                            src.stride(0));
        };
        if (dtype == at::kBFloat16) launch(fi_transpose_pool<at::BFloat16, false, false>, pool.data_ptr<at::BFloat16>());
        else launch(fi_transpose_pool<float, false, false>, pool.data_ptr<float>());
    } else {
        const dim3 grid((v + 31) / 32, h, src.size(0));
        auto launch = [&](auto kernel) {
            kernel<<<grid, 256, 0, stream>>>(src.data_ptr<float>(), static_cast<uint8_t*>(pool.data_ptr()), scales->data_ptr<float>(), rows.data_ptr<int64_t>(), pool.size(0), h, k, v, src.stride(0), pool.stride(0), scales->stride(0), float(qmax), float(scale_min));
        };
        launch(fi_quantize_scatter);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace nano_gdn
