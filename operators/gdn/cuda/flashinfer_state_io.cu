// FlashInfer FP32 工作区 [N,H,V,K] 与 BF16/FP32 状态池 [capacity,H,K,V] 之间按行搬运。

#include <cassert>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_gdn {
namespace {

// 32x32 shared tile 转置：池侧沿 V，FlashInfer 侧沿 K，保证两侧连续访问。
// 转置时一并转换 BF16 池与 FP32 工作区的 dtype。
template <typename State, bool Gather>
__global__ void fi_transpose_pool(const State* pool_in, State* pool_out,
                                 const float* fi_in, float* fi_out, const int64_t* rows, int64_t pool_rows,
                                 int heads, int kd, int vd, int64_t pool_stride,
                                 int64_t fi_stride) {
    __shared__ float tile[32][33];
    const int vtile = blockIdx.x % ((vd + 31) / 32), ktile = blockIdx.x / ((vd + 31) / 32);
    const int n = blockIdx.z, h = blockIdx.y;
    const int64_t row = rows[n];
    assert(row >= 0 && row < pool_rows);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        if constexpr (Gather) {
            const int k = ktile * 32 + i / 32, v = vtile * 32 + i % 32;
            if (k < kd && v < vd)
                tile[i / 32][i % 32] = float(pool_in[row * pool_stride + (int64_t(h) * kd + k) * vd + v]);
        } else {
            const int v = vtile * 32 + i / 32, k = ktile * 32 + i % 32;
            if (v < vd && k < kd)
                tile[i / 32][i % 32] = fi_in[n * fi_stride + (int64_t(h) * vd + v) * kd + k];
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

void check_fi_io(const at::Tensor& fi, const at::Tensor& pool, const at::Tensor& rows) {
    TORCH_CHECK(fi.is_cuda() && pool.is_cuda() && fi.device() == pool.device(), "state tensors must share CUDA device");
    TORCH_CHECK(fi.scalar_type() == at::kFloat && fi.dim() == 4 && fi.is_contiguous(), "FlashInfer state must be contiguous FP32 (N,H,V,K)");
    TORCH_CHECK(pool.dim() == 4 && pool.size(1) == fi.size(1) && pool.size(2) == fi.size(3) && pool.size(3) == fi.size(2), "pool must be (capacity,H,K,V)");
    TORCH_CHECK(pool.stride(3) == 1 && pool.stride(2) == pool.size(3) && pool.stride(1) == pool.size(2) * pool.size(3), "pool rows must be contiguous");
    TORCH_CHECK(rows.is_cuda() && rows.device() == fi.device() && rows.scalar_type() == at::kLong && rows.is_contiguous() && rows.dim() == 1 && rows.numel() == fi.size(0), "rows must be CUDA int64 (N,)");
    const auto dtype = pool.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kBFloat16, "pool must be FP32/BF16");
}

}  // namespace

// rows 为同设备 int64 索引，越界由 device assert 拒绝。池行内连续，行间允许有步长。
// 在当前 stream 写入既有缓冲，无同步或分配，因此可捕获 CUDA Graph。
void checkpoint_gather_flashinfer_cuda(const at::Tensor& pool, const at::Tensor& rows, const at::Tensor& dst) {
    check_fi_io(dst, pool, rows);
    if (!dst.numel()) return;
    const c10::cuda::CUDAGuard guard(dst.device());
    const int h = pool.size(1), k = pool.size(2), v = pool.size(3);
    const dim3 grid(((k + 31) / 32) * ((v + 31) / 32), h, dst.size(0));
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel, auto* input) {
        kernel<<<grid, 256, 0, stream>>>(input, nullptr, nullptr, dst.data_ptr<float>(), rows.data_ptr<int64_t>(),
                                        pool.size(0), h, k, v, pool.stride(0), dst.stride(0));
    };
    if (pool.scalar_type() == at::kBFloat16)
        launch(fi_transpose_pool<at::BFloat16, true>, pool.data_ptr<at::BFloat16>());
    else launch(fi_transpose_pool<float, true>, pool.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// rows 必须唯一，未选择的池行保持不变；同 gather 一样可在图内执行。
void checkpoint_scatter_flashinfer_cuda(const at::Tensor& src, const at::Tensor& pool, const at::Tensor& rows) {
    check_fi_io(src, pool, rows);
    if (!src.numel()) return;
    const c10::cuda::CUDAGuard guard(src.device());
    const int h = pool.size(1), k = pool.size(2), v = pool.size(3);
    const dim3 grid(((k + 31) / 32) * ((v + 31) / 32), h, src.size(0));
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel, auto* output) {
        kernel<<<grid, 256, 0, stream>>>(nullptr, output, src.data_ptr<float>(), nullptr, rows.data_ptr<int64_t>(),
                                        pool.size(0), h, k, v, pool.stride(0), src.stride(0));
    };
    if (pool.scalar_type() == at::kBFloat16)
        launch(fi_transpose_pool<at::BFloat16, false>, pool.data_ptr<at::BFloat16>());
    else launch(fi_transpose_pool<float, false>, pool.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nano_gdn
