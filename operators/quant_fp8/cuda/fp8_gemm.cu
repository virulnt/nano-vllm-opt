// FP8 E4M3 GEMM 的原生 CUDA correctness backend。
//
// 语义与 operators.quant_fp8.triton 一致：A [M, K] 与 B [N, K]（按 [K, N]
// 解释）先以 FP32 累加，再在 epilogue 乘 per-row A scale 与 per-column B scale。
// 这是独立 CUDA 实现，不能调用 PyTorch 或 Triton GEMM 充当 backend。
//
// 执行映射：grid/block 的二维线程索引一一对应 C [M, N] 的元素；每线程沿 K 标量
// 累加。这个初始版本优先保证任意 K/N 尾块和非紧密行距的正确性，未承诺吞吐优势，
// 因而只注册为 study backend。A/B 的 K 维必须连续，行 stride 由 wrapper 显式传入。
// PyTorch float8_e4m3fn 与 CUDA __nv_fp8_e4m3 都是 NVIDIA E4M3FN 的一个字节编码；
// static_assert 固定这一 ABI 假设，测试以 PyTorch float64 oracle 覆盖数值结果。
//
// kernel 使用调用方当前 CUDA stream，只有 device 侧执行，不含 host 同步，故在 extension
// 已构建后可被 CUDA graph capture。M/N 尾块由行列边界检查跳过；K 无需 tile mask，
// 因为每个有效 C 元素完整地循环 [0, K)。

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

namespace nano_quant_fp8 {

namespace {

constexpr int kTileM = 16;
constexpr int kTileN = 16;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(__nv_fp8_e4m3),
              "PyTorch and CUDA E4M3 payloads must both occupy one byte");

template <typename scalar_t>
__global__ void fp8_gemm_kernel(
    const __nv_fp8_e4m3* __restrict__ a,  // [M, K], stride_am elements
    const __nv_fp8_e4m3* __restrict__ b,  // [N, K], stride_bn elements
    const float* __restrict__ a_scale,    // [M]
    const float* __restrict__ b_scale,    // [N]
    scalar_t* __restrict__ c,             // [M, N], stride_cm elements
    int m, int n, int k, int64_t stride_am, int64_t stride_bn, int64_t stride_cm) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) {
        return;
    }

    float acc = 0.0f;
    const __nv_fp8_e4m3* a_row = a + static_cast<int64_t>(row) * stride_am;
    const __nv_fp8_e4m3* b_row = b + static_cast<int64_t>(col) * stride_bn;
    for (int kk = 0; kk < k; ++kk) {
        acc += static_cast<float>(a_row[kk]) * static_cast<float>(b_row[kk]);
    }
    c[static_cast<int64_t>(row) * stride_cm + col] =
        static_cast<scalar_t>(acc * a_scale[row] * b_scale[col]);
}

void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && a_scale.is_cuda() && b_scale.is_cuda(),
                "operators.quant_fp8.cuda requires all inputs on CUDA");
    TORCH_CHECK(a.device() == b.device() && a.device() == a_scale.device() &&
                    a.device() == b_scale.device(),
                "operators.quant_fp8.cuda requires all inputs on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    b.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "operators.quant_fp8.cuda expects float8_e4m3fn a/b");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat,
                "operators.quant_fp8.cuda expects float32 a_scale/b_scale");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "operators.quant_fp8.cuda expects 2-D a/b");
    TORCH_CHECK(a.size(1) == b.size(1), "K mismatch: a=", a.sizes(), " b=", b.sizes());
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1,
                "a/b must have a contiguous K dimension; call .contiguous() first");
    TORCH_CHECK(a_scale.is_contiguous() && b_scale.is_contiguous(),
                "a_scale/b_scale must be contiguous");
    TORCH_CHECK(a_scale.dim() == 1 && a_scale.numel() == a.size(0),
                "a_scale must be contiguous float32 [M]");
    TORCH_CHECK(b_scale.dim() == 1 && b_scale.numel() == b.size(0),
                "b_scale must be contiguous float32 [N]");
}

} // namespace

/// \brief FP8 E4M3 [M, K] @ [N, K].T，融合 FP32 per-row/per-channel 反量化。
/// \param a [M, K] CUDA float8_e4m3fn，K stride 必须为 1。
/// \param b [N, K] CUDA float8_e4m3fn（nn.Linear 权重布局），K stride 必须为 1。
/// \param a_scale [M] CUDA float32，per-token 激活 scale。
/// \param b_scale [N] CUDA float32，per-output-channel 权重 scale。
/// \param out_dtype 输出类型，fp16 或 bf16。
/// \return [M, N] 的 CUDA out_dtype tensor。
/// \throws 输入不在同卡、dtype/rank/shape/stride 不合法或输出类型不受支持时抛错。
///
/// 使用当前 CUDA stream 且没有 host 同步；extension 编译完成后允许 CUDA graph capture。
at::Tensor fp8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                         const at::Tensor& b_scale, at::ScalarType out_dtype) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.quant_fp8.cuda only supports fp16/bf16 output, got ", out_dtype);

    const int m = static_cast<int>(a.size(0));
    const int n = static_cast<int>(b.size(0));
    const int k = static_cast<int>(a.size(1));
    auto c = at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    if (m == 0 || n == 0) {
        return c;
    }

    const dim3 block(kTileN, kTileM);
    const dim3 grid((n + kTileN - 1) / kTileN, (m + kTileM - 1) / kTileM);
    const auto* a_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(
        a.data_ptr<c10::Float8_e4m3fn>());
    const auto* b_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(
        b.data_ptr<c10::Float8_e4m3fn>());
    const auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_SWITCH(out_dtype, "fp8_gemm_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        fp8_gemm_kernel<scalar_t><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, a_scale.data_ptr<float>(), b_scale.data_ptr<float>(),
            c.data_ptr<scalar_t>(), m, n, k, a.stride(0), b.stride(0), c.stride(0));
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

} // namespace nano_quant_fp8


// operators.quant_fp8.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_quant_fp8 {

at::Tensor fp8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                         const at::Tensor& b_scale, at::ScalarType out_dtype);

} // namespace nano_quant_fp8

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant_fp8 CUDA backend";
    m.def("fp8_gemm", &nano_quant_fp8::fp8_gemm_cuda, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
