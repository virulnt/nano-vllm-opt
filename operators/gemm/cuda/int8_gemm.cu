// W8A8 INT8 GEMM 的 launch 配置与 host 侧校验。
//
// kernel 本体在 kernels/dp4a_blocktiling.cuh；本文件只负责校验输入契约、按 out_dtype
// 分派、按 M 选 block tile 形状后发射。
//
// 为什么 launcher 用 pybind 而不是 extern "C" + ctypes：ctypes 只能传裸指针，拿不到
// PyTorch 的当前 CUDA stream，kernel 会跑在默认流上——既违反"使用当前 CUDA
// stream"的约定，也让 CUDA graph 捕获直接失败（捕获中的流上不能有默认流操作）。

#include "common.cuh"
#include "kernels/dp4a_blocktiling.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_gemm {

namespace {

// 按 M 选 block tile 的分界。两组形状都是 256 线程，区别只在每线程负责的输出子块：
// 小 M 用 64x64 tile（每线程 4x4），大 M 用 128x128 tile（每线程 8x8）。小 M 下
// 128x128 的 tile 大片落在 M 边界外，这部分线程只算被 mask 丢弃的结果；大 M 下
// 64x64 让 block 数量翻倍，K 循环重复读 B 的次数随之上升。
//
// 阈值来自 RTX 4070 SUPER（sm_89）上 Qwen3-4B 四个 Linear 形状
// (N, K) = (6144, 2560) / (2560, 4096) / (19456, 2560) / (2560, 9728) 的实测：
// 四形状几何均值在 M <= 384 时 64x64 领先（M <= 128 处领先 1.3~1.6 倍），
// M >= 448 转为 128x128 领先（M = 640 处领先 1.36 倍），384~448 之间两者相差在
// 2% 以内。这是该卡、该组形状下的测量结果，换硬件或换形状族需要重测。
constexpr int kSmallTileMaxM = 384;

void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a/b must be on CUDA");
    TORCH_CHECK(a.scalar_type() == at::kChar && b.scalar_type() == at::kChar,
                "operators.gemm.cuda expects int8 a/b, got ", a.scalar_type(), "/",
                b.scalar_type());
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a/b must be 2-D");
    TORCH_CHECK(a.size(1) == b.size(1), "K mismatch: a=", a.sizes(), " b=", b.sizes());
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1,
                "a/b must have a contiguous K dimension; call .contiguous() first");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat,
                "a_scale/b_scale must be float32");
    TORCH_CHECK(a_scale.is_contiguous() && b_scale.is_contiguous(),
                "a_scale/b_scale must be contiguous");
    TORCH_CHECK(a_scale.numel() == a.size(0), "a_scale must have M entries, got ",
                a_scale.numel(), " vs M=", a.size(0));
    TORCH_CHECK(b_scale.numel() == b.size(0), "b_scale must have N entries, got ",
                b_scale.numel(), " vs N=", b.size(0));
    TORCH_CHECK(a_scale.device() == a.device() && b_scale.device() == a.device() &&
                    b.device() == a.device(),
                "all inputs must live on the same CUDA device");
}

template <typename scalar_t, int BM, int BN, int BK, int TM, int TN>
void launch_tiled(const int8_t* a_ptr, const int8_t* b_ptr, const float* as_ptr,
                  const float* bs_ptr, scalar_t* c_ptr, int M, int N, int K, int64_t lda,
                  int64_t ldb, int64_t ldc, cudaStream_t stream) {
    constexpr int kThreads = (BM * BN) / (TM * TN);
    const dim3 block(kThreads);
    const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
    int8_gemm_dp4a<scalar_t, BM, BN, BK, TM, TN, kThreads>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda, ldb, ldc);
}

template <typename scalar_t>
void dispatch_tile(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                   const at::Tensor& b_scale, at::Tensor& c, int M, int N, int K,
                   cudaStream_t stream) {
    const int8_t* a_ptr = a.data_ptr<int8_t>();
    const int8_t* b_ptr = b.data_ptr<int8_t>();
    const float* as_ptr = a_scale.data_ptr<float>();
    const float* bs_ptr = b_scale.data_ptr<float>();
    scalar_t* c_ptr = c.data_ptr<scalar_t>();
    const int64_t lda = a.stride(0);
    const int64_t ldb = b.stride(0);
    const int64_t ldc = c.stride(0);

    if (M <= kSmallTileMaxM) {
        launch_tiled<scalar_t, 64, 64, 32, 4, 4>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                                 ldb, ldc, stream);
    } else {
        launch_tiled<scalar_t, 128, 128, 32, 8, 8>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K,
                                                   lda, ldb, ldc, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

/// \brief a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)，融合 per-row 反量化。
/// \param a [M, K] int8，K 维连续。
/// \param b [N, K] int8，K 维连续（nn.Linear 权重布局，不需要预转置）。
/// \param a_scale [M] float32，per-token 激活 scale。
/// \param b_scale [N] float32，per-channel 权重 scale。
/// \param out_dtype 输出浮点类型，须为 fp16 或 bf16。
/// \return [M, N] 的 out_dtype 张量。
///
/// block tile 形状由 M 在 host 侧选定（见 kSmallTileMaxM），对调用方不可见：两组形状
/// 是同一 kernel 的不同模板实例，数值口径完全一致，不是精度或语义不同的两条路径。
/// 全程在当前 CUDA stream 上执行，无 host 同步，可被 CUDA graph 捕获。
at::Tensor int8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                          const at::Tensor& b_scale, at::ScalarType out_dtype) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.gemm.cuda only supports fp16/bf16 output, got ", out_dtype);

    const int M = static_cast<int>(a.size(0));
    const int N = static_cast<int>(b.size(0));
    const int K = static_cast<int>(a.size(1));

    auto c = at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    if (M == 0 || N == 0) {
        return c;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(out_dtype, "int8_gemm_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                           dispatch_tile<scalar_t>(a, b, a_scale, b_scale, c, M, N, K, stream);
                       }));
    return c;
}

} // namespace nano_gemm


// operators.gemm.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm {

at::Tensor int8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                          const at::Tensor& b_scale, at::ScalarType out_dtype);

} // namespace nano_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm CUDA backend (INT8 W8A8)";
    m.def("int8_gemm", &nano_gemm::int8_gemm_cuda, py::arg("a"), py::arg("b"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("out_dtype"));
}
