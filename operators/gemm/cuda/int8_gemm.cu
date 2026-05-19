// W8A8 INT8 GEMM 的 launch 配置与 host 侧校验。
//
// 每一级 kernel 的 tile 参数、grid/block 与设计取舍写在各自的 kernels/*.cuh 里；
// 本文件只负责：校验输入契约、按 out_dtype 分派、选一级 kernel 发射。
//
// 为什么 launcher 用 pybind 而不是 extern "C" + ctypes：ctypes 只能传裸指针，拿不到
// PyTorch 的当前 CUDA stream，kernel 会跑在默认流上——既违反 spec §3.5「使用当前
// CUDA stream」，也让 CUDA graph 捕获直接失败（捕获中的流上不能有默认流操作）。
//
// 阶梯与上游 siboehm/SGEMM_CUDA 的对应关系、每一级引入的手法见各 kernels/*.cuh
// 文件头；v9"Autotuned"不新增机制，是 v6 模板换一套 tile 参数的实例化，
// 因此没有独立的 .cuh 文件，直接在下面用不同模板参数调用 v6 的 kernel。

#include "common.cuh"
#include "kernels/10_warptiling.cuh"
#include "kernels/11_double_buffer_split.cuh"
#include "kernels/12_double_buffer_async.cuh"
#include "kernels/1_naive.cuh"
#include "kernels/2_coalesce.cuh"
#include "kernels/3_smem.cuh"
#include "kernels/4_blocktiling_1d.cuh"
#include "kernels/5_blocktiling_2d.cuh"
#include "kernels/6_vectorize.cuh"
#include "kernels/7_bank_padding.cuh"
#include "kernels/8_bank_swizzle.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_gemm {

namespace {

// 默认对外暴露的实现级别。改这个值等于改 `operators.gemm.cuda.int8_gemm` 的行为，
// 必须有 operators/gemm/benchmark.py 的实测支撑，不能凭代码推断。
//
// 选 6 而不是阶梯末尾的 12：M=512,N=K=2560 的冒烟测试里 v6（转置+dp4a 向量化）
// 实测 TFLOPs/s 是全阶梯最高的，v7 之后（bank conflict 修复、warptiling、双缓冲）
// 反而更慢——与 README 记录的上游"阶梯不单调"现象在 INT8 上一致。这个结论来自
// 单一 shape 的手工冒烟测试，不是 `benchmarks/protocol.py` 规格的正式 benchmark，
// 默认级别在 `operators/gemm/benchmark.py` 补全多 shape 扫描后应重新核实。
constexpr int kDefaultVersion = 6;
constexpr int kMaxVersion = 12;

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

// v10/v11/v12 共用的 warptile 形状：128x128 block、64x64 warp tile，
// 2x2 warp 网格（4 warp = 128 线程）。TM=TN=8 时 32 个线程只能覆盖
// (WSUBM/TM)*(WSUBN/TN)=32 个 cell，64x64 平分成 WMITER=2/WNITER=1 才满足
// WSUBM=32、WSUBN=64 -> (32/8)*(64/8)=32；WMITER=WNITER=1（64x64 直接分）
// 会要求 64 个 cell，超出一个 warp 的线程数，编译期 static_assert 会挡住这个配置。
constexpr int kWtBM = 128, kWtBN = 128, kWtBK = 32;
constexpr int kWtWM = 64, kWtWN = 64, kWtWMITER = 2, kWtWNITER = 1;
constexpr int kWtTM = 8, kWtTN = 8, kWtThreads = 128;

template <typename scalar_t>
void dispatch_version(int version, const at::Tensor& a, const at::Tensor& b,
                      const at::Tensor& a_scale, const at::Tensor& b_scale, at::Tensor& c, int M,
                      int N, int K, cudaStream_t stream) {
    const int8_t* a_ptr = a.data_ptr<int8_t>();
    const int8_t* b_ptr = b.data_ptr<int8_t>();
    const float* as_ptr = a_scale.data_ptr<float>();
    const float* bs_ptr = b_scale.data_ptr<float>();
    scalar_t* c_ptr = c.data_ptr<scalar_t>();
    const int64_t lda = a.stride(0);
    const int64_t ldb = b.stride(0);
    const int64_t ldc = c.stride(0);

    switch (version) {
        case 1: {
            const dim3 block(16, 16);
            const dim3 grid(NANO_CEIL_DIV(M, 16), NANO_CEIL_DIV(N, 16));
            int8_gemm_v1_naive<scalar_t><<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr,
                                                                     c_ptr, M, N, K, lda, ldb, ldc);
            break;
        }
        case 2: {
            constexpr int kTile = 32;
            const dim3 block(kTile * kTile);
            const dim3 grid(NANO_CEIL_DIV(N, kTile), NANO_CEIL_DIV(M, kTile));
            int8_gemm_v2_coalesce<scalar_t, kTile><<<grid, block, 0, stream>>>(
                a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda, ldb, ldc);
            break;
        }
        case 3: {
            constexpr int kTile = 32;
            const dim3 block(kTile * kTile);
            const dim3 grid(NANO_CEIL_DIV(N, kTile), NANO_CEIL_DIV(M, kTile));
            int8_gemm_v3_smem<scalar_t, kTile><<<grid, block, 0, stream>>>(
                a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda, ldb, ldc);
            break;
        }
        case 4: {
            constexpr int BM = 64, BN = 64, BK = 8, TM = 8;
            constexpr int kThreads = (BM * BN) / TM;
            const dim3 block(kThreads);
            const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
            int8_gemm_v4_blocktiling_1d<scalar_t, BM, BN, BK, TM, kThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 5: {
            constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
            constexpr int kThreads = (BM * BN) / (TM * TN);
            const dim3 block(kThreads);
            const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
            int8_gemm_v5_blocktiling_2d<scalar_t, BM, BN, BK, TM, TN, kThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 6: {
            constexpr int BM = 128, BN = 128, BK = 32, TM = 8, TN = 8;
            constexpr int kThreads = (BM * BN) / (TM * TN);
            const dim3 block(kThreads);
            const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
            int8_gemm_v6_vectorize<scalar_t, BM, BN, BK, TM, TN, kThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 7: {
            constexpr int BM = 128, BN = 128, BK = 32, TM = 8, TN = 8;
            constexpr int kThreads = (BM * BN) / (TM * TN);
            const dim3 block(kThreads);
            const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
            int8_gemm_v7_bank_padding<scalar_t, BM, BN, BK, TM, TN, kThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 8: {
            constexpr int BM = 128, BN = 128, BK = 32, TM = 8, TN = 8;
            constexpr int kThreads = (BM * BN) / (TM * TN);
            const dim3 block(kThreads);
            const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
            int8_gemm_v8_bank_swizzle<scalar_t, BM, BN, BK, TM, TN, kThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 9: {
            // "Autotuned"：v6 模板换一套 tile 参数，不是新机制。
            // sm_89 手工挑选的起点，非脚本扫参结果；真实收益见 benchmark.py。
            constexpr int BM = 64, BN = 64, BK = 32, TM = 4, TN = 4;
            constexpr int kThreads = (BM * BN) / (TM * TN);
            const dim3 block(kThreads);
            const dim3 grid(NANO_CEIL_DIV(N, BN), NANO_CEIL_DIV(M, BM));
            int8_gemm_v6_vectorize<scalar_t, BM, BN, BK, TM, TN, kThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 10: {
            const dim3 block(kWtThreads);
            const dim3 grid(NANO_CEIL_DIV(N, kWtBN), NANO_CEIL_DIV(M, kWtBM));
            int8_gemm_v10_warptiling<scalar_t, kWtBM, kWtBN, kWtBK, kWtWM, kWtWN, kWtWMITER,
                                     kWtWNITER, kWtTM, kWtTN, kWtThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 11: {
            const dim3 block(kWtThreads);
            const dim3 grid(NANO_CEIL_DIV(N, kWtBN), NANO_CEIL_DIV(M, kWtBM));
            int8_gemm_v11_double_buffer_split<scalar_t, kWtBM, kWtBN, kWtBK, kWtWM, kWtWN,
                                              kWtWMITER, kWtWNITER, kWtTM, kWtTN, kWtThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        case 12: {
            const dim3 block(kWtThreads);
            const dim3 grid(NANO_CEIL_DIV(N, kWtBN), NANO_CEIL_DIV(M, kWtBM));
            int8_gemm_v12_double_buffer_async<scalar_t, kWtBM, kWtBN, kWtBK, kWtWM, kWtWN,
                                              kWtWMITER, kWtWNITER, kWtTM, kWtTN, kWtThreads>
                <<<grid, block, 0, stream>>>(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K, lda,
                                             ldb, ldc);
            break;
        }
        default:
            TORCH_CHECK(false, "unknown operators.gemm.cuda kernel version: ", version);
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
/// \param version 优化阶梯的级别（1-12）；<=0 表示用当前默认级别。
/// \return [M, N] 的 out_dtype 张量。
///
/// 全程在当前 CUDA stream 上执行，无 host 同步，可被 CUDA graph 捕获。
at::Tensor int8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                          const at::Tensor& b_scale, at::ScalarType out_dtype, int64_t version) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.gemm.cuda only supports fp16/bf16 output, got ", out_dtype);

    const int level = version > 0 ? static_cast<int>(version) : kDefaultVersion;
    TORCH_CHECK(level >= 1 && level <= kMaxVersion, "operators.gemm.cuda version must be in [1, ",
                kMaxVersion, "], got ", level);

    const int M = static_cast<int>(a.size(0));
    const int N = static_cast<int>(b.size(0));
    const int K = static_cast<int>(a.size(1));

    auto c = at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    if (M == 0 || N == 0) {
        return c;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_SWITCH(out_dtype, "int8_gemm_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                           dispatch_version<scalar_t>(level, a, b, a_scale, b_scale, c, M, N, K,
                                                      stream);
                       }));
    return c;
}

/// \brief 当前默认对外的实现级别，供 test/benchmark 打印路径用。
int64_t default_version() { return kDefaultVersion; }

} // namespace nano_gemm


// operators.gemm.cuda 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm {

at::Tensor int8_gemm_cuda(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                          const at::Tensor& b_scale, at::ScalarType out_dtype, int64_t version);

int64_t default_version();

} // namespace nano_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm CUDA backend (INT8 W8A8)";
    m.def("int8_gemm", &nano_gemm::int8_gemm_cuda, py::arg("a"), py::arg("b"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("out_dtype"), py::arg("version") = 0);
    m.def("default_version", &nano_gemm::default_version);
}
