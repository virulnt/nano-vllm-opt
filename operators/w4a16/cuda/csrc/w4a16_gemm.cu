// W4A16 分组反量化 GEMM（native CUDA，shared-memory 反量化 + FMA 累加）。
//
// 线程映射：block 处理输出的 BLOCK_M x BLOCK_N tile；block 内 THREADS 个线程按
//   flat id 映射到 (BLOCK_M/TM) x (BLOCK_N/TN) 个 TM x TN 子块，每线程独立持有
//   TM*TN 个 fp32 累加寄存器。grid = (ceil(N/BLOCK_N), ceil(M/BLOCK_M))。
//
// 布局假设：x 是 [M, K] fp16/bf16，K 维连续；qweight 是 [K/8, N] int32，低位优先
//   打包 8 个 int4、零点固定 8（与 operators/w4a16/pytorch/baseline.py 同一契约）；
//   scales 是 [K/group_size, N]，dtype 跟随 x；out 是 [M, N]，dtype 跟随 x。
//
// 访存策略：K 方向分 BLOCK_K 步。每步先把 x 的 [BLOCK_M, BLOCK_K] 子块和权重的
//   [BLOCK_K, BLOCK_N] 子块协作搬进 shared memory——权重子块在搬入时**当场完成
//   解包 + 反量化**，shared memory 里存的是 fp32 的稠密值，不是 int4/int32 原始
//   编码。这样每个 (k,n) 只从 qweight/scales 各读一次，而不是被 BLOCK_M 个线程
//   重复解包 BLOCK_M 次。
//
// 同步不变式：每步 K 循环内两次 __syncthreads——一次确保搬运完成才能读 shared
//   memory 计算，一次确保本步计算全部读完才能覆盖 shared memory 进入下一步。
//   两次搬运（x 与权重）都用 grid-stride 覆盖 tile 全部元素，线程数不整除 tile
//   大小时天然处理，无分支提前退出，满足 block 无分支同步到达的前提。
//
// 非整除边界：M/N/K 均可不整除 tile；K 循环最后一步用 (k_start+kk<K) 掩码补零。
//   group_size 与 BLOCK_K 不要求对齐——group 下标按 (k_start+kk)/group_size 逐元素
//   算，一个 BLOCK_K tile 内允许跨越多个 group 边界（真实场景 group_size=128 且
//   BLOCK_K<=128 时不会跨越，但 correctness 矩阵覆盖了不对齐的合成 group_size）。
//
// 数值口径：反量化与累加全程 fp32（nibble 先转 fp32 减零点，乘 fp32 scale，x 转
//   fp32 参与 FMA），只在写回时转换成 out dtype；与
//   operators/w4a16/pytorch/baseline.py 的口径一致（该 oracle 用 float64，但
//   int4 是精确整数、scale 精度受限于其自身 dtype，fp32 累加相对 float64 的误差
//   远小于 fp16/bf16 本身的量化误差，不是本 kernel 的精度瓶颈）。
//
// 性能取舍：不用 tensor core（wmma/mma.sync）——反量化后的权重要先落 shared
//   memory 才能进 tensor core 的 fragment load，而 TM x TN 的 register-blocking
//   FMA 已经能把 shared memory 读到寄存器复用 TM*TN 次；先用这一版证明正确性，
//   是否值得再叠一层 tensor core 由 benchmark.py 的实测决定，不在这版预设。

#include "common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_w4a16 {

namespace {

constexpr int kBlockM = 32;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;
constexpr int kTM = 4;
constexpr int kTN = 4;
constexpr int kThreads = (kBlockM / kTM) * (kBlockN / kTN);  // 8 * 16 = 128

template <typename scalar_t>
__global__ void w4a16_gemm_kernel(const scalar_t* __restrict__ x,
                                  const int32_t* __restrict__ qweight,
                                  const scalar_t* __restrict__ scales,
                                  scalar_t* __restrict__ out, int M, int N, int K,
                                  int group_size, int64_t stride_xm, int64_t stride_qk,
                                  int64_t stride_sg, int64_t stride_om) {
    __shared__ float xs[kBlockM][kBlockK];
    __shared__ float ws[kBlockK][kBlockN];

    const int block_m0 = blockIdx.y * kBlockM;
    const int block_n0 = blockIdx.x * kBlockN;
    const int tid = threadIdx.x;

    // 子块内坐标：flat tid -> (子块行, 子块列)，每线程负责 TM x TN 个输出元素。
    const int sub_row = tid / (kBlockN / kTN);
    const int sub_col = tid % (kBlockN / kTN);

    float acc[kTM][kTN];
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += kBlockK) {
        // 协作搬运 x 子块：kBlockM*kBlockK 个元素，grid-stride 覆盖。
        for (int idx = tid; idx < kBlockM * kBlockK; idx += kThreads) {
            const int r = idx / kBlockK;
            const int c = idx % kBlockK;
            const int m = block_m0 + r;
            const int k = k0 + c;
            xs[r][c] = (m < M && k < K) ? static_cast<float>(x[static_cast<int64_t>(m) * stride_xm + k])
                                        : 0.0f;
        }
        // 协作搬运权重子块：解包 int4 + 反量化在此处一次性完成。
        for (int idx = tid; idx < kBlockK * kBlockN; idx += kThreads) {
            const int r = idx / kBlockN;
            const int c = idx % kBlockN;
            const int k = k0 + r;
            const int n = block_n0 + c;
            if (k < K && n < N) {
                const int32_t word = qweight[(static_cast<int64_t>(k) / 8) * stride_qk + n];
                const int32_t nibble = (word >> ((k % 8) * 4)) & 0xF;
                const float signed_val = static_cast<float>(nibble) - 8.0f;
                const int group = k / group_size;
                const float scale = static_cast<float>(scales[static_cast<int64_t>(group) * stride_sg + n]);
                ws[r][c] = signed_val * scale;
            } else {
                ws[r][c] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kBlockK; ++kk) {
            float x_frag[kTM];
#pragma unroll
            for (int i = 0; i < kTM; ++i) {
                x_frag[i] = xs[sub_row * kTM + i][kk];
            }
#pragma unroll
            for (int j = 0; j < kTN; ++j) {
                const float w_val = ws[kk][sub_col * kTN + j];
#pragma unroll
                for (int i = 0; i < kTM; ++i) {
                    acc[i][j] += x_frag[i] * w_val;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < kTM; ++i) {
        const int m = block_m0 + sub_row * kTM + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
            const int n = block_n0 + sub_col * kTN + j;
            if (n >= N) continue;
            out[static_cast<int64_t>(m) * stride_om + n] = static_cast<scalar_t>(acc[i][j]);
        }
    }
}

}  // namespace

/// \brief x[fp16/bf16,(M,K)] @ dequant(qweight,scales)[K,N] -> x.dtype (M,N)。
///        权重逻辑形状是 [K,N]，不是 nn.Linear 常见的 [N,K] 转置布局，见模块头部
///        布局假设。
/// \param x [M, K] fp16/bf16，K 维连续。
/// \param qweight [K/8, N] int32，低位优先打包 int4，零点固定 8。
/// \param scales [K/group_size, N]，dtype 跟随 x。
/// \param group_size 分组反量化的组大小，须整除 K。
/// \return [M, N] 的 x.dtype 张量。
///
/// 全程在当前 CUDA stream 上执行，无 host 同步，可被 CUDA graph 捕获。
at::Tensor w4a16_gemm_cuda(const at::Tensor& x, const at::Tensor& qweight,
                          const at::Tensor& scales, int64_t group_size) {
    const at::cuda::CUDAGuard guard(x.device());

    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(), "所有输入必须在 CUDA 上");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "W4A16 激活仅支持 fp16/bf16，实际为 ", x.scalar_type());
    TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight 必须为 int32，实际为 ",
                qweight.scalar_type());
    TORCH_CHECK(scales.scalar_type() == x.scalar_type(), "scales dtype 必须与 x 一致");
    TORCH_CHECK(qweight.dim() == 2 && scales.dim() == 2, "qweight/scales 必须为二维");
    TORCH_CHECK(qweight.stride(1) == 1 && scales.stride(1) == 1,
                "qweight/scales 的 N 维必须连续");

    auto x2d = x.reshape({-1, x.size(-1)});
    TORCH_CHECK(x2d.stride(1) == 1, "x 的 K 维必须连续；调用方先 .contiguous()");

    const int64_t k = qweight.size(0) * 8;
    const int64_t n = qweight.size(1);
    TORCH_CHECK(x2d.size(1) == k, "K 不匹配：x 最后一维=", x2d.size(1), " qweight 推出 K=", k);
    TORCH_CHECK(group_size > 0 && k % group_size == 0, "group_size 必须整除 K");
    TORCH_CHECK(scales.size(0) == k / group_size && scales.size(1) == n,
                "scales 形状应为 [", k / group_size, ", ", n, "]，实际为 [", scales.size(0), ", ",
                scales.size(1), "]");

    const int64_t m = x2d.size(0);
    auto out = at::empty({m, n}, x.options());
    if (m == 0 || n == 0) {
        auto out_shape = x.sizes().vec();
        out_shape.back() = n;
        return out.reshape(out_shape);
    }

    const dim3 block(kThreads);
    const dim3 grid(NANO_W4A16_CEIL_DIV(static_cast<int>(n), kBlockN),
                    NANO_W4A16_CEIL_DIV(static_cast<int>(m), kBlockM));
    auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_SWITCH(
        x.scalar_type(), "w4a16_gemm_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
            w4a16_gemm_kernel<scalar_t><<<grid, block, 0, stream>>>(
                x2d.data_ptr<scalar_t>(), qweight.data_ptr<int32_t>(), scales.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), static_cast<int>(m), static_cast<int>(n),
                static_cast<int>(k), static_cast<int>(group_size), x2d.stride(0), qweight.stride(0),
                scales.stride(0), out.stride(0));
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto out_shape = x.sizes().vec();
    out_shape.back() = n;
    return out.reshape(out_shape);
}

}  // namespace nano_w4a16
