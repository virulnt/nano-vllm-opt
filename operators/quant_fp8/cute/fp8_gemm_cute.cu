// Ada SM89 FP8 GEMM 的直接 C++ CuTe backend。
//
// 这份实现只复用 CuTe 的张量抽象、copy partition 与
// SM89_16x8x32_F32E4M3E4M3F32_TN MMA 原语；没有调用 CUTLASS collective、EVT 或
// device GEMM wrapper。数学契约是：
//
//   C[m,n] = (sum_k A[m,k] * B[n,k]) * a_scale[m] * b_scale[n]
//
// A [M,K]、B [N,K] 都是 PyTorch 行主序 E4M3FN，B 不预转置。CuTe 将 B 的逻辑坐标
// 保持为 (N,K)，因此 TN MMA 所见的 column operand 与 nn.Linear 的 [N,K] 存储逐字节
// 对应。v1 的 CTA 是 64x64x64：每个 block 的 128 个线程由 2x2 个 16x8x32 MMA atom
// 构成，K 每步消费一块 64。M/N/K 非 64 对齐在 wrapper 显式拒绝，而不是用越界 copy
// 伪造尾块支持。
//
// Shared memory 是 A/B 各 64x64 byte。每个 K tile 的 global->register->shared copy
// 由 CuTe TiledCopy 分给 128 个线程；两道 __syncthreads 分别保证填充完成与所有 MMA
// 消费完成后才覆盖同一片 shared memory。FP32 accumulator 完全留在寄存器，最后按
// accumulator fragment 对应的 (m,n) 坐标读取 scale 后转换至输出类型。所有 launch 均
// 使用 PyTorch 当前 stream；无 host 同步，extension 构建完成后可 CUDA graph capture。



namespace nano_quant_fp8_cute {
namespace {

using Element = cutlass::float_e4m3_t;

constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 64;
constexpr int kThreads = 128;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(Element),
              "PyTorch and CuTe E4M3 payloads must share the one-byte ABI");

// CuTe FP8 V1：一个 128-thread CTA 计算一个对齐的 64x64 输出 tile，K 方向每轮消费 64 个 E4M3 元素。
// A [M,K] 与 B [N,K] 的行主序字节布局直接对应 TN MMA；FP32 累加器始终留在寄存器。
// register staging 在每轮写入 shared memory 后由所有 MMA 消费，两道 barrier 分别保护写前与读前依赖。
// wrapper 已拒绝尾块，kernel 无 mask 分支；反量化只在最终 epilogue 读取逐行/逐列 scale。
template <typename Output>
__global__ __launch_bounds__(kThreads) void fp8_gemm_cute_kernel(
    const Element* a,             // [M, K], row-major
    const Element* b,             // [N, K], row-major
    const float* a_scale,         // [M]
    const float* b_scale,         // [N]
    Output* c,                    // [M, N], row-major
    int m,
    int n,
    int k,
    int64_t stride_am,
    int64_t stride_bn,
    int64_t stride_cm) {
    using namespace cute;

    const auto shape_mnk = make_shape(m, n, k);                         // (M,N,K)
    const auto cta_tiler = make_shape(Int<kTileM>{}, Int<kTileN>{}, Int<kTileK>{});
    const auto stride_a = make_stride(stride_am, Int<1>{});             // (M,K), row-major
    const auto stride_b = make_stride(stride_bn, Int<1>{});             // (N,K), row-major
    const auto stride_c = make_stride(stride_cm, Int<1>{});             // (M,N), row-major

    Tensor mA = make_tensor(make_gmem_ptr(a), select<0, 2>(shape_mnk), stride_a);
    Tensor mB = make_tensor(make_gmem_ptr(b), select<1, 2>(shape_mnk), stride_b);
    Tensor mC = make_tensor(make_gmem_ptr(c), select<0, 1>(shape_mnk), stride_c);

    const auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
    Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
    Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
    Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});
    Tensor mCoord = make_identity_tensor(select<0, 1>(shape_mnk));
    Tensor gCoord = local_tile(mCoord, cta_tiler, cta_coord, Step<_1, _1, X>{});

    const auto sA_layout = make_layout(make_shape(Int<kTileM>{}, Int<kTileK>{}), GenRowMajor{});
    const auto sB_layout = make_layout(make_shape(Int<kTileN>{}, Int<kTileK>{}), GenRowMajor{});
    __shared__ Element smem_a[cosize_v<decltype(sA_layout)>];
    __shared__ Element smem_b[cosize_v<decltype(sB_layout)>];
    Tensor sA = make_tensor(make_smem_ptr(smem_a), sA_layout);
    Tensor sB = make_tensor(make_smem_ptr(smem_b), sB_layout);

    const auto copy_a = make_tiled_copy(
        Copy_Atom<UniversalCopy<Element>, Element>{},
        Layout<Shape<_32, _4>>{},
        Layout<Shape<_1, _1>>{});
    const auto copy_b = make_tiled_copy(
        Copy_Atom<UniversalCopy<Element>, Element>{},
        Layout<Shape<_32, _4>>{},
        Layout<Shape<_1, _1>>{});
    auto thr_copy_a = copy_a.get_slice(threadIdx.x);
    auto tAgA = thr_copy_a.partition_S(gA);                            // (CPY,CPY_M,CPY_K,k_tile)
    auto tAsA = thr_copy_a.partition_D(sA);                            // (CPY,CPY_M,CPY_K)
    auto tArA = make_fragment_like(tAsA);                              // register staging
    auto thr_copy_b = copy_b.get_slice(threadIdx.x);
    auto tBgB = thr_copy_b.partition_S(gB);                            // (CPY,CPY_N,CPY_K,k_tile)
    auto tBsB = thr_copy_b.partition_D(sB);                            // (CPY,CPY_N,CPY_K)
    auto tBrB = make_fragment_like(tBsB);                              // register staging

    const auto mma = TiledMMA<
        MMA_Atom<SM89_16x8x32_F32E4M3E4M3F32_TN>,
        Layout<Shape<_2, _2, _1>>>{};
    auto thr_mma = mma.get_slice(threadIdx.x);
    auto tCsA = thr_mma.partition_A(sA);                               // (MMA,MMA_M,MMA_K)
    auto tCsB = thr_mma.partition_B(sB);                               // (MMA,MMA_N,MMA_K)
    auto tCgC = thr_mma.partition_C(gC);                               // (MMA,MMA_M,MMA_N)
    auto tCrC = thr_mma.make_fragment_C(tCgC);                         // FP32 accumulator fragment
    clear(tCrC);

    // 阶段 1: 预取首个 K tile 到寄存器 staging。
    copy(copy_a, tAgA(_, _, _, 0), tArA);
    copy(copy_b, tBgB(_, _, _, 0), tBrB);
    const int k_tiles = size<3>(tAgA);
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        // 阶段 2: 上一轮 MMA 全部消费结束前不能覆盖 shared-memory tile。
        __syncthreads();
        copy(tArA, tAsA);
        copy(tBrB, tBsB);
        // 阶段 3: 全部线程写完 A/B tile 后，MMA 才能读取完整操作数。
        __syncthreads();

        const int next_tile = k_tile + 1 < k_tiles ? k_tile + 1 : k_tile;
        // 阶段 4: 当前 MMA 计算时预取下一 K tile，供下一轮填充 shared memory。
        copy(copy_a, tAgA(_, _, _, next_tile), tArA);
        copy(copy_b, tBgB(_, _, _, next_tile), tBrB);
        gemm(mma, tCsA, tCsB, tCrC);
    }

    // 阶段 5: 依 accumulator fragment 的 (M,N) 坐标取 scale，反量化后写出结果。
    auto tCc = thr_mma.partition_C(gCoord);
    CUTE_UNROLL
    for (int idx = 0; idx < size(tCrC); ++idx) {
        const auto coord = tCc(idx);
        const int row = get<0>(coord);
        const int col = get<1>(coord);
        tCgC(idx) = static_cast<Output>(tCrC(idx) * a_scale[row] * b_scale[col]);
    }
}

void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && a_scale.is_cuda() && b_scale.is_cuda(),
                "operators.quant_fp8.cute requires CUDA inputs");
    TORCH_CHECK(a.device() == b.device() && a.device() == a_scale.device() &&
                    a.device() == b_scale.device(),
                "operators.quant_fp8.cute requires all inputs on one CUDA device");
    TORCH_CHECK(a.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    b.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "operators.quant_fp8.cute expects float8_e4m3fn a/b");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(1),
                "operators.quant_fp8.cute expects a[M,K], b[N,K] with matching K");
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1,
                "operators.quant_fp8.cute requires a/b contiguous along K");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat &&
                    a_scale.is_contiguous() && b_scale.is_contiguous() &&
                    a_scale.dim() == 1 && b_scale.dim() == 1 &&
                    a_scale.numel() == a.size(0) && b_scale.numel() == b.size(0),
                "operators.quant_fp8.cute expects contiguous float32 scales [M] and [N]");
}

}  // namespace

/// \brief 在当前 CUDA stream 上运行的 CuTe SM89 E4M3 GEMM，融合 FP32 逐行/逐列反量化。
/// \param a [M,K] CUDA float8_e4m3fn，K 维连续，M/K 必须是 64 的倍数。
/// \param b [N,K] CUDA float8_e4m3fn 线性权重布局，K 维连续，N/K 必须是 64 的倍数。
/// \param a_scale [M] 连续 CUDA float32 per-token scale。
/// \param b_scale [N] 连续 CUDA float32 per-output-channel scale。
/// \param out_dtype 输出类型，限 fp16 或 bf16。
/// \return 新分配的 [M,N] CUDA 输出；不原地修改输入，可被 CUDA graph 捕获。
/// \throws device、dtype、layout 或固定 64x64x64 tile 契约不合法时由 TORCH_CHECK 报错。
at::Tensor fp8_gemm_cute(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                         const at::Tensor& b_scale, at::ScalarType out_dtype) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.quant_fp8.cute only supports fp16/bf16 output");

    const int m = static_cast<int>(a.size(0));
    const int n = static_cast<int>(b.size(0));
    const int k = static_cast<int>(a.size(1));
    if (m == 0 || n == 0) {
        return at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    }
    TORCH_CHECK(m % kTileM == 0 && n % kTileN == 0 && k % kTileK == 0,
                "operators.quant_fp8.cute v1 requires M/N/K divisible by 64, got M=", m,
                " N=", n, " K=", k);

    auto c = at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    const auto grid = dim3(m / kTileM, n / kTileN);
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* a_ptr = reinterpret_cast<const Element*>(a.data_ptr<c10::Float8_e4m3fn>());
    const auto* b_ptr = reinterpret_cast<const Element*>(b.data_ptr<c10::Float8_e4m3fn>());
    AT_DISPATCH_SWITCH(out_dtype, "fp8_gemm_cute", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
        fp8_gemm_cute_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
            a_ptr, b_ptr, a_scale.data_ptr<float>(), b_scale.data_ptr<float>(), c.data_ptr<scalar_t>(),
            m, n, k, a.stride(0), b.stride(0), c.stride(0));
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

}  // namespace nano_quant_fp8_cute


// operators.quant_fp8.cute 的 PyTorch extension 绑定。


namespace nano_quant_fp8_cute {

at::Tensor fp8_gemm_cute(const at::Tensor& a, const at::Tensor& b,
                         const at::Tensor& a_scale, const at::Tensor& b_scale,
                         at::ScalarType out_dtype);

}  // namespace nano_quant_fp8_cute

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant_fp8 C++ CuTe SM89 backend";
    m.def("fp8_gemm", &nano_quant_fp8_cute::fp8_gemm_cute, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
