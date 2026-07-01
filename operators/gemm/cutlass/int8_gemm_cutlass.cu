// W8A8 INT8 GEMM 的 CUTLASS backend：tensor core (IMMA) mma + epilogue visitor tree (EVT)
// 融合两侧反量化。与 operators/gemm/cuda（手写 PTX/dp4a 阶梯）是同一数学契约的平级
// 对照，不是彼此的优化版本。
//
// 数据契约与 operators/gemm/pytorch/baseline.py 的 oracle 同口径：
//
//   C[m][n] = (sum_k A[m][k] * B[n][k]) * a_scale[m] * b_scale[n]
//
//   A: [M, K] int8，行主序，K 维连续
//   B: [N, K] int8，行主序，K 维连续（nn.Linear 权重布局）
//   C: [M, N] fp16/bf16，行主序
//
// B 的 [N, K] 行主序存储与「K x N 列主序」逐字节等价（offset(n,k) = n*K + k =
// offset(k,n)），所以喂给 CUTLASS 的 LayoutB 直接是 ColumnMajor，不需要任何转置或
// 预重排——这与 cuda/ 阶梯"隐式转置"的动机一致，只是这里由 CUTLASS 的 GEMM 类型系统
// 表达，不是手写指针算术。
//
// Epilogue 用 CUTLASS 2.x 的 EVT（Sm80EVT，epilogue/threadblock/fusion/visitors.hpp）
// 搭出 (Accum * a_scale) * b_scale -> 输出 dtype 的两级 VisitorCompute 链，int32 累加
// 结果与两个中间乘积都留在寄存器里，只有最终结果落一次 HBM。VisitorColBroadcast 按
// row_idx 索引（值沿 M 变化、跨 N 广播），对应 per-token 的 a_scale；
// VisitorRowBroadcast 按 column_idx 索引（值沿 N 变化、跨 M 广播），对应 per-channel
// 的 b_scale——命名与直觉相反，来自 CUTLASS 自身的 Row/Col 语义（读 visitor_load.hpp
// 的 visit() 实现可交叉验证）。
//
// Operator 固定 arch::OpMultiplyAddSaturate：这是 CUTLASS 2.x 对 s8xs8->s32 tensor op
// 的规范选择（见 default_gemm_configuration.h 里 Sm75/Sm80 的 int8 特化），与"数值
// 是否饱和"无关，只是 CUTLASS 用来挑选对应 s8 mma 指令变体的 tag。

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_gemm_cutlass {

using namespace cute;

/// \brief 某个输出 dtype 的完整 CUTLASS EVT GEMM 类型组装。
/// \tparam ElementOutput_ 输出浮点类型，cutlass::half_t 或 cutlass::bfloat16_t。
///
/// Threadblock/Warp/Instruction tile 取自 CUTLASS 自带的 sm80 s8 tensorop 单测配置
/// （test/unit/gemm/device/gemm_s8t_s8n_f16t_tensor_op_s32_sm80.cu），未针对 Ada
/// 重新扫参——这是"先证明正确"的第一版，tile 调优留给 benchmark.py 出数后再做。
template <typename ElementOutput_>
struct Int8GemmEvt {
    using ElementA = int8_t;
    using LayoutA = cutlass::layout::RowMajor;
    using ElementB = int8_t;
    using LayoutB = cutlass::layout::ColumnMajor;  // 见文件头：B[N,K] 行主序的逐字节等价视图
    using ElementOutput = ElementOutput_;
    using LayoutC = cutlass::layout::RowMajor;
    using ElementAccumulator = int32_t;
    using ElementCompute = float;

    using ArchTag = cutlass::arch::Sm80;
    using OperatorClass = cutlass::arch::OpClassTensorOp;
    using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 64>;
    using WarpShape = cutlass::gemm::GemmShape<64, 64, 64>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;

    static constexpr int kStages = 3;
    static constexpr int kAlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
    static constexpr int kAlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
    static constexpr int kAlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
    static constexpr int kEpilogueStages = 1;

    using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
        ThreadblockShape, WarpShape, ElementOutput, kAlignmentC, kEpilogueStages>;

    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;

    // per-row(M) 激活 scale：ColBroadcast 沿 M 变化、跨 N 广播。
    using ScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<
        OutputTileThreadMap, ElementCompute, cute::Stride<_1, _0, int64_t>>;
    // per-row(N) 权重 scale：RowBroadcast 沿 N 变化、跨 M 广播。
    using ScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        OutputTileThreadMap, ElementCompute, cute::Stride<_0, _1, int64_t>>;

    using MulA = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVTMulA = cutlass::epilogue::threadblock::Sm80EVT<MulA, Accum, ScaleA>;

    using MulB = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementOutput, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EVTMulB = cutlass::epilogue::threadblock::Sm80EVT<MulB, EVTMulA, ScaleB>;

    using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
        OutputTileThreadMap, ElementOutput, cutlass::FloatRoundStyle::round_to_nearest,
        cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<Store, EVTMulB>;

    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, kAlignmentA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, kAlignmentB,
        ElementOutput, LayoutC, kAlignmentC,
        ElementAccumulator, ElementCompute,
        OperatorClass, ArchTag,
        ThreadblockShape, WarpShape, InstructionShape,
        EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        kStages,
        cutlass::arch::OpMultiplyAddSaturate,
        kEpilogueStages>::GemmKernel;

    using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

template <typename ElementOutput>
void run_int8_gemm(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                   const at::Tensor& b_scale, at::Tensor& c, int M, int N, int K,
                   cudaStream_t stream) {
    using G = Int8GemmEvt<ElementOutput>;
    using Op = typename G::Op;

    cutlass::gemm::GemmCoord problem_size(M, N, K);

    const float* a_scale_ptr = a_scale.data_ptr<float>();
    const float* b_scale_ptr = b_scale.data_ptr<float>();
    auto* c_ptr = reinterpret_cast<ElementOutput*>(c.data_ptr());

    typename G::EVTD::Arguments callback_args{
        {
            {
                {},                                                          // Accum
                {a_scale_ptr, 0.f, {_1{}, _0{}, int64_t(M)}},                 // ScaleA
                {},                                                          // MulA
            },                                                               // EVTMulA
            {b_scale_ptr, 0.f, {_0{}, _1{}, int64_t(N)}},                    // ScaleB
            {},                                                              // MulB
        },                                                                   // EVTMulB
        {c_ptr, {int64_t(N), _1{}, int64_t(M) * int64_t(N)}},                // Store(D)
    };

    typename Op::Arguments arguments(
        cutlass::gemm::GemmUniversalMode::kGemm, problem_size,
        /*batch_count=*/1, callback_args,
        a.data_ptr<int8_t>(), b.data_ptr<int8_t>(),
        /*ptr_C=*/nullptr, /*ptr_D=*/nullptr,
        /*batch_stride_A=*/int64_t(M) * K, /*batch_stride_B=*/int64_t(N) * K,
        /*batch_stride_C=*/0, /*batch_stride_D=*/0,
        /*stride_a=*/a.stride(0), /*stride_b=*/b.stride(0),
        /*stride_c=*/0, /*stride_d=*/0);

    Op op;
    TORCH_CHECK(Op::can_implement(arguments) == cutlass::Status::kSuccess,
                "operators.gemm.cutlass: 该形状不满足 CUTLASS EVT kernel 的对齐/tile 约束"
                " (M=", M, " N=", N, " K=", K, ")");

    const size_t workspace_bytes = Op::get_workspace_size(arguments);
    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (workspace_bytes > 0) {
        workspace = at::empty({static_cast<int64_t>(workspace_bytes)},
                              a.options().dtype(at::kByte));
        workspace_ptr = workspace.data_ptr();
    }

    cutlass::Status status = op.initialize(arguments, workspace_ptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.gemm.cutlass: initialize 失败, status=", cutlass::cutlassGetStatusString(status));
    status = op.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.gemm.cutlass: run 失败, status=", cutlass::cutlassGetStatusString(status));
}

void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a/b must be on CUDA");
    TORCH_CHECK(a.scalar_type() == at::kChar && b.scalar_type() == at::kChar,
                "operators.gemm.cutlass expects int8 a/b, got ", a.scalar_type(), "/",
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
    // EVT 用 128-bit 向量化访存，K 非 16 元素对齐时 can_implement 会在 run_int8_gemm
    // 里显式拒绝，这里不重复判断。
}

/// \brief a[int8,(M,K)] @ b[int8,(N,K)].T -> out_dtype (M,N)，CUTLASS EVT 融合反量化。
/// \param a [M, K] int8，K 维连续。
/// \param b [N, K] int8，K 维连续（nn.Linear 权重布局，不需要预转置）。
/// \param a_scale [M] float32，per-token 激活 scale。
/// \param b_scale [N] float32，per-channel 权重 scale。
/// \param out_dtype 输出浮点类型，须为 fp16 或 bf16。
/// \return [M, N] 的 out_dtype 张量。
///
/// 全程在当前 CUDA stream 上执行，无 host 同步，可被 CUDA graph 捕获。K 非 16 字节
/// 对齐（int8 下即非 16 元素对齐）或 M/N/K 过小以至排不满一个 threadblock tile 时，
/// `can_implement` 会失败并转成 `TORCH_CHECK` 报错，不做静默 fallback。
at::Tensor int8_gemm_cutlass(const at::Tensor& a, const at::Tensor& b,
                             const at::Tensor& a_scale, const at::Tensor& b_scale,
                             at::ScalarType out_dtype) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.gemm.cutlass only supports fp16/bf16 output, got ", out_dtype);

    const int M = static_cast<int>(a.size(0));
    const int N = static_cast<int>(b.size(0));
    const int K = static_cast<int>(a.size(1));

    auto c = at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    if (M == 0 || N == 0) {
        return c;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    if (out_dtype == at::kHalf) {
        run_int8_gemm<cutlass::half_t>(a, b, a_scale, b_scale, c, M, N, K, stream);
    } else {
        run_int8_gemm<cutlass::bfloat16_t>(a, b, a_scale, b_scale, c, M, N, K, stream);
    }
    return c;
}

}  // namespace nano_gemm_cutlass


// operators.gemm.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm_cutlass {

at::Tensor int8_gemm_cutlass(const at::Tensor& a, const at::Tensor& b,
                             const at::Tensor& a_scale, const at::Tensor& b_scale,
                             at::ScalarType out_dtype);

}  // namespace nano_gemm_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm CUTLASS backend (INT8 W8A8, EVT epilogue)";
    m.def("int8_gemm", &nano_gemm_cutlass::int8_gemm_cutlass, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
