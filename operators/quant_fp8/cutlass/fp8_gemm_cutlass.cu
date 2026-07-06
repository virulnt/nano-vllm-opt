// Ada SM89 FP8 GEMM 的 CUTLASS backend。
//
// A [M,K] 与 B [N,K]（按 LayoutB ColumnMajor 解释）直接进入 E4M3 tensor-core MMA，
// 输出前的 EVT 以 FP32 执行 ``acc * a_scale[row] * b_scale[column]``。B 的这个列主
// 视图与调用约定的 [N,K] 行主序逐字节等价，故不需要转置或权重重排。
//
// Grid/block 由 CUTLASS Universal GEMM 根据 128x64x128 threadblock tile 分派；M/N
// 尾块由 CUTLASS predication 处理。A/B 的 K 维需 16-byte（16 FP8 元素）对齐，这是
// SM89 FP8 tensor-op 的 ABI，can_implement 失败时向 Python 显式报错而非换 backend。
// 全部 launch 使用 PyTorch 当前 stream；workspace 是 stream-ordered tensor，因此在
// extension 已构建后可用于 CUDA graph capture。

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

namespace nano_quant_fp8_cutlass {
namespace {

using namespace cute;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(cutlass::float_e4m3_t),
              "PyTorch and CUTLASS E4M3 payloads must share one-byte ABI");

template <typename ElementOutput_>
struct Fp8GemmEvt {
    using ElementA = cutlass::float_e4m3_t;
    using LayoutA = cutlass::layout::RowMajor;
    using ElementB = cutlass::float_e4m3_t;
    using LayoutB = cutlass::layout::ColumnMajor;
    using ElementOutput = ElementOutput_;
    using LayoutC = cutlass::layout::RowMajor;
    using ElementAccumulator = float;
    using ElementCompute = float;

    using ArchTag = cutlass::arch::Sm89;
    using OperatorClass = cutlass::arch::OpClassTensorOp;
    using ThreadblockShape = cutlass::gemm::GemmShape<128, 64, 128>;
    using WarpShape = cutlass::gemm::GemmShape<64, 32, 128>;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;

    static constexpr int kStages = 3;
    static constexpr int kAlignmentA = 16;
    static constexpr int kAlignmentB = 16;
    static constexpr int kAlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
    static constexpr int kEpilogueStages = 1;

    using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
        ThreadblockShape, WarpShape, ElementOutput, kAlignmentC, kEpilogueStages>;
    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    // CUTLASS 的名字按广播轴命名：ColBroadcast 随 M 变化、RowBroadcast 随 N 变化。
    using ScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<
        OutputTileThreadMap, ElementCompute, cute::Stride<_1, _0, int64_t>>;
    using ScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        OutputTileThreadMap, ElementCompute, cute::Stride<_0, _1, int64_t>>;
    using Multiply = cutlass::epilogue::threadblock::VisitorCompute<
        cutlass::multiplies, ElementCompute, ElementCompute,
        cutlass::FloatRoundStyle::round_to_nearest>;
    using EvtMulA = cutlass::epilogue::threadblock::Sm80EVT<Multiply, Accum, ScaleA>;
    using EvtMulB = cutlass::epilogue::threadblock::Sm80EVT<Multiply, EvtMulA, ScaleB>;
    using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
        OutputTileThreadMap, ElementOutput, cutlass::FloatRoundStyle::round_to_nearest,
        cute::Stride<int64_t, _1, int64_t>>;
    using Evtd = cutlass::epilogue::threadblock::Sm80EVT<Store, EvtMulB>;

    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, kAlignmentA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, kAlignmentB,
        ElementOutput, LayoutC, kAlignmentC,
        ElementAccumulator, ElementCompute,
        OperatorClass, ArchTag,
        ThreadblockShape, WarpShape, InstructionShape,
        Evtd,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        kStages,
        cutlass::arch::OpMultiplyAdd,
        kEpilogueStages>::GemmKernel;
    using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

void check_inputs(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                  const at::Tensor& b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && a_scale.is_cuda() && b_scale.is_cuda(),
                "operators.quant_fp8.cutlass requires CUDA inputs");
    TORCH_CHECK(a.device() == b.device() && a.device() == a_scale.device() &&
                    a.device() == b_scale.device(),
                "operators.quant_fp8.cutlass requires all inputs on one CUDA device");
    TORCH_CHECK(a.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    b.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "operators.quant_fp8.cutlass expects float8_e4m3fn a/b");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(1),
                "operators.quant_fp8.cutlass expects a[M,K], b[N,K] with matching K");
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1,
                "operators.quant_fp8.cutlass requires a/b contiguous along K");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat &&
                    a_scale.is_contiguous() && b_scale.is_contiguous() &&
                    a_scale.dim() == 1 && b_scale.dim() == 1 &&
                    a_scale.numel() == a.size(0) && b_scale.numel() == b.size(0),
                "operators.quant_fp8.cutlass expects contiguous float32 scales [M] and [N]");
}

template <typename ElementOutput>
void run_gemm(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
              const at::Tensor& b_scale, at::Tensor& c, int m, int n, int k,
              cudaStream_t stream) {
    using Gemm = Fp8GemmEvt<ElementOutput>;
    typename Gemm::Evtd::Arguments callback_args{
        {
            {
                {},
                {a_scale.data_ptr<float>(), 0.f, {_1{}, _0{}, int64_t(m)}},
                {},
            },
            {b_scale.data_ptr<float>(), 0.f, {_0{}, _1{}, int64_t(n)}},
            {},
        },
        {reinterpret_cast<ElementOutput*>(c.data_ptr()),
         {int64_t(n), _1{}, int64_t(m) * int64_t(n)}},
    };

    typename Gemm::Op::Arguments arguments(
        cutlass::gemm::GemmUniversalMode::kGemm, cutlass::gemm::GemmCoord(m, n, k),
        /*batch_count=*/1, callback_args,
        reinterpret_cast<cutlass::float_e4m3_t*>(a.data_ptr<c10::Float8_e4m3fn>()),
        reinterpret_cast<cutlass::float_e4m3_t*>(b.data_ptr<c10::Float8_e4m3fn>()),
        /*ptr_C=*/nullptr, /*ptr_D=*/nullptr,
        int64_t(m) * k, int64_t(n) * k, 0, 0,
        a.stride(0), b.stride(0), 0, 0);

    TORCH_CHECK(Gemm::Op::can_implement(arguments) == cutlass::Status::kSuccess,
                "operators.quant_fp8.cutlass: shape violates SM89 FP8 tensor-op alignment "
                "(M=", m, ", N=", n, ", K=", k, ")");
    const size_t workspace_bytes = Gemm::Op::get_workspace_size(arguments);
    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (workspace_bytes != 0) {
        workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, a.options().dtype(at::kByte));
        workspace_ptr = workspace.data_ptr();
    }
    typename Gemm::Op op;
    auto status = op.initialize(arguments, workspace_ptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.quant_fp8.cutlass: initialize failed: ",
                cutlass::cutlassGetStatusString(status));
    status = op.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.quant_fp8.cutlass: run failed: ", cutlass::cutlassGetStatusString(status));
}

}  // namespace

/// \brief SM89 FP8 tensor-op GEMM with EVT fused per-row/per-channel dequantization.
/// \param a [M,K] CUDA float8_e4m3fn; K stride is one.
/// \param b [N,K] CUDA float8_e4m3fn in linear-weight layout; K stride is one.
/// \param a_scale [M] contiguous CUDA float32.
/// \param b_scale [N] contiguous CUDA float32.
/// \param out_dtype fp16 or bf16.
/// \return [M,N] CUDA output on the caller's current stream.
at::Tensor fp8_gemm_cutlass(const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_scale,
                            const at::Tensor& b_scale, at::ScalarType out_dtype) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.quant_fp8.cutlass only supports fp16/bf16 output");
    const int m = static_cast<int>(a.size(0));
    const int n = static_cast<int>(b.size(0));
    const int k = static_cast<int>(a.size(1));
    auto c = at::empty({a.size(0), b.size(0)}, a.options().dtype(out_dtype));
    if (m == 0 || n == 0) {
        return c;
    }
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (out_dtype == at::kHalf) {
        run_gemm<cutlass::half_t>(a, b, a_scale, b_scale, c, m, n, k, stream);
    } else {
        run_gemm<cutlass::bfloat16_t>(a, b, a_scale, b_scale, c, m, n, k, stream);
    }
    return c;
}

}  // namespace nano_quant_fp8_cutlass


// operators.quant_fp8.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_quant_fp8_cutlass {

at::Tensor fp8_gemm_cutlass(const at::Tensor& a, const at::Tensor& b,
                            const at::Tensor& a_scale, const at::Tensor& b_scale,
                            at::ScalarType out_dtype);

}  // namespace nano_quant_fp8_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant_fp8 CUTLASS SM89 backend";
    m.def("fp8_gemm", &nano_quant_fp8_cutlass::fp8_gemm_cutlass, py::arg("a"), py::arg("b"),
          py::arg("a_scale"), py::arg("b_scale"), py::arg("out_dtype"));
}
