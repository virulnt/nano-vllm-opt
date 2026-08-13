// Ada SM89 FP8 GEMM 的 CUTLASS backend。
//
// A [M,K] 与 B [N,K]（按 LayoutB ColumnMajor 解释）直接进入 E4M3 tensor-core MMA，
// 输出前的 EVT 以 FP32 执行 ``acc * a_scale[row] * b_scale[column]``。B 的这个列主
// 视图与调用约定的 [N,K] 行主序逐字节等价，故不需要转置或权重重排。
//
// Grid/block 由 CUTLASS Universal GEMM 根据 (M,N,K) 分档：M<=512 保留低浪费的小 M
// tile；大 M 使用 vLLM SM89 W8A8 的 128x128/256x128 tile，长 K、窄 N 的 down projection
// 使用同一 EVT 的 Stream-K 调度。M/N 尾块由 CUTLASS predication 处理。大 M tile 的模板
// 取自 vLLM commit 163e091b 的 scaled_mm_c2x_sm89_dispatch.cuh；本实现只复用 tile、
// FastAccum tag 与 Stream-K 调度，scale-only per-token/per-channel ABI 仍由本文件的 EVT 定义。
// A/B 的 K 维需 16-byte（16 FP8 元素）对齐，这是 SM89 FP8 tensor-op 的 ABI，
// can_implement 失败时向 Python 显式报错而非换 backend。
// 全部 launch 使用 PyTorch 当前 stream。生产 CUDA graph 只覆盖 M<=64 的 identity
// swizzle decode 档；大 M Stream-K 仅用于 eager prefill，不把未验证的 graph 能力外推到该档。

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <iterator>
#include <limits>
#include <string>

namespace nano_quant_fp8_cutlass {
namespace {

using namespace cute;

static_assert(sizeof(c10::Float8_e4m3fn) == sizeof(cutlass::float_e4m3_t),
              "PyTorch and CUTLASS E4M3 payloads must share one-byte ABI");

/// \brief 某个输出 dtype + tile 形状的 SM89 FP8 EVT GEMM 类型组装。
/// \tparam TileShape_ threadblock tile (BM, BN, BK)。
/// \tparam WarpShape_ warp tile，必须整除 TileShape_。
/// \tparam kStages_ 主循环软件流水级数。
template <typename ElementOutput_, typename TileShape_, typename WarpShape_, int kStages_,
          typename MathOperator_ = cutlass::arch::OpMultiplyAdd,
          typename ThreadblockSwizzle_ = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>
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
    using ThreadblockShape = TileShape_;
    using WarpShape = WarpShape_;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;

    static constexpr int kStages = kStages_;
    // 本机 sm_89 每 block 可选用共享内存上限 101376 字节（FP8 与 INT8 同为单字节元素）。
    // 超限时 CUTLASS 的 initialize() 会返回非 kSuccess 并由 run_gemm 的 TORCH_CHECK
    // 显式报错；这条静态断言把同一个错误提前到编译期。
    static_assert(kStages_ * (TileShape_::kM + TileShape_::kN) * TileShape_::kK <= 101376,
                  "threadblock tile 的共享内存需求超过 sm_89 每 block 上限");
    static constexpr int kAlignmentA = 16;
    static constexpr int kAlignmentB = 16;
    static constexpr int kAlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
    static constexpr int kEpilogueStages = 1;

    using OutputTileThreadMap =
        cutlass::epilogue::threadblock::OutputTileThreadLayout<ThreadblockShape, WarpShape, ElementOutput, kAlignmentC,
                                                               kEpilogueStages>;
    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    // CUTLASS 的名字按广播轴命名：ColBroadcast 随 M 变化、RowBroadcast 随 N 变化。
    using ScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<OutputTileThreadMap, ElementCompute,
                                                                       cute::Stride<_1, _0, int64_t>>;
    using ScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<OutputTileThreadMap, ElementCompute,
                                                                       cute::Stride<_0, _1, int64_t>>;
    using Multiply = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementCompute, ElementCompute,
                                                                    cutlass::FloatRoundStyle::round_to_nearest>;
    using EvtMulA = cutlass::epilogue::threadblock::Sm80EVT<Multiply, Accum, ScaleA>;
    using EvtMulB = cutlass::epilogue::threadblock::Sm80EVT<Multiply, EvtMulA, ScaleB>;
    using Store = cutlass::epilogue::threadblock::VisitorAuxStore<OutputTileThreadMap, ElementOutput,
                                                                  cutlass::FloatRoundStyle::round_to_nearest,
                                                                  cute::Stride<int64_t, _1, int64_t>>;
    using Evtd = cutlass::epilogue::threadblock::Sm80EVT<Store, EvtMulB>;

    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, kAlignmentA, ElementB, LayoutB,
        cutlass::ComplexTransform::kNone, kAlignmentB, ElementOutput, LayoutC, kAlignmentC, ElementAccumulator,
        ElementCompute, OperatorClass, ArchTag, ThreadblockShape, WarpShape, InstructionShape, Evtd,
        ThreadblockSwizzle_, kStages, MathOperator_, kEpilogueStages>::GemmKernel;
    using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

void check_inputs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale, const at::Tensor &b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && a_scale.is_cuda() && b_scale.is_cuda(),
                "operators.quant_fp8.cutlass requires CUDA inputs");
    TORCH_CHECK(a.device() == b.device() && a.device() == a_scale.device() && a.device() == b_scale.device(),
                "operators.quant_fp8.cutlass requires all inputs on one CUDA device");
    TORCH_CHECK(a.scalar_type() == c10::ScalarType::Float8_e4m3fn && b.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "operators.quant_fp8.cutlass expects float8_e4m3fn a/b");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(1),
                "operators.quant_fp8.cutlass expects a[M,K], b[N,K] with matching K");
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1, "operators.quant_fp8.cutlass requires a/b contiguous along K");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat && a_scale.is_contiguous() &&
                    b_scale.is_contiguous() && a_scale.dim() == 1 && b_scale.dim() == 1 &&
                    a_scale.numel() == a.size(0) && b_scale.numel() == b.size(0),
                "operators.quant_fp8.cutlass expects contiguous float32 scales [M] and [N]");
}

template <typename ElementOutput, typename TileShape, typename WarpShape, int kStages,
          typename MathOperator = cutlass::arch::OpMultiplyAdd,
          typename ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
          cutlass::gemm::GemmUniversalMode Mode = cutlass::gemm::GemmUniversalMode::kGemm>
void run_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale, const at::Tensor &b_scale,
              at::Tensor &c, int m, int n, int k, cudaStream_t stream) {
    using Gemm = Fp8GemmEvt<ElementOutput, TileShape, WarpShape, kStages, MathOperator, ThreadblockSwizzle>;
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
        {reinterpret_cast<ElementOutput *>(c.data_ptr()), {int64_t(n), _1{}, int64_t(m) * int64_t(n)}},
    };

    typename Gemm::Op::Arguments arguments(
        Mode, cutlass::gemm::GemmCoord(m, n, k),
        /*batch_count=*/1, callback_args, reinterpret_cast<cutlass::float_e4m3_t *>(a.data_ptr<c10::Float8_e4m3fn>()),
        reinterpret_cast<cutlass::float_e4m3_t *>(b.data_ptr<c10::Float8_e4m3fn>()),
        /*ptr_C=*/nullptr, /*ptr_D=*/nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, a.stride(0), b.stride(0), 0, 0);

    TORCH_CHECK(Gemm::Op::can_implement(arguments) == cutlass::Status::kSuccess,
                "operators.quant_fp8.cutlass: shape violates SM89 FP8 tensor-op alignment "
                "(M=",
                m, ", N=", n, ", K=", k, ")");
    const size_t workspace_bytes = Gemm::Op::get_workspace_size(arguments);
    at::Tensor workspace;
    void *workspace_ptr = nullptr;
    if (workspace_bytes != 0) {
        workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, a.options().dtype(at::kByte));
        workspace_ptr = workspace.data_ptr();
    }
    typename Gemm::Op op;
    auto status = op.initialize(arguments, workspace_ptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.quant_fp8.cutlass: initialize failed: ", cutlass::cutlassGetStatusString(status));
    status = op.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.quant_fp8.cutlass: run failed: ", cutlass::cutlassGetStatusString(status));
}

}  // namespace

// tile 分档。所有配置共用 FP32 accumulator 与同一 EVT；FastAccum 是 CUTLASS 的 SM89
// 主循环调度 tag，不改变 mma.sync 的 FP32 累加 ABI。FP32 不满足结合律，因此分块或
// Stream-K 会改变最低位，判据是各自与 float64 oracle 的容差，而非 tile 间逐位相同。
//
// M<=512 的阈值由 RTX 4070 SUPER / Qwen3-4B 四类 Linear 冷 L2 实测钉死（原始数据
// data/gemm_backend_fp8_cold_tiles.json）：
//
//   M      m16     m32    wide   triton_epilogue
//     1  319.5   320.5   365.6   315.6
//    17  334.8   319.5   364.2   319.3
//    64  395.3   339.3   368.3   326.6
//    65  434.2   375.8   365.7   341.7
//   512 1939.8  1087.5   894.8   891.9
//
// - m16 全程不优于 m32 超过 0.3%（M=1 时 319.5 vs 320.5），按与 INT8 版同一条 5% 判据
//   合并，只保留为显式 tile id；
// - m32 与 wide 的交叉点在 M=64 与 65 之间：M=64 时 m32 领先 7.9%，M=65 起 wide 反超
//   2.7%。故 max_m 取 64，而不是设计初值假设的 32。
//
// 换硬件或换形状族需要重测。M>512 的 shape 分档来自同卡端到端与四类投影微基准；
// Stream-K 只用于 K>=8192、N<=4096 的长规约形状，其他形状继续用 identity swizzle。
struct TileEntry {
    const char *id;
    int max_m;  // 含；wide 用 INT_MAX 兜底
};

constexpr TileEntry kTileTable[] = {
    {"m32", 64},
    {"wide", std::numeric_limits<int>::max()},
};

/// \brief 返回 (M,N,K) 在自动分档下选中的 tile id；Python 与生产分派同源。
const char *select_tile_for_shape(int m, int n, int k) {
    if (m <= 512) {
        for (const auto &entry : kTileTable) {
            if (m <= entry.max_m) {
                return entry.id;
            }
        }
    }
    // 大 M 分档只改变 threadblock/调度，不改变 FP32 累加和 EVT scale 语义。
    if (n <= 4096) {
        return k >= 8192 ? "vllm_n4k_streamk" : "vllm_n4k";
    }
    return n <= 8192 ? "vllm_n8k" : "vllm_big";
}

/// \brief 按 tile id 展开到对应的 run_gemm 模板实例，非法 id 显式报错。
template <typename ElementOutput>
void dispatch_tile(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale, const at::Tensor &b_scale,
                   at::Tensor &c, int m, int n, int k, const std::string &tile, cudaStream_t stream) {
    using cutlass::gemm::GemmShape;
    if (tile == "m16") {
        run_gemm<ElementOutput, GemmShape<16, 64, 128>, GemmShape<16, 64, 64>, 5>(a, b, a_scale, b_scale, c, m, n, k,
                                                                                  stream);
    } else if (tile == "m32") {
        run_gemm<ElementOutput, GemmShape<32, 64, 128>, GemmShape<16, 64, 64>, 5>(a, b, a_scale, b_scale, c, m, n, k,
                                                                                  stream);
    } else if (tile == "wide") {
        run_gemm<ElementOutput, GemmShape<128, 64, 128>, GemmShape<64, 32, 128>, 3>(a, b, a_scale, b_scale, c, m, n, k,
                                                                                    stream);
    } else if (tile == "vllm_n4k" || tile == "vllm_big") {
        run_gemm<ElementOutput, GemmShape<128, 128, 64>, GemmShape<64, 64, 64>, 5,
                 cutlass::arch::OpMultiplyAddFastAccum>(a, b, a_scale, b_scale, c, m, n, k, stream);
    } else if (tile == "vllm_n8k") {
        run_gemm<ElementOutput, GemmShape<256, 128, 64>, GemmShape<64, 64, 64>, 3,
                 cutlass::arch::OpMultiplyAddFastAccum>(a, b, a_scale, b_scale, c, m, n, k, stream);
    } else if (tile == "vllm_n4k_streamk") {
        run_gemm<ElementOutput, GemmShape<128, 128, 64>, GemmShape<64, 64, 64>, 5,
                 cutlass::arch::OpMultiplyAddFastAccum, cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
                 cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel>(a, b, a_scale, b_scale, c, m, n, k, stream);
    } else {
        TORCH_CHECK(false, "operators.quant_fp8.cutlass: 未知的 tile id ", tile,
                    "，合法值为 m16/m32/wide/vllm_n4k/vllm_n8k/vllm_big/"
                    "vllm_n4k_streamk 或空串（按 M/N/K 自动分档）");
    }
}

/// \brief SM89 FP8 tensor-op GEMM with EVT fused per-row/per-channel dequantization.
/// \param a [M,K] CUDA float8_e4m3fn; K stride is one.
/// \param b [N,K] CUDA float8_e4m3fn in linear-weight layout; K stride is one.
/// \param a_scale [M] contiguous CUDA float32.
/// \param b_scale [N] contiguous CUDA float32.
/// \param out_dtype fp16 or bf16.
/// \param tile 显式 threadblock tile id，空串表示按 (M,N,K) 自动分档。各档只影响
///        分块/调度与 FP32 累加顺序，不改变 scale-only 数学契约。
/// \return [M,N] CUDA output on the caller's current stream.
at::Tensor fp8_gemm_cutlass(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale,
                            const at::Tensor &b_scale, at::ScalarType out_dtype, const std::string &tile) {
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
    const std::string resolved = tile.empty() ? select_tile_for_shape(m, n, k) : tile;
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (out_dtype == at::kHalf) {
        dispatch_tile<cutlass::half_t>(a, b, a_scale, b_scale, c, m, n, k, resolved, stream);
    } else {
        dispatch_tile<cutlass::bfloat16_t>(a, b, a_scale, b_scale, c, m, n, k, resolved, stream);
    }
    return c;
}

}  // namespace nano_quant_fp8_cutlass

// operators.quant_fp8.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_quant_fp8_cutlass {

at::Tensor fp8_gemm_cutlass(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale,
                            const at::Tensor &b_scale, at::ScalarType out_dtype, const std::string &tile);

const char *select_tile_for_shape(int m, int n, int k);

}  // namespace nano_quant_fp8_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.quant_fp8 CUTLASS SM89 backend";
    m.def("fp8_gemm", &nano_quant_fp8_cutlass::fp8_gemm_cutlass, py::arg("a"), py::arg("b"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("out_dtype"), py::arg("tile") = std::string());
    m.def(
        "select_tile",
        [](int m, int n, int k) { return std::string(nano_quant_fp8_cutlass::select_tile_for_shape(m, n, k)); },
        py::arg("m"), py::arg("n"), py::arg("k"));
}
