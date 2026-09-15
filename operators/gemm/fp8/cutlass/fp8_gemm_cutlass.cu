// Ada SM89 FP8 GEMM 的 CUTLASS backend，EVT 融合逐行/逐列 FP32 反量化。
// 复用 CUTLASS Universal GEMM/EVT 与 vLLM 的 tile、FastAccum、Stream-K 调度边界；scale ABI 由本文件定义。
// A[M,K] 与 B[N,K] 分别映射 RowMajor/ColumnMajor，CUTLASS predication 处理 M/N 尾块。
// K 维未按 16 个 FP8 元素对齐、输入/输出不合法或 can_implement 失败均显式报错，不换 backend。

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
// CUTLASS 3.x 的 2.x EVT 聚合头依赖上述 GEMM 头先声明 GemmCoord、NumericConverter
// 与 FloatRoundStyle；它不是可按字典序提前的 self-contained header。
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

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
                "operators.gemm.fp8.cutlass requires CUDA inputs");
    TORCH_CHECK(a.device() == b.device() && a.device() == a_scale.device() && a.device() == b_scale.device(),
                "operators.gemm.fp8.cutlass requires all inputs on one CUDA device");
    TORCH_CHECK(a.scalar_type() == c10::ScalarType::Float8_e4m3fn && b.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "operators.gemm.fp8.cutlass expects float8_e4m3fn a/b");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(1),
                "operators.gemm.fp8.cutlass expects a[M,K], b[N,K] with matching K");
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1, "operators.gemm.fp8.cutlass requires a/b contiguous along K");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat && a_scale.is_contiguous() &&
                    b_scale.is_contiguous() && a_scale.dim() == 1 && b_scale.dim() == 1 &&
                    a_scale.numel() == a.size(0) && b_scale.numel() == b.size(0),
                "operators.gemm.fp8.cutlass expects contiguous float32 scales [M] and [N]");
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
                "operators.gemm.fp8.cutlass: shape violates SM89 FP8 tensor-op alignment "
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
                "operators.gemm.fp8.cutlass: initialize failed: ", cutlass::cutlassGetStatusString(status));
    status = op.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.gemm.fp8.cutlass: run failed: ", cutlass::cutlassGetStatusString(status));
}

}  // namespace

// tile 分档。所有配置共用 FP32 accumulator 与同一 EVT；FastAccum 是 CUTLASS 的 SM89
// 主循环调度 tag，不改变 mma.sync 的 FP32 累加 ABI。FP32 不满足结合律，因此分块会改变
// 最低位，判据是各自与 float64 oracle 的容差，而非 tile 间逐位相同。
//
// vllm_n4k_streamk 名义上用 ThreadblockSwizzleStreamK，但 mode 传的是 kGemmSplitKParallel：
// CUTLASS 的 StreamK swizzle 只在 kGemm 模式下做 SK 负载均衡，其余模式全部按 data-parallel
// 切分（threadblock_swizzle_streamk.h）。因此该档没有切 K，与 vllm_n4k 同 tile、同累加次序、
// 输出逐位相同，只差 CTA 光栅化顺序。在 sm_89 上这一差异让它在大 M prefill 明显快于
// vllm_n4k、在中等 M 略慢（交叉点约 M=4.6K），性能收益来自光栅化而不是 Stream-K；自动分档
// 因此只在 M > kStreamkRasterMinM 时选它。
//
// M<=512 的阈值（m32 取到 M<=64，其后 wide）来自 RTX 4070 SUPER（sm_89）冷 L2 微基准
// （本地 data/gemm_backend_fp8_cold_tiles.json，未入库）；m16 与 m32 差距在 5% 以内，只作为
// 显式 tile id 保留。M>512 的 shape 分档来自同卡端到端与投影微基准。换硬件或换形状族需要重测；
// sm_120 已重测，另用 select_tile_sm120（见下）。
struct TileEntry {
    const char *id;
    int max_m;  // 含；wide 用 INT_MAX 兜底
};

// M 超过它时长规约（K>=8192、N<=4096）形状才切到 vllm_n4k_streamk；交叉点实测约 M=4.6K。
constexpr int kStreamkRasterMinM = 4096;

constexpr TileEntry kTileTable[] = {
    {"m32", 64},
    {"wide", std::numeric_limits<int>::max()},
};

/// \brief sm_89 分档（阈值来源见上方分档说明）。
const char *select_tile_sm89(int m, int n, int k) {
    if (m <= 512) {
        for (const auto &entry : kTileTable) {
            if (m <= entry.max_m) {
                return entry.id;
            }
        }
    }
    // 大 M 分档只改变 threadblock/调度，不改变 FP32 累加和 EVT scale 语义。长规约形状的
    // StreamK 光栅化只在 M 超过交叉点后才占优（见上方分档说明），之前仍走 vllm_n4k；两档
    // 输出逐位相同，换档不改变数值。
    if (n <= 4096) {
        return (k >= 8192 && m > kStreamkRasterMinM) ? "vllm_n4k_streamk" : "vllm_n4k";
    }
    return n <= 8192 ? "vllm_n8k" : "vllm_big";
}

// sm_120（RTX PRO 6000，188 SM）上同一组 Sm89 tile 的交叉点整体前移，按 Qwen3.5-27B 的 7 个投影
// 形状、M=48–1024 冷 L2 扫描重定（scripts/sm120_gemm_bench.py tiles），M<=64 的选择与 sm_89 相同。
// - N<=128（GDN in_proj_ba）：大 tile 的 N 方向几乎全是空转，m32 在 M<=1024 全程最快；
// - M<=128：N<=6144 仍是 m32，N 更大时 128x128 tile 已能铺满 SM；
// - M<=256：N<=6144 用 wide，否则 128x128；
// - M<=512：一律 128x128（vllm_big 与 vllm_n4k 是同一实例），不再用 wide；
// - 更大 M 与 sm_89 相同。
const char *select_tile_sm120(int m, int n, int k) {
    if (n <= 128 && m <= 1024) {
        return "m32";
    }
    if (m <= 64) {
        return "m32";
    }
    if (m <= 128) {
        return n <= 6144 ? "m32" : "vllm_big";
    }
    if (m <= 256) {
        return n <= 6144 ? "wide" : "vllm_big";
    }
    if (m <= 512) {
        return "vllm_big";
    }
    return select_tile_sm89(m, n, k);
}

// 5090 上只为已测过的 Qwen3.5-9B 投影（K=4096 / 12288）重定分档；其他 shape 与 RTX PRO 6000
// 继续沿用现有 sm_120 分档。依据：5090 冷 L2 (256 MiB flush) 的 tile 交错复测
// （scripts/sm120_gemm_bench.py tiles --shapes 9b，M=1–4096 两轮）。
//
// M>128 时耗时随 CTA 数呈 wave 台阶：这些 tile 的 smem 都超过 sm_120 每 SM 容量的一半，每 SM
// 只驻留 1 个 CTA，CTA 数刚越过 SM 数整数倍就多出一个近乎空转的尾 wave（例如 N=4096、M=704
// 时 128x128 是 192 CTA，需要 2 个 wave）。固定 M 区间表在不同 N 上台阶位置各不相同，因此改为按
// 「wave 数 × tile 面积 × 每元素成本」取最小。成本系数是各 tile 在 9B 八个投影、M>=128 上
// us/(wave·BM·BN·K) 的中位数，只用于 tile 间相对比较；尾 wave 按整 wave 计（按 CTA 比例计的
// 变体在同一数据上选错更多）。各 tile 的 FP32 累加与 EVT scale 语义不变，换档只改变分块与累加顺序。
const char *select_tile_rtx5090_by_waves(int m, int n, int sm_count) {
    struct Candidate {
        const char *id;
        int bm;
        int bn;
        double cost;
    };
    constexpr Candidate kCandidates[] = {
        {"m32", 32, 64, 1.259},
        {"wide", 128, 64, 0.840},
        {"vllm_big", 128, 128, 0.763},
        {"vllm_n8k", 256, 128, 0.731},
    };
    const char *best = nullptr;
    double best_cost = std::numeric_limits<double>::max();
    for (const auto &c : kCandidates) {
        const long long ctas = static_cast<long long>((m + c.bm - 1) / c.bm) * ((n + c.bn - 1) / c.bn);
        const long long waves = (ctas + sm_count - 1) / sm_count;
        const double cost = static_cast<double>(waves) * c.bm * c.bn * c.cost;
        if (cost < best_cost) {
            best_cost = cost;
            best = c.id;
        }
    }
    return best;
}

const char *select_tile_rtx5090(int m, int n, int k, int sm_count) {
    if (k != 4096 && k != 12288) {
        return select_tile_sm120(m, n, k);
    }
    // GDN in_proj_ba（N=64）：大 tile 的 N 方向几乎全空转，实测 m32 在 M=1–4096 全程最快；sm_120
    // 分档只覆盖到 M<=1024，之后会落到 vllm_n4k。
    if (n <= 128) {
        return "m32";
    }
    if (m <= 128) {
        if (k == 4096 && n == 8192) {
            if (m > 64 && m <= 96) return "m32";
            if (m > 96) return "wide";
        }
        if (k == 4096 && n == 24576) {
            if (m > 64 && m <= 96) return "m32";
            if (m > 96) return "wide";
        }
        return select_tile_sm120(m, n, k);
    }
    // 超出扫描范围（生产 prefill 预算 2048）的大 M 保留 sm_89 的长规约 StreamK 分档。
    if (m > 4096) {
        return select_tile_sm120(m, n, k);
    }
    return select_tile_rtx5090_by_waves(m, n, sm_count);
}

/// \brief 返回 (M,N,K) 在当前设备上自动分档选中的 tile id；Python 与生产分派同源。
const char *select_tile_for_shape(int m, int n, int k) {
    const cudaDeviceProp *prop = at::cuda::getCurrentDeviceProperties();
    if (prop->major == 12) {
        return std::string(prop->name) == "NVIDIA GeForce RTX 5090"
                   ? select_tile_rtx5090(m, n, k, prop->multiProcessorCount)
                   : select_tile_sm120(m, n, k);
    }
    return select_tile_sm89(m, n, k);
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
        TORCH_CHECK(false, "operators.gemm.fp8.cutlass: 未知的 tile id ", tile,
                    "，合法值为 m16/m32/wide/vllm_n4k/vllm_n8k/vllm_big/"
                    "vllm_n4k_streamk 或空串（按 M/N/K 自动分档）");
    }
}

/// \brief SM89 FP8 tensor-op GEMM，并通过 EVT 融合逐行/逐通道反量化。
/// \param a [M,K] CUDA float8_e4m3fn；K stride 为一。
/// \param b [N,K] CUDA float8_e4m3fn，采用 linear-weight layout；K stride 为一。
/// \param a_scale [M] 连续的 CUDA float32。
/// \param b_scale [N] 连续的 CUDA float32。
/// \param out_dtype fp16 或 bf16。
/// \param tile 显式 threadblock tile id，空串表示按 (M,N,K) 自动分档。各档只影响
///        分块/调度与 FP32 累加顺序，不改变 scale-only 数学契约。
/// \return 调用方当前 stream 上的 [M,N] CUDA 输出。
at::Tensor fp8_gemm_cutlass(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale,
                            const at::Tensor &b_scale, at::ScalarType out_dtype, const std::string &tile) {
    const at::cuda::CUDAGuard guard(a.device());
    check_inputs(a, b, a_scale, b_scale);
    TORCH_CHECK(out_dtype == at::kHalf || out_dtype == at::kBFloat16,
                "operators.gemm.fp8.cutlass only supports fp16/bf16 output");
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

// operators.gemm.fp8.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_quant_fp8_cutlass {

at::Tensor fp8_gemm_cutlass(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale,
                            const at::Tensor &b_scale, at::ScalarType out_dtype, const std::string &tile);

const char *select_tile_for_shape(int m, int n, int k);

}  // namespace nano_quant_fp8_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm.fp8 CUTLASS SM89 backend";
    m.def("fp8_gemm", &nano_quant_fp8_cutlass::fp8_gemm_cutlass, py::arg("a"), py::arg("b"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("out_dtype"), py::arg("tile") = std::string());
    m.def(
        "select_tile",
        [](int m, int n, int k) { return std::string(nano_quant_fp8_cutlass::select_tile_for_shape(m, n, k)); },
        py::arg("m"), py::arg("n"), py::arg("k"));
}
