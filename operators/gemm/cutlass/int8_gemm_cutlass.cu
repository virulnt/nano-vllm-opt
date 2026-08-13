// W8A8 INT8 GEMM 的 CUTLASS backend：tensor core (IMMA) mma + epilogue visitor tree (EVT)
// 融合两侧反量化。与 operators/gemm/cuda（手写 dp4a blocktiling）是同一数学契约的平级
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
// 预重排——这与 cuda/ backend "隐式转置"的动机一致，只是这里由 CUTLASS 的 GEMM 类型系统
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
// CUTLASS 3.x 的 2.x EVT 聚合头不是 self-contained：它依赖上述 GEMM 头先声明
// GemmCoord、NumericConverter 与 FloatRoundStyle，不能按字典序提前。
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include <iterator>
#include <limits>
#include <string>

namespace nano_gemm_cutlass {

using namespace cute;

/// \brief 某个输出 dtype + tile 形状的完整 CUTLASS EVT GEMM 类型组装。
/// \tparam ElementOutput_ 输出浮点类型，cutlass::half_t 或 cutlass::bfloat16_t。
/// \tparam TileShape_ threadblock tile (BM, BN, BK)。
/// \tparam WarpShape_ warp tile，必须整除 TileShape_。
/// \tparam kStages_ 主循环软件流水级数。
///
/// 合法的 (TileShape, WarpShape, kStages) 组合由 dispatch_tile 的四个 tile id 枚举，
/// 其中参与自动分档的两档见 kTileTable 及其上方的实测依据。
/// Instruction tile 与 EVT 组装取自 CUTLASS 自带的 sm80 s8 tensorop 单测配置
/// （test/unit/gemm/device/gemm_s8t_s8n_f16t_tensor_op_s32_sm80.cu）。
template <typename ElementOutput_, typename TileShape_, typename WarpShape_, int kStages_>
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
    using ThreadblockShape = TileShape_;
    using WarpShape = WarpShape_;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;

    static constexpr int kStages = kStages_;
    // 本机 sm_89 每 block 可选用共享内存上限 101376 字节；超限时 CUTLASS 的
    // initialize() 会返回非 kSuccess，由 run_int8_gemm 的 TORCH_CHECK 显式报错，
    // 不做静默降级。这里的静态断言把该错误提前到编译期。
    static_assert(kStages * (TileShape_::kM + TileShape_::kN) * TileShape_::kK <= 101376,
                  "threadblock tile 的共享内存需求超过 sm_89 每 block 上限");
    static constexpr int kAlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
    static constexpr int kAlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
    static constexpr int kAlignmentC = 128 / cutlass::sizeof_bits<ElementOutput>::value;
    static constexpr int kEpilogueStages = 1;

    using OutputTileThreadMap =
        cutlass::epilogue::threadblock::OutputTileThreadLayout<ThreadblockShape, WarpShape, ElementOutput, kAlignmentC,
                                                               kEpilogueStages>;

    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;

    // per-row(M) 激活 scale：ColBroadcast 沿 M 变化、跨 N 广播。
    using ScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<OutputTileThreadMap, ElementCompute,
                                                                       cute::Stride<_1, _0, int64_t>>;
    // per-row(N) 权重 scale：RowBroadcast 沿 N 变化、跨 M 广播。
    using ScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<OutputTileThreadMap, ElementCompute,
                                                                       cute::Stride<_0, _1, int64_t>>;

    using MulA = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementCompute, ElementCompute,
                                                                cutlass::FloatRoundStyle::round_to_nearest>;
    using EVTMulA = cutlass::epilogue::threadblock::Sm80EVT<MulA, Accum, ScaleA>;

    using MulB = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementOutput, ElementCompute,
                                                                cutlass::FloatRoundStyle::round_to_nearest>;
    using EVTMulB = cutlass::epilogue::threadblock::Sm80EVT<MulB, EVTMulA, ScaleB>;

    using Store = cutlass::epilogue::threadblock::VisitorAuxStore<OutputTileThreadMap, ElementOutput,
                                                                  cutlass::FloatRoundStyle::round_to_nearest,
                                                                  cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<Store, EVTMulB>;

    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, kAlignmentA, ElementB, LayoutB,
        cutlass::ComplexTransform::kNone, kAlignmentB, ElementOutput, LayoutC, kAlignmentC, ElementAccumulator,
        ElementCompute, OperatorClass, ArchTag, ThreadblockShape, WarpShape, InstructionShape, EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, kStages, cutlass::arch::OpMultiplyAddSaturate,
        kEpilogueStages>::GemmKernel;

    using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

template <typename ElementOutput, typename TileShape, typename WarpShape, int kStages>
void run_int8_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale, const at::Tensor &b_scale,
                   at::Tensor &c, int M, int N, int K, cudaStream_t stream) {
    using G = Int8GemmEvt<ElementOutput, TileShape, WarpShape, kStages>;
    using Op = typename G::Op;

    cutlass::gemm::GemmCoord problem_size(M, N, K);

    const float *a_scale_ptr = a_scale.data_ptr<float>();
    const float *b_scale_ptr = b_scale.data_ptr<float>();
    auto *c_ptr = reinterpret_cast<ElementOutput *>(c.data_ptr());

    typename G::EVTD::Arguments callback_args{
        {
            {
                {},                                            // Accum
                {a_scale_ptr, 0.f, {_1{}, _0{}, int64_t(M)}},  // ScaleA
                {},                                            // MulA
            },                                                 // EVTMulA
            {b_scale_ptr, 0.f, {_0{}, _1{}, int64_t(N)}},      // ScaleB
            {},                                                // MulB
        },                                                     // EVTMulB
        {c_ptr, {int64_t(N), _1{}, int64_t(M) * int64_t(N)}},  // Store(D)
    };

    typename Op::Arguments arguments(cutlass::gemm::GemmUniversalMode::kGemm, problem_size,
                                     /*batch_count=*/1, callback_args, a.data_ptr<int8_t>(), b.data_ptr<int8_t>(),
                                     /*ptr_C=*/nullptr, /*ptr_D=*/nullptr,
                                     /*batch_stride_A=*/int64_t(M) * K, /*batch_stride_B=*/int64_t(N) * K,
                                     /*batch_stride_C=*/0, /*batch_stride_D=*/0,
                                     /*stride_a=*/a.stride(0), /*stride_b=*/b.stride(0),
                                     /*stride_c=*/0, /*stride_d=*/0);

    Op op;
    TORCH_CHECK(Op::can_implement(arguments) == cutlass::Status::kSuccess,
                "operators.gemm.cutlass: 该形状不满足 CUTLASS EVT kernel 的对齐/tile 约束"
                " (M=",
                M, " N=", N, " K=", K, ")");

    const size_t workspace_bytes = Op::get_workspace_size(arguments);
    at::Tensor workspace;
    void *workspace_ptr = nullptr;
    if (workspace_bytes > 0) {
        workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, a.options().dtype(at::kByte));
        workspace_ptr = workspace.data_ptr();
    }

    cutlass::Status status = op.initialize(arguments, workspace_ptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.gemm.cutlass: initialize 失败, status=", cutlass::cutlassGetStatusString(status));
    status = op.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "operators.gemm.cutlass: run 失败, status=", cutlass::cutlassGetStatusString(status));
}

// tile 分档。四组配置都是同一 EVT kernel 的不同模板实例，数值口径完全一致
// （int32 累加精确、与顺序无关），不是精度或语义不同的路径。
//
// 分档解决的是 CTA 数不足：wide 的 BN=128 让 N=2560 的层只发 20 个 CTA，
// 56 个 SM 里 36 个空转。实测固定 K=4096、M=1、冷 L2 扫 N，有效带宽随 CTA 数
// 从 157 GB/s（20 CTA）单调升到 319 GB/s（112 CTA），CTA >= 56 后与 Triton
// 收敛到 5% 以内。小 M 档把 BN 降到 64 使 CTA 翻倍，并用 5 级流水提高单 CTA 的
// 访存并行度。
//
// 表里只有两档，是 data/gemm_backend_cold_tiles.json 的实测结论，不是 BM 边界的
// 推断（Qwen3-4B 四个 Linear 形状、冷 L2、中位数 / 50 次重复、四层合计 us）：
//
//   M      m16     m32     m64    wide    triton
//     1  317.6   320.4   320.5   388.7     315.9
//    17  331.2   320.8   321.5   385.1     319.1
//    33  365.3   340.7   323.5   388.0     321.5
//   128  553.8   405.8   357.0   401.1     358.2
//   512 1752.5  1111.5   759.3   517.0     823.1
//
// - m32 全程不优于 m64 超过 0.3%（M=17 时 320.8 vs 321.5），按 5% 合并判据去表；
// - m16 只在 M <= 16 领先 m64 约 1~2%（M=1 时 317.6 vs 320.5），同样低于 5%，
//   也去表 —— 收益来自 BN=64 与 5 级流水，不是更小的 BM；
// - m64 与 wide 的交叉点在 M=128 与 129 之间：M=128 时 m64 领先 10%（357.0 vs
//   401.1），M=129 起 N=6144/19456 两层转而偏好 wide（qkv 65.5 vs 58.1 us），
//   四层合计两者进入 ±5% 的平局区，M>=352 后 wide 明显更优。故 max_m 取 128。
// 两个被合并的 tile 仍作为显式 tile id 保留，供 tests/benchmarks/gemm_backend.py
// 复现上表与回归 tile 间的逐位等价，只是不再参与自动分档。
//
// 这是 RTX 4070 SUPER（sm_89, 56 SM, 48 MB L2, 504 GB/s）上 Qwen3-4B 四个
// Linear 形状的测量结果，换硬件或换形状族需要重测。
// split-K 不在候选内：Sm80 EVT 同时拒绝 SplitKParallel 与 SplitKSerial
// （见 cutlass/gemm/kernel/gemm_universal_with_visitor.h 的两条 assert）。
struct TileEntry {
    const char *id;
    int max_m;  // 含；wide 用 INT_MAX 兜底
};

constexpr TileEntry kTileTable[] = {
    {"m64", 128},
    {"wide", std::numeric_limits<int>::max()},
};

/// \brief 返回 M 在自动分档下选中的 tile id；Python 侧 select_tile 与 kernel 分派同源。
const char *select_tile_for_m(int m) {
    for (const auto &entry : kTileTable) {
        if (m <= entry.max_m) {
            return entry.id;
        }
    }
    return kTileTable[std::size(kTileTable) - 1].id;  // 理论不可达，M <= INT_MAX
}

/// \brief 按 tile id 展开到对应的 run_int8_gemm 模板实例，非法 id 显式报错。
template <typename ElementOutput>
void dispatch_tile(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale, const at::Tensor &b_scale,
                   at::Tensor &c, int M, int N, int K, const std::string &tile, cudaStream_t stream) {
    using cutlass::gemm::GemmShape;
    if (tile == "m16") {
        run_int8_gemm<ElementOutput, GemmShape<16, 64, 128>, GemmShape<16, 64, 64>, 5>(a, b, a_scale, b_scale, c, M, N,
                                                                                       K, stream);
    } else if (tile == "m32") {
        run_int8_gemm<ElementOutput, GemmShape<32, 64, 128>, GemmShape<32, 64, 64>, 5>(a, b, a_scale, b_scale, c, M, N,
                                                                                       K, stream);
    } else if (tile == "m64") {
        run_int8_gemm<ElementOutput, GemmShape<64, 64, 128>, GemmShape<32, 64, 64>, 5>(a, b, a_scale, b_scale, c, M, N,
                                                                                       K, stream);
    } else if (tile == "wide") {
        run_int8_gemm<ElementOutput, GemmShape<128, 128, 64>, GemmShape<64, 64, 64>, 3>(a, b, a_scale, b_scale, c, M, N,
                                                                                        K, stream);
    } else {
        TORCH_CHECK(false, "operators.gemm.cutlass: 未知的 tile id ", tile,
                    "，合法值为 m16/m32/m64/wide 或空串（按 M 自动分档）");
    }
}

void check_inputs(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale, const at::Tensor &b_scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a/b must be on CUDA");
    TORCH_CHECK(a.scalar_type() == at::kChar && b.scalar_type() == at::kChar,
                "operators.gemm.cutlass expects int8 a/b, got ", a.scalar_type(), "/", b.scalar_type());
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a/b must be 2-D");
    TORCH_CHECK(a.size(1) == b.size(1), "K mismatch: a=", a.sizes(), " b=", b.sizes());
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1,
                "a/b must have a contiguous K dimension; call .contiguous() first");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat && b_scale.scalar_type() == at::kFloat,
                "a_scale/b_scale must be float32");
    TORCH_CHECK(a_scale.is_contiguous() && b_scale.is_contiguous(), "a_scale/b_scale must be contiguous");
    TORCH_CHECK(a_scale.numel() == a.size(0), "a_scale must have M entries, got ", a_scale.numel(),
                " vs M=", a.size(0));
    TORCH_CHECK(b_scale.numel() == b.size(0), "b_scale must have N entries, got ", b_scale.numel(),
                " vs N=", b.size(0));
    TORCH_CHECK(a_scale.device() == a.device() && b_scale.device() == a.device() && b.device() == a.device(),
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
/// \param tile 显式 threadblock tile id（"m16"/"m32"/"m64"/"wide"），空串表示按 M
///        自动分档。四档数值口径完全一致，只影响性能。
/// \return [M, N] 的 out_dtype 张量。
///
/// 全程在当前 CUDA stream 上执行，无 host 同步，可被 CUDA graph 捕获（tile 选择是
/// host 侧 M 的确定性函数，capture 期间 M 固定）。K 非 16 字节对齐（int8 下即非 16
/// 元素对齐）或 M/N/K 过小以至排不满一个 threadblock tile 时，`can_implement` 会失败
/// 并转成 `TORCH_CHECK` 报错，不做静默 fallback。
at::Tensor int8_gemm_cutlass(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale,
                             const at::Tensor &b_scale, at::ScalarType out_dtype, const std::string &tile) {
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

    const std::string resolved = tile.empty() ? select_tile_for_m(M) : tile;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (out_dtype == at::kHalf) {
        dispatch_tile<cutlass::half_t>(a, b, a_scale, b_scale, c, M, N, K, resolved, stream);
    } else {
        dispatch_tile<cutlass::bfloat16_t>(a, b, a_scale, b_scale, c, M, N, K, resolved, stream);
    }
    return c;
}

}  // namespace nano_gemm_cutlass

// operators.gemm.cutlass 的 PyTorch extension 绑定。

#include <torch/extension.h>

namespace nano_gemm_cutlass {

at::Tensor int8_gemm_cutlass(const at::Tensor &a, const at::Tensor &b, const at::Tensor &a_scale,
                             const at::Tensor &b_scale, at::ScalarType out_dtype, const std::string &tile);

const char *select_tile_for_m(int m);

}  // namespace nano_gemm_cutlass

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "nano-vllm-opt operators.gemm CUTLASS backend (INT8 W8A8, EVT epilogue)";
    m.def("int8_gemm", &nano_gemm_cutlass::int8_gemm_cutlass, py::arg("a"), py::arg("b"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("out_dtype"), py::arg("tile") = std::string());
    m.def("select_tile", [](int m) { return std::string(nano_gemm_cutlass::select_tile_for_m(m)); }, py::arg("m"));
}
