// Qwen3.5 GDN decode core：按 state slot 原地更新 recurrent state。
//
//   packed Q/K/V + [b|a]
//            |
//      Q/K norm + gate
//            |
//      GDN recurrence
//            |
//   update recurrent state
//            |
//     output / epilogue
//
// 每个 CTA 处理一个 (batch, value head)，state 直接从 persistent pool 读写。
//
// kernel 按 GdnEpilogue 模板化出两个变体，共用同一份 recurrence、layout 与同步不变式：
//   Raw       = recurrent core 的独立基线，直接写 BF16 readout；
//   GatedNorm = 生产 epilogue，复现 standalone Gated RMSNorm/SiLU-gate 的 BF16 数值边界。
// 两个变体各自有独立的零 spill 资源门禁。per-token 量化需要跨 value head 归约，保持为下游
// standalone producer，不把第二阶段伪装成 recurrent core 的一部分。
//
// state 存储按 StateFormat 模板化：FP32 池原样读写；INT8 / FP8 池（与 GDN 检查点同一格式：int8 或 E4M3FN
// 负载 + 每（头，v）列沿 K 一个 FP32 缩放因子）在 pass 1 反量化、pass 2 更新后按列 absmax 重新量化写回。
// 量化数值契约是 KVInt8Policy / KVFp8Policy（__fdiv_rn；INT8 round-half-up，FP8 钳位后 RN 转 E4M3；
// 非有限列收敛为 0 负载 / 1.0 缩放因子），与检查点量化 kernel 对同一 FP32 输入逐位一致；元素级编解码走
// int8_state_codec.cuh / fp8_state_codec.cuh 的等价实现（除法不走 MUFU + slowpath，INT8 另避开
// I2F / F2I / FRND），缩放因子本身仍由 policy 的 scale 计算。
//
// 每个 token 只有 3 次 CTA barrier（prologue、pred 部分和、o / absmax 部分和）：δ 与列缩放因子
// 由每个线程为自己持有的 4 列按原归约次序冗余计算，GatedNorm 的 BF16 舍入与 RMS 由 warp0 独做，
// 数值与「tid < 128 各算一列再经 shared memory 广播」逐位相同。kernel 入口把本 CTA 的状态行
// 预取进 L2，与 prologue 的 Q/K/V 访存和 L2 norm 重叠。状态每步只读一次、写一次，读写都用 streaming
// （evict-first）缓存提示：大 batch 下每层状态远超 L2，不让它挤掉 conv → core → quant 之间流动的激活。可选 PDL 发射（programmatic_launch.cuh）时，slot
// 读取与预取发生在 griddepcontrol.wait 之前，与前驱 conv kernel 的执行重叠。
//
// 另有 kPerPosition 变体供投机验证：同一 CTA 在寄存器里连续推进一条序列的 T_b 个 token
// （行区间 [cu[b], cu[b+1])，各序列 T_b 可不同），从 state_slots[b] 读初始状态，第 t 个 token
// 之后的状态写进 out_slots[b, t]。逐 token 数学与单 token kernel 完全相同，所以
// 「T 次单 token 调用」与「一次 T token 调用」逐位一致（测试以此为 oracle）。
// kPerPosition 与 8-bit state 可叠加：每个位置各自量化并把负载与缩放因子写进 out_slots[b, t]，
// 下一个 token 的寄存器起点取「量化后再反量化」的值（而不是 FP32 原值），与单 token 调用读回
// 已写回 state 的数值一致，逐位一致性因此对 INT8 / FP8 同样成立。

#include "../../../common/cuda/activation_quant_policy.cuh"
#include "../../../common/cuda/block_reduce.cuh"
#include "../../../kv/cuda/kv_quant_policy.cuh"
#include "conv_update.cuh"
#include "fp8_state_codec.cuh"
#include "int8_state_codec.cuh"
#include "programmatic_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/types.h>

#include <algorithm>
#include <type_traits>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace nano_gdn {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kHeadDim = 128;
constexpr int kRowsPerWarp = kHeadDim / kWarps;  // 16
constexpr int kColsPerLane = 4;
constexpr float kSoftplusThreshold = 20.0f;
constexpr int kGateThread = 64;  // warp2 lane0：warp0 / warp1 分别做 Q / K 的 L2 norm

static_assert(kHeadDim == 32 * kColsPerLane, "一个 warp 的 32 个 lane 各持 4 列，正好覆盖 V=128");
static_assert(kHeadDim % kWarps == 0, "K 行必须能均分到 8 个 warp");
static_assert(kThreads == 2 * kHeadDim, "融合 conv 的 Q/K history 写回按一个线程一个 channel 映射");
static_assert(kGateThread / 32 >= 2 && kGateThread < kThreads, "gate 线程必须落在做 Q/K norm 的 warp0 / warp1 之外");
// GatedNorm 之后是否在 core 内完成 per-token 激活量化：NoTokenQuant 只写 BF16 gated 输出；Int8Policy /
// Fp8Policy 时由每个 token 最后完成的 CTA 量化该 token 的全部 value head（见阶段 7）。
struct NoTokenQuant {};
template <typename TokenQuant>
constexpr bool kHasTokenQuant = !std::is_same_v<TokenQuant, NoTokenQuant>;

// epilogue 变体只改变收尾，recurrence / state layout / CTA 映射完全一致。
enum class GdnEpilogue {
    Raw,
    GatedNorm,
};

// 递归状态的存储格式：FP32 原样读写；INT8 / FP8 为 1 字节负载 + 每（头，v）列一个 FP32 缩放因子，
// 两者走同一套「pass 1 反量化、pass 2 后按列 absmax 重新量化」流程，只差 policy 与元素级编解码。
enum class StateFormat {
    Fp32,
    Int8,
    Fp8,
};

template <StateFormat kFormat>
struct StateCodec {};  // FP32 不经过编解码

template <>
struct StateCodec<StateFormat::Int8> {
    using Policy = nano_kv_cache::KVInt8Policy;
    __device__ __forceinline__ static float4 dequant_x4(uint32_t word) { return int8_state::dequant_x4(word); }
    __device__ __forceinline__ static uint32_t quantize_x4(float4 value, float4 scale, float4 reciprocal, float qmax,
                                                           uint32_t keep) {
        return int8_state::quantize_x4(value, scale, reciprocal, qmax, keep);
    }
};

template <>
struct StateCodec<StateFormat::Fp8> {
    using Policy = nano_kv_cache::KVFp8Policy;
    __device__ __forceinline__ static float4 dequant_x4(uint32_t word) { return fp8_state::dequant_x4(word); }
    // qmax 恒为 448，钳位由 cvt 的 satfinite 完成（见 fp8_state_codec.cuh）。
    __device__ __forceinline__ static uint32_t quantize_x4(float4 value, float4 scale, float4 reciprocal, float,
                                                           uint32_t keep) {
        return fp8_state::quantize_x4(value, scale, reciprocal, keep);
    }
};

template <StateFormat kFormat>
const char *state_format_label() {
    if constexpr (kFormat == StateFormat::Int8) {
        return "_int8";
    } else if constexpr (kFormat == StateFormat::Fp8) {
        return "_fp8";
    } else {
        return "";
    }
}

template <bool kDtBiasIsBF16>
__device__ __forceinline__ float load_dt_bias(const void *dt_bias, int hv) {
    if constexpr (kDtBiasIsBF16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(dt_bias)[hv]);
    } else {
        return reinterpret_cast<const float *>(dt_bias)[hv];
    }
}

// 满 warp XOR 归约，结果广播给全部 lane；与 standalone gated_rmsnorm_quant 共用同一 helper。
__device__ __forceinline__ float warp_sum(float value) {
    return nano_reduce::warp_reduce(value, nano_reduce::SumOp{});
}

// 一个 warp 对一个 128 维 head 做 L2 norm 并写进 dst：lane 经 load(dim) 取 dim = lane + 32 i 的 4 个分量（直接读
// mixed_qkv，或融合 conv 时现算），4 个 32 维
// chunk 的平方和按 (c0 + c1) + (c2 + c3) 分组、固定归约次序，lane 0 求 rsqrt(Σ + eps) · multiplier 后广播。
// raw 值先暂存 dst，拿到 scale 后回读缩放，避免在寄存器里常驻 4 个分量。K 传 multiplier = 1（乘 1 精确）。
template <typename Load>
__device__ __forceinline__ void l2_normalize_head(Load load, float *dst, float multiplier, float eps, int lane) {
    float chunk01 = 0.0f;
    float chunk23 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dim = lane + i * 32;
        const float x = load(dim);
        dst[dim] = x;
        const float xx = warp_sum(x * x);
        if (lane == 0) {
            if (i < 2) {
                chunk01 += xx;
            } else {
                chunk23 += xx;
            }
        }
    }
    const float sum = chunk01 + chunk23;
    const float inv_norm = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(sum + eps) * multiplier : 0.0f, 0);
    __syncwarp();  // 暂存的 raw 值对本 warp 全部 lane 可见后再缩放
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[lane + i * 32] *= inv_norm;
    }
}

// 融合 conv 时同一 key head 的 r = HV / H 个 CTA 组成一个 cluster（sm_90+）：都读旧的 Q/K conv history，
// 只有 rank 0 写回新 history。读完后 arrive，rank 0 在 kernel 末尾 wait 之后才写，arrive / wait 相距整个
// recurrence，正常情况下 wait 不等待。cc < 9.0 的设备由 launch 侧拒绝融合 conv；若被误发射则 trap。
__device__ __forceinline__ void cluster_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#else
    __trap();
#endif
}

__device__ __forceinline__ void cluster_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#else
    __trap();
#endif
}

__device__ __forceinline__ unsigned int cluster_rank() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned int rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    return rank;
#else
    __trap();
    return 0;
#endif
}

// 状态行的 L2 预取：只是缓存提示，不改变任何读写语义。sm_90+ 由一个线程发 bulk prefetch（TMA
// 单元，不占寄存器）；更早的架构按 128 B 行由前若干线程各发一条 prefetch。地址必须 16 字节对齐，
// 由 launch 侧对池基址的校验与 (slot, head) 块大小保证。
constexpr int kBulkPrefetchBytes = 16384;
constexpr int kCacheLineBytes = 128;

template <int kBytes>
__device__ __forceinline__ void prefetch_l2(const void *address, int tid) {
    static_assert(kBytes % 16 == 0, "bulk prefetch 的字节数必须是 16 的倍数");
    const char *bytes = static_cast<const char *>(address);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (tid == 0) {
#pragma unroll
        for (int offset = 0; offset < kBytes; offset += kBulkPrefetchBytes) {
            const unsigned int size = kBytes - offset < kBulkPrefetchBytes ? kBytes - offset : kBulkPrefetchBytes;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(bytes + offset), "r"(size));
        }
    }
#else
    for (int line = tid; line * kCacheLineBytes < kBytes; line += kThreads) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(bytes + line * kCacheLineBytes));
    }
#endif
}

// 每 SM 最少驻留的 CTA 数，经 __launch_bounds__ 把寄存器约束在 65536 / (256 * 2) = 128 以内；越界时
// ptxas 会 spill，由零 spill 门禁显式失败。INT8 逐位置变体在 sm_120 上 128 个寄存器放不下，sm_89 上叠加
// core 内 token quant 后也放不下（ptxas 实测均会 spill），这两种保持 1 CTA/SM，与不加约束时的 occupancy
// 相同；FP8 state 沿用同一约束（未单独实测寄存器余量）。
template <bool kQuantState, bool kPerPosition, bool kTokenQuant>
constexpr int min_ctas_per_sm() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    return kQuantState && kPerPosition ? 1 : 2;
#else
    return kQuantState && kPerPosition && kTokenQuant ? 1 : 2;
#endif
}

// 单 token GDN recurrence，1 CTA = (sequence, value_head)，state 全程驻寄存器（映射见文件头）。
// dt_bias 按参数实际 dtype 模板化载入后升 FP32，避免在 Python 侧物化一份 FP32 副本。
// kEpilogue 只改变收尾：Raw 写 BF16 readout；GatedNorm 由 warp0 复现模型
// RMSNorm/SiLU-gate 的数值边界。Raw 路径经 if constexpr 编译期裁掉全部 epilogue 代码，
// 不引入 runtime branch。
template <bool kDtBiasIsBF16, GdnEpilogue kEpilogue, StateFormat kStateFormat, bool kPerPosition = false,
          typename TokenQuant = NoTokenQuant, bool kFusedConv = false>
__global__ void __launch_bounds__(kThreads, min_ctas_per_sm<kStateFormat != StateFormat::Fp32, kPerPosition,
                                                            kHasTokenQuant<TokenQuant>>())
    gdn_decode_core_kernel(const __nv_bfloat16 *__restrict__ mixed_qkv,  // [B*T, C]:(qkv_stride, 1)，packed [Q | K | V]
                           const __nv_bfloat16 *__restrict__ a,          // [B*T, HV]:(gate_stride, 1)
                           const __nv_bfloat16 *__restrict__ b,          // [B*T, HV]:(gate_stride, 1)
                           const float *__restrict__ A_log,              // [HV]
                           const void *__restrict__ dt_bias,             // [HV]，BF16 或 FP32
                           void *__restrict__ pool,  // [capacity, HV, K, V]，FP32 或 int8 / E4M3 负载，原地
                           float *__restrict__ pool_scale,  // [capacity, HV, V]，仅 8-bit state；FP32 为 nullptr
                           const int64_t *__restrict__ state_slots,      // [B]，初始状态
                           const int64_t *__restrict__ out_slots,        // [B, T_max]，kPerPosition 时逐位置写回
                           const int64_t *__restrict__ verify_cu,        // [B+1]，kPerPosition 时各序列的行区间
                           int max_tokens,                               // T_max，out_slots 的行宽
                           __nv_bfloat16 *__restrict__ out,              // [B*T, HV, V]
                           const __nv_bfloat16 *__restrict__ output_gate,   // [B, HV, V]，Raw 为 nullptr
                           const __nv_bfloat16 *__restrict__ norm_weight,   // [V]，Raw 为 nullptr
                           int num_key_heads, int num_value_heads, int64_t qkv_stride, int capacity, int gate_stride,
                           int64_t gate_token_stride, int64_t gate_head_stride, float scale, float recurrence_eps,
                           float norm_eps, float state_qmax, float state_scale_min,
                           void *__restrict__ token_q,         // [B*T, HV*V] payload，仅 token quant
                           float *__restrict__ token_scale,    // [B*T]，仅 token quant
                           float *__restrict__ head_absmax,    // [B*T, HV] 暂存，仅 token quant
                           int *__restrict__ token_counters,   // [>= B*T] 全 0，仅 token quant；自复位
                           __nv_bfloat16 *__restrict__ conv_state,       // [capacity, C, 4]，仅融合 conv，原地
                           const __nv_bfloat16 *__restrict__ conv_weight) {  // [C, 4]，仅融合 conv
    static_assert(!kHasTokenQuant<TokenQuant> || kEpilogue == GdnEpilogue::GatedNorm,
                  "per-token 量化只接在 GatedNorm epilogue 之后");
    static_assert(!kFusedConv || !kPerPosition, "融合 conv 只覆盖单 token 路径");
    constexpr bool kQuantState = kStateFormat != StateFormat::Fp32;
    using Codec = StateCodec<kStateFormat>;
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ __align__(16) float s_v[kHeadDim];
    // pred 与 o 的跨 warp 部分和分两块：pass 1 之后各线程直接读 s_pred 求 δ，中间没有 barrier，
    // 先完成的 warp 可能已在 pass 2 写 o，不能复用同一块。
    __shared__ __align__(16) float s_pred[kWarps][kHeadDim];
    __shared__ __align__(16) float s_o[kWarps][kHeadDim];
    // GatedNorm：BF16 舍入后的 head 输出只由 warp0 读写；SiLU(z) 由 warp3 在 prologue 提前计算，
    // 保持 FP32 到最终乘法，不能额外引入 BF16 舍入。两者都由逐位置变体的末尾 barrier 保护复用。
    __shared__ __align__(16) float s_out[kEpilogue == GdnEpilogue::GatedNorm ? kHeadDim : 1];
    __shared__ float s_output_silu[kEpilogue == GdnEpilogue::GatedNorm ? kHeadDim : 1];
    __shared__ float s_decay;
    __shared__ float s_beta;
    // 8-bit state 专用：各 warp 的列 absmax 部分值。
    __shared__ __align__(16) float s_amax[kQuantState ? kWarps : 1][kHeadDim];
    // token quant 专用：block_reduce 的 scratch 与「本 CTA 是该 token 最后完成者」标记。
    __shared__ float s_reduce[kHasTokenQuant<TokenQuant> ? kWarps : 1];
    __shared__ bool s_last_cta;
    // 融合 conv 专用：Q / K 共 256 个 channel 的新 history，kernel 末尾由 cluster rank 0 写回。
    __shared__ conv_update::BF16x4 s_qk_history[kFusedConv ? 2 * kHeadDim : 1];

    const int hv = blockIdx.x;
    const int64_t sequence = blockIdx.y;
    const int h = hv / (num_value_heads / num_key_heads);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    // 本线程在 pass 1/2、δ、列缩放因子与 GatedNorm 中负责的 4 列。
    const int column = lane * kColsPerLane;
    // 跨 8 个 warp 的部分和归约：单 token 变体全展开，让 8 次 LDS.128 同时在途；逐位置变体的 s[] 要跨
    // token 常驻，全展开会把寄存器推过 128 而 spill，改为逐 warp 顺序累加（次序本来就是 0..7，数值不变）。
    constexpr int kReduceUnroll = kPerPosition ? 1 : kWarps;

    const int64_t slot = state_slots[sequence];
    // 非法 slot 必须显式失败：当成 padding 会静默改写别的请求的 state。-UNDEBUG 保证断言不被删。
    assert(slot >= 0 && slot < capacity && "GDN state slot 越界");
    const int64_t row_begin = kPerPosition ? verify_cu[sequence] : sequence;
    const int num_tokens = kPerPosition ? static_cast<int>(verify_cu[sequence + 1] - row_begin) : 1;
    assert(num_tokens >= 1 && num_tokens <= (kPerPosition ? max_tokens : 1) && "投机验证行数越界");
    const int64_t source_offset = (slot * num_value_heads + hv) * static_cast<int64_t>(kHeadDim * kHeadDim);
    const int64_t source_scale_offset = (slot * num_value_heads + hv) * kHeadDim;
    const float *const source = static_cast<const float *>(pool) + source_offset;
    const uint8_t *const source_q = static_cast<const uint8_t *>(pool) + source_offset;
    const float *const source_scale = kQuantState ? pool_scale + source_scale_offset : nullptr;

    // 阶段 0: 初始状态行与缩放因子预取进 L2；pass 1 的 LDG 排在 prologue 与 barrier 之后，预取把
    // 这次 DRAM 往返移出关键路径。
    if constexpr (kQuantState) {
        prefetch_l2<kHeadDim * kHeadDim>(source_q, tid);
        prefetch_l2<kHeadDim * static_cast<int>(sizeof(float))>(source_scale, tid);
    } else {
        prefetch_l2<kHeadDim * kHeadDim * static_cast<int>(sizeof(float))>(source, tid);
    }
    // 以上只读 slot / verify_cu 与发预取；mixed_qkv、ba、z 由前驱写出，state 的读写也排在这之后。
    programmatic_launch::wait_for_prerequisite_grids();

    float4 s[kRowsPerWarp];
    // 8-bit state：首个 token 取初始槽的缩放因子，之后沿用上一 token 量化时写出的缩放因子。
    float4 column_scale = make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    for (int t = 0; t < num_tokens; ++t) {
    const int64_t row_index = row_begin + t;
    // 写回位置：单 token 原地写初始槽；逐位置变体写 out_slots[b, t]（可与初始槽相同，同一 CTA 先读后写）。
    int64_t state_offset = source_offset;
    int64_t state_scale_offset = source_scale_offset;
    if constexpr (kPerPosition) {
        const int64_t out_slot = out_slots[sequence * max_tokens + t];
        assert(out_slot >= 0 && out_slot < capacity && "GDN 投机状态槽越界");
        state_offset = (out_slot * num_value_heads + hv) * static_cast<int64_t>(kHeadDim * kHeadDim);
        state_scale_offset = (out_slot * num_value_heads + hv) * kHeadDim;
    }
    float *const state = static_cast<float *>(pool) + state_offset;
    uint8_t *const state_q = static_cast<uint8_t *>(pool) + state_offset;
    float *const state_scale = kQuantState ? pool_scale + state_scale_offset : nullptr;

    // 阶段 1: prologue——warp0 / warp1 各自归一化整条 Q / K（融合时现算 conv / SiLU），warp2 lane0 算 decay / beta，
    // warp3 提前计算输出 SiLU(z)，warp4–7 写 s_v，避免 V 排在 Q/K 归约或 gate 之前串行执行。
    // 所有跨 warp 的消费仍在现有 barrier 1 之后，不增加同步。
    const __nv_bfloat16 *token = mixed_qkv + row_index * qkv_stride;
    const int q_channel = h * kHeadDim;
    const int k_channel = num_key_heads * kHeadDim + h * kHeadDim;
    const int v_channel = 2 * num_key_heads * kHeadDim + hv * kHeadDim;
    if constexpr (kFusedConv) {
        // 融合 conv：mixed_qkv 是 conv 之前的 raw projection，Q/K/V 在这里经 conv_step 现算，数值与
        // causal_conv_update_packed 写回的 mixed_qkv 逐位相同。conv state 行与 recurrent state 同一个 slot。
        using conv_update::BF16x4;
        const int64_t conv_dim = 2 * num_key_heads * kHeadDim + num_value_heads * kHeadDim;
        BF16x4 *const conv_rows = reinterpret_cast<BF16x4 *>(conv_state) + slot * conv_dim;
        const BF16x4 *const taps = reinterpret_cast<const BF16x4 *>(conv_weight);
        auto convolve = [&](int channel, BF16x4 &next) {
            return __bfloat162float(conv_update::conv_step(conv_rows[channel], taps[channel], token[channel], next));
        };
        if (warp == 0) {
            l2_normalize_head([&](int dim) { return convolve(q_channel + dim, s_qk_history[dim]); }, s_q, scale,
                              recurrence_eps, lane);
        } else if (warp == 1) {
            l2_normalize_head([&](int dim) { return convolve(k_channel + dim, s_qk_history[kHeadDim + dim]); }, s_k,
                              1.0f, recurrence_eps, lane);
        }
        // V channel 由本 hv 独占，新 history 直接写回；Q/K 的写回见阶段 8。
        if (tid >= kHeadDim) {
            const int dim = tid - kHeadDim;
            BF16x4 next;
            s_v[dim] = convolve(v_channel + dim, next);
            conv_rows[v_channel + dim] = next;
        }
    } else {
        if (warp == 0) {
            l2_normalize_head([&](int dim) { return __bfloat162float(token[q_channel + dim]); }, s_q, scale,
                              recurrence_eps, lane);
        } else if (warp == 1) {
            l2_normalize_head([&](int dim) { return __bfloat162float(token[k_channel + dim]); }, s_k, 1.0f,
                              recurrence_eps, lane);
        }
        if (tid >= kHeadDim) {
            const int dim = tid - kHeadDim;
            s_v[dim] = __bfloat162float(token[v_channel + dim]);
        }
    }
    // gate 不依赖 Q/K norm：放在 warp2，避免排在 Q/K 归约之后串行执行。
    if (tid == kGateThread) {
        const int64_t gate_index = row_index * static_cast<int64_t>(gate_stride) + hv;
        const float x = __bfloat162float(a[gate_index]) + load_dt_bias<kDtBiasIsBF16>(dt_bias, hv);
        const float softplus = x > kSoftplusThreshold ? x : log1pf(expf(x));
        s_decay = expf(-expf(A_log[hv]) * softplus);
        // sigmoid 先舍到 BF16 再升回 FP32：复现生产路径 `in_proj_b(...).sigmoid()` 的 BF16 输出。
        const float sigmoid = 1.0f / (1.0f + expf(-__bfloat162float(b[gate_index])));
        s_beta = __bfloat162float(__float2bfloat16(sigmoid));
    }
    if constexpr (kEpilogue == GdnEpilogue::GatedNorm) {
        if (warp == 3) {
            const __nv_bfloat16 *gate_head = output_gate + row_index * gate_token_stride + hv * gate_head_stride;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dim = lane + i * 32;
                const float gate_value = __bfloat162float(gate_head[dim]);
                s_output_silu[dim] = gate_value / (1.0f + expf(-gate_value));
            }
        }
    }
    __syncthreads();  // barrier 1: Q / K / V、decay / beta 与输出 SiLU(z) 对全 CTA 可见
    if constexpr (kFusedConv) {
        cluster_arrive();  // 本 CTA 对旧 Q/K conv history 的读取已全部完成
    }

    // 阶段 2: pass 1——state 进寄存器（8-bit 先按列缩放因子反量化）并衰减，同时算 pred = k̂ᵀ S 的本 warp 部分和。
    // 第 0 个 token 从初始槽读；之后的 token 直接沿用寄存器里上一 token 的结果。
    if constexpr (kQuantState) {
        if (t == 0) {
            column_scale = __ldcs(reinterpret_cast<const float4 *>(source_scale + column));
        }
    }
    const float decay = s_decay;
    float4 pred = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
        const int row = warp + kWarps * i;
        float4 value;
        if (kPerPosition && t > 0) {
            value = s[i];  // 8-bit 下已是上一 token 量化后再反量化的值
        } else if constexpr (kQuantState) {
            // 与 checkpoint_dequantize_state 同口径：float(q) * scale，衰减另乘，不合并。
            const float4 q = Codec::dequant_x4(
                __ldcs(reinterpret_cast<const unsigned int *>(source_q + row * kHeadDim + column)));
            value = make_float4(q.x * column_scale.x, q.y * column_scale.y, q.z * column_scale.z,
                                q.w * column_scale.w);
        } else {
            value = __ldcs(reinterpret_cast<const float4 *>(source + row * kHeadDim + column));
        }
        value.x *= decay;
        value.y *= decay;
        value.z *= decay;
        value.w *= decay;
        s[i] = value;
        const float kr = s_k[row];
        pred.x = fmaf(kr, value.x, pred.x);
        pred.y = fmaf(kr, value.y, pred.y);
        pred.z = fmaf(kr, value.z, pred.z);
        pred.w = fmaf(kr, value.w, pred.w);
    }
    *reinterpret_cast<float4 *>(&s_pred[warp][column]) = pred;
    __syncthreads();  // barrier 2: 8 个 warp 的 pred 部分和全部落到 s_pred

    // 阶段 3: 每个线程为自己的 4 列求 δ = β (v − Σ_w pred_w)。warp 次序 0..7、从 0 起累加，与原先
    // 「tid < 128 各算一列写 s_delta 再 barrier」的表达式和归约次序相同，8 个 warp 得到同一组值。
    float4 delta;
    {
        float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll kReduceUnroll
        for (int w = 0; w < kWarps; ++w) {
            const float4 part = *reinterpret_cast<const float4 *>(&s_pred[w][column]);
            total.x += part.x;
            total.y += part.y;
            total.z += part.z;
            total.w += part.w;
        }
        const float beta = s_beta;
        const float4 v = *reinterpret_cast<const float4 *>(&s_v[column]);
        delta = make_float4(beta * (v.x - total.x), beta * (v.y - total.y), beta * (v.z - total.z),
                            beta * (v.w - total.w));
    }

    // 阶段 4: pass 2——rank-1 更新、写回 pool（8-bit 暂留寄存器并累积列 absmax）、并算 o = q̂ᵀ S 的本 warp 部分和。
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 amax = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kRowsPerWarp; ++i) {
        const int row = warp + kWarps * i;
        const float kr = s_k[row];
        const float qr = s_q[row];
        float4 value = s[i];
        value.x = fmaf(kr, delta.x, value.x);
        value.y = fmaf(kr, delta.y, value.y);
        value.z = fmaf(kr, delta.z, value.z);
        value.w = fmaf(kr, delta.w, value.w);
        s[i] = value;
        if constexpr (kQuantState) {
            amax.x = int8_state::max_nan(amax.x, fabsf(value.x));
            amax.y = int8_state::max_nan(amax.y, fabsf(value.y));
            amax.z = int8_state::max_nan(amax.z, fabsf(value.z));
            amax.w = int8_state::max_nan(amax.w, fabsf(value.w));
        } else {
            __stcs(reinterpret_cast<float4 *>(state + row * kHeadDim + column), value);
        }
        o.x = fmaf(qr, value.x, o.x);
        o.y = fmaf(qr, value.y, o.y);
        o.z = fmaf(qr, value.z, o.z);
        o.w = fmaf(qr, value.w, o.w);
    }
    *reinterpret_cast<float4 *>(&s_o[warp][column]) = o;
    if constexpr (kQuantState) {
        *reinterpret_cast<float4 *>(&s_amax[warp][column]) = amax;
    }
    // barrier 3: o 与列 absmax 的部分和全部落盘。此后不再有线程读 s_q / s_k / s_v / s_beta / s_pred，
    // 逐位置变体下一 token 的 prologue 只需等末尾 barrier 保护 s_o / s_amax / s_out / s_output_silu 的读取。
    __syncthreads();

    if constexpr (kQuantState) {
        // 阶段 5: 每个线程为自己的 4 列归约 8 个 warp 的 absmax、求缩放因子并量化本线程的 16 行。
        // 8 个 warp 冗余计算同一列的缩放因子，结果逐位相同；只由 warp0 写回全局。旧缩放因子在 pass 1
        // 已读完（逐位置变体只在 t == 0 读），原地覆写安全。
        float4 column_amax = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll kReduceUnroll
        for (int w = 0; w < kWarps; ++w) {
            const float4 part = *reinterpret_cast<const float4 *>(&s_amax[w][column]);
            column_amax.x = int8_state::max_nan(column_amax.x, part.x);
            column_amax.y = int8_state::max_nan(column_amax.y, part.y);
            column_amax.z = int8_state::max_nan(column_amax.z, part.z);
            column_amax.w = int8_state::max_nan(column_amax.w, part.w);
        }
        using Policy = typename Codec::Policy;
        const bool inv_x = !isfinite(column_amax.x);
        const bool inv_y = !isfinite(column_amax.y);
        const bool inv_z = !isfinite(column_amax.z);
        const bool inv_w = !isfinite(column_amax.w);
        const float4 sc = make_float4(Policy::scale(column_amax.x, state_qmax, state_scale_min, inv_x),
                                      Policy::scale(column_amax.y, state_qmax, state_scale_min, inv_y),
                                      Policy::scale(column_amax.z, state_qmax, state_scale_min, inv_z),
                                      Policy::scale(column_amax.w, state_qmax, state_scale_min, inv_w));
        if (warp == 0) {
            __stcs(reinterpret_cast<float4 *>(state_scale + column), sc);
        }
        const uint32_t keep = (inv_x ? 0u : 0x000000FFu) | (inv_y ? 0u : 0x0000FF00u) |
                              (inv_z ? 0u : 0x00FF0000u) | (inv_w ? 0u : 0xFF000000u);
        const float4 reciprocal =
            make_float4(int8_state::refined_reciprocal(sc.x), int8_state::refined_reciprocal(sc.y),
                        int8_state::refined_reciprocal(sc.z), int8_state::refined_reciprocal(sc.w));
#pragma unroll
        for (int i = 0; i < kRowsPerWarp; ++i) {
            const int row = warp + kWarps * i;
            const uint32_t packed = Codec::quantize_x4(s[i], sc, reciprocal, state_qmax, keep);
            __stcs(reinterpret_cast<unsigned int *>(state_q + row * kHeadDim + column), packed);
            if constexpr (kPerPosition) {
                // 下一个 token 必须读到与单 token 调用相同的值：float(q) * scale，而不是量化前的 FP32。
                const float4 q = Codec::dequant_x4(packed);
                s[i] = make_float4(q.x * sc.x, q.y * sc.y, q.z * sc.z, q.w * sc.w);
            }
        }
        if constexpr (kPerPosition) {
            column_scale = sc;
        }
    }

    if constexpr (kEpilogue == GdnEpilogue::Raw) {
        if (tid < kHeadDim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_o[w][tid];
            }
            out[(row_index * num_value_heads + hv) * kHeadDim + tid] = __float2bfloat16(total);
        }
    } else {
        // 阶段 6: Gated RMSNorm epilogue，由 warp0 独做。每个 lane 按 warp 0..7 的次序求自己 4 列的 head
        // 输出并舍到 BF16 再升回 FP32，复现 standalone 路径「core_out 以 BF16 落盘后再读回 FP32」的
        // 数值边界——这一步不能省；经 s_out 转成 lane-strided 布局后，RMS 与 standalone kernel 同口径。
        if (warp == 0) {
            float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll kReduceUnroll
            for (int w = 0; w < kWarps; ++w) {
                const float4 part = *reinterpret_cast<const float4 *>(&s_o[w][column]);
                total.x += part.x;
                total.y += part.y;
                total.z += part.z;
                total.w += part.w;
            }
            *reinterpret_cast<float4 *>(&s_out[column]) = make_float4(
                __bfloat162float(__float2bfloat16(total.x)), __bfloat162float(__float2bfloat16(total.y)),
                __bfloat162float(__float2bfloat16(total.z)), __bfloat162float(__float2bfloat16(total.w)));
            __syncwarp();  // s_out 的 BF16-rounded 表示对 warp0 全部 lane 可见
            // RMS 归约与 standalone gated_rmsnorm_quant_kernel 同口径：lane 步进累加后 warp 归约。
            float sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float value = s_out[lane + i * 32];
                sumsq += value * value;
            }
            sumsq = warp_sum(sumsq);
            const float inv_rms = __shfl_sync(
                0xffffffffu, lane == 0 ? rsqrtf(sumsq / static_cast<float>(kHeadDim) + norm_eps) : 0.0f, 0);
            float head_max = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int dim = lane + i * 32;
                // 与 standalone producer 相同的逐级舍入边界：normalize→BF16，×weight→BF16，
                // ×SiLU(z)→BF16。
                const __nv_bfloat16 normalized = __float2bfloat16(s_out[dim] * inv_rms);
                const __nv_bfloat16 weighted =
                    __float2bfloat16(__bfloat162float(normalized) * __bfloat162float(norm_weight[dim]));
                const __nv_bfloat16 output = __float2bfloat16(__bfloat162float(weighted) * s_output_silu[dim]);
                out[(row_index * num_value_heads + hv) * kHeadDim + dim] = output;
                // 与 standalone per-token producer 同口径：fmaxf 跳过 NaN，max 与归约次序无关。
                head_max = fmaxf(head_max, fabsf(__bfloat162float(output)));
            }
            if constexpr (kHasTokenQuant<TokenQuant>) {
                head_max = nano_reduce::warp_reduce(head_max, nano_reduce::MaxOp{});
                if (lane == 0) {
                    head_absmax[row_index * num_value_heads + hv] = head_max;
                }
            }
        }
    }

    if constexpr (kHasTokenQuant<TokenQuant>) {
        // 阶段 7: per-token 量化。scale 要跨同一 token 的全部 value head 归约，而 CTA 映射是 (token, head)：
        // 每个 CTA 发布本 head 的 BF16 输出与 absmax 后原子计数，最后到达的 CTA 读回整个 token 量化，并把
        // 计数器复位为 0 供下一层 / 下一步复用（graph replay 安全）。数值与 standalone per_token_quant
        // （同一 QuantPolicy、absmax → scale → 1/scale → quantize）逐位相同。
        __threadfence();  // warp0 写出的 out / head_absmax 先于计数对其它 CTA 可见
        __syncthreads();
        if (tid == 0) {
            s_last_cta = atomicAdd(token_counters + row_index, 1) == num_value_heads - 1;
        }
        __syncthreads();
        if (s_last_cta) {
            __threadfence();  // 与其它 CTA 计数前的 fence 配对，之后读到它们的 out / head_absmax
            const float part =
                tid < num_value_heads ? __ldcg(head_absmax + row_index * num_value_heads + tid) : 0.0f;
            // 每个线程最多持有一个 head；HV > kThreads 的几何由 launch 侧拒绝。
            const float token_absmax = nano_reduce::block_reduce(part, 0.0f, s_reduce, nano_reduce::MaxOp{});
            const float row_scale = TokenQuant::scale(token_absmax);
            const float inv_scale = 1.0f / row_scale;
            if (tid == 0) {
                token_scale[row_index] = row_scale;
                token_counters[row_index] = 0;
            }
            using payload_t = typename TokenQuant::payload_t;
            const int64_t row_elements = static_cast<int64_t>(num_value_heads) * kHeadDim;
            const uint4 *src = reinterpret_cast<const uint4 *>(out + row_index * row_elements);
            uint2 *dst = reinterpret_cast<uint2 *>(static_cast<payload_t *>(token_q) + row_index * row_elements);
            for (int vec = tid; vec < row_elements / 8; vec += kThreads) {
                const uint4 packed = __ldcg(src + vec);  // 其它 CTA 写出，绕过 L1
                const __nv_bfloat16 *values = reinterpret_cast<const __nv_bfloat16 *>(&packed);
                __align__(8) payload_t quantized[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    quantized[j] = TokenQuant::quantize(__bfloat162float(values[j]), row_scale, inv_scale);
                }
                dst[vec] = *reinterpret_cast<const uint2 *>(quantized);
            }
        }
    }
    if constexpr (kPerPosition) {
        // 下一个 token 的 prologue 会重写 s_output_silu，pass 2 / epilogue 会重写 s_o / s_amax / s_out / s_last_cta；
        // 本 token 的读取必须先全部完成。
        __syncthreads();
    }
    if constexpr (kFusedConv) {
        // 阶段 8: cluster 内全部 CTA 都已读完旧 Q/K history（arrive 在 barrier 1 之后），rank 0 才写回新 history。
        cluster_wait();
        if (cluster_rank() == 0) {
            const int channel = tid < kHeadDim ? q_channel + tid : k_channel + (tid - kHeadDim);
            const int64_t conv_dim = 2 * num_key_heads * kHeadDim + num_value_heads * kHeadDim;
            reinterpret_cast<conv_update::BF16x4 *>(conv_state)[slot * conv_dim + channel] = s_qk_history[tid];
        }
    }
    }  // for t
}

}  // namespace

namespace {

// 两个模板实例共享同一份寄存器/local 预算判定：取两者中更差的一侧上报。
cudaFuncAttributes worst_of(const cudaFuncAttributes &lhs, const cudaFuncAttributes &rhs) {
    cudaFuncAttributes worst = lhs;
    worst.numRegs = std::max(lhs.numRegs, rhs.numRegs);
    worst.localSizeBytes = std::max(lhs.localSizeBytes, rhs.localSizeBytes);
    worst.sharedSizeBytes = std::max(lhs.sharedSizeBytes, rhs.sharedSizeBytes);
    worst.maxThreadsPerBlock = std::min(lhs.maxThreadsPerBlock, rhs.maxThreadsPerBlock);
    return worst;
}

void check_kernel_attributes(const char *kernel_name, const std::map<std::string, int64_t> &attributes) {
    TORCH_CHECK(attributes.at("max_threads_per_block") >= kThreads, kernel_name, " 的 CTA 需要 ", kThreads,
                " 线程，但本设备上该 kernel 只允许 ", attributes.at("max_threads_per_block"));
    // 零 spill 门禁：localSizeBytes 覆盖 ptxas 的 spill store/load 与任何 local 数组。state 一旦落到
    // local memory，「读一次写一次」的设计前提就没了，性能会静默退化，必须在这里显式失败。
    TORCH_CHECK(attributes.at("local_size_bytes") == 0, kernel_name, " kernel 使用了 ",
                attributes.at("local_size_bytes"), " 字节 local memory（寄存器 spill 或 local 数组）；",
                "零 spill 是该 kernel 的性能不变式，请检查 ptxas -v 与寄存器预算（当前 numRegs=",
                attributes.at("num_regs"), "）");
}

// 同一 epilogue 下两个 dt_bias dtype 实例取更差一侧；不同 epilogue 的资源占用各自独立上报，
// 不让 GatedNorm 的寄存器增长污染 Raw 的门禁。
template <GdnEpilogue kEpilogue, StateFormat kStateFormat = StateFormat::Fp32, bool kPerPosition = false,
          typename TokenQuant = NoTokenQuant, bool kFusedConv = false>
std::map<std::string, int64_t> decode_core_attributes() {
    cudaFuncAttributes with_bias{};
    cudaFuncAttributes without_bias{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &with_bias, gdn_decode_core_kernel<true, kEpilogue, kStateFormat, kPerPosition, TokenQuant, kFusedConv>));
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &without_bias, gdn_decode_core_kernel<false, kEpilogue, kStateFormat, kPerPosition, TokenQuant, kFusedConv>));
    const cudaFuncAttributes worst = worst_of(with_bias, without_bias);
    return {
        {"threads_per_block", kThreads},
        {"num_regs", worst.numRegs},
        {"local_size_bytes", static_cast<int64_t>(worst.localSizeBytes)},
        {"shared_size_bytes", static_cast<int64_t>(worst.sharedSizeBytes)},
        {"max_threads_per_block", worst.maxThreadsPerBlock},
    };
}

}  // namespace

/// \brief 读取 Raw decode core kernel 的资源属性（两个 dt_bias dtype 实例取更差一侧）。
/// \return threads_per_block / num_regs / local_size_bytes / shared_size_bytes / max_threads_per_block。
///
/// 只覆盖 GdnEpilogue::Raw；GatedNorm 有独立的 attributes 入口。供 benchmark 与测试记录
/// 寄存器预算并断言零 spill；生产 launch 首次调用时
/// 用同一组属性做门禁。
std::map<std::string, int64_t> gdn_decode_core_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::Raw>();
}

/// \brief 读取 GatedNorm epilogue 变体的资源属性，口径同 gdn_decode_core_kernel_attributes。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm>();
}

/// \brief 读取 INT8 state 的 GatedNorm 变体资源属性（INT8 活动态路径），口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Int8>();
}

/// \brief 读取 FP8 state 的 GatedNorm 变体资源属性（FP8 活动态路径），口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_fp8_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Fp8>();
}

/// \brief 读取投机验证用的逐位置 GatedNorm 变体（FP32 state）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Fp32, true>();
}

/// \brief 读取投机验证用的逐位置 GatedNorm 变体（INT8 state）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_int8_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Int8, true>();
}

/// \brief 读取投机验证用的逐位置 GatedNorm 变体（FP8 state）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_multi_fp8_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Fp8, true>();
}

namespace {

template <typename TokenQuant>
const char *token_quant_label() {
    if constexpr (std::is_same_v<TokenQuant, nano_activation_quant::Fp8Policy>) {
        return "_fp8_quant";
    } else if constexpr (std::is_same_v<TokenQuant, nano_activation_quant::Int8Policy>) {
        return "_int8_quant";
    } else {
        return "";
    }
}

// 每个模板实例首次 launch 时核对一次资源属性（零 spill 门禁），结果按实例缓存。
template <GdnEpilogue kEpilogue, StateFormat kStateFormat, bool kPerPosition, typename TokenQuant, bool kFusedConv>
void check_launch_config_once() {
    static const bool checked = [] {
        const std::string name = std::string("gdn_decode_core_") +
                                 (kEpilogue == GdnEpilogue::Raw ? "raw" : "gated_norm") + (kPerPosition ? "_multi" : "") +
                                 state_format_label<kStateFormat>() + token_quant_label<TokenQuant>() +
                                 (kFusedConv ? "_fused_conv" : "");
        check_kernel_attributes(name.c_str(),
                                decode_core_attributes<kEpilogue, kStateFormat, kPerPosition, TokenQuant, kFusedConv>());
        return true;
    }();
    (void)checked;
}

// 校验 packed [b | a] 并解析列基址；B=0 时返回空指针对（不参与寻址），gate_stride 恒为 2*HV。
std::pair<const __nv_bfloat16 *, const __nv_bfloat16 *> resolve_packed_ba(const at::Tensor &mixed_qkv,
                                                                          const at::Tensor &ba,
                                                                          int64_t num_value_heads) {
    TORCH_CHECK(ba.is_cuda() && ba.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(ba.is_contiguous(), "gdn_decode_core requires contiguous inputs");
    TORCH_CHECK(ba.scalar_type() == at::kBFloat16, "gdn_decode_core_packed only supports bfloat16 ba, got ",
                ba.scalar_type());
    TORCH_CHECK(ba.dim() == 2, "gdn_decode_core_packed: ba must be [B, 2*HV]");
    TORCH_CHECK(ba.size(0) == mixed_qkv.size(0) && ba.size(1) == 2 * num_value_heads,
                "ba must be [B, 2*HV] with HV=", num_value_heads, ", got ", ba.sizes());
    if (mixed_qkv.size(0) == 0) {
        return {nullptr, nullptr};
    }
    const auto *base = reinterpret_cast<const __nv_bfloat16 *>(ba.data_ptr<at::BFloat16>());
    return {base + num_value_heads, base};
}

// output_gate 是 qkvz split 后的 view [B, HV, V]：末维连续、head 步长恰为 V，token 步长
// 允许大于 HV*V——绝不要求 contiguous，也不允许调用侧 .contiguous() 物化副本。
void check_output_gate_and_weight(const at::Tensor &output_gate, const at::Tensor &norm_weight,
                                  const at::Tensor &mixed_qkv, int64_t num_value_heads) {
    TORCH_CHECK(output_gate.is_cuda() && output_gate.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(output_gate.scalar_type() == at::kBFloat16, "output_gate must be bfloat16, got ",
                output_gate.scalar_type());
    TORCH_CHECK(output_gate.dim() == 3 && output_gate.size(0) == mixed_qkv.size(0) &&
                    output_gate.size(1) == num_value_heads && output_gate.size(2) == kHeadDim,
                "output_gate must be [B, HV, 128] with HV=", num_value_heads, ", got ", output_gate.sizes());
    TORCH_CHECK(output_gate.stride(2) == 1 && output_gate.stride(1) == kHeadDim,
                "output_gate requires stride(2)==1 and stride(1)==128, got strides ", output_gate.strides());
    TORCH_CHECK(output_gate.size(0) <= 1 || output_gate.stride(0) >= num_value_heads * kHeadDim,
                "output_gate requires stride(0) >= HV*V, got stride ", output_gate.stride(0));
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.device() == mixed_qkv.device(),
                "gdn_decode_core requires all tensors on the same CUDA device");
    TORCH_CHECK(norm_weight.scalar_type() == at::kBFloat16, "norm_weight must be bfloat16, got ",
                norm_weight.scalar_type());
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.size(0) == kHeadDim, "norm_weight must be [128], got ",
                norm_weight.sizes());
    TORCH_CHECK(norm_weight.is_contiguous(), "norm_weight must be contiguous");
}

// 校验与 launch：a / b 指针已按 packed 布局解析，gate_stride 为它们的行步长（元素）。
// output_gate / norm_weight 仅在 GatedNorm 下非空；Raw 调用传空并在编译期裁掉相关路径。
// core 内 per-token 量化的输出与暂存：payload [rows, HV*V]、scale [rows]、head absmax [rows, HV]、计数器。
struct TokenQuantBuffers {
    void *payload = nullptr;
    float *scale = nullptr;
    float *head_absmax = nullptr;
    int *counters = nullptr;
};

// 融合 conv 的输入：conv state pool 与 conv1d 权重；两者都为 nullptr 表示 mixed_qkv 已是 conv 输出。
struct FusedConvInputs {
    const at::Tensor *conv_state = nullptr;   // [capacity, C, 4] BF16，原地
    const at::Tensor *conv_weight = nullptr;  // [C, 4] BF16
};

template <GdnEpilogue kEpilogue, bool kPerPosition = false, typename TokenQuant = NoTokenQuant,
          bool kFusedConv = false>
at::Tensor launch_gdn_decode_core(const at::Tensor &mixed_qkv, const at::Tensor &gate_owner, const __nv_bfloat16 *a,
                                  const __nv_bfloat16 *b, int64_t gate_stride, const at::Tensor &A_log,
                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                  const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                  double state_scale_min, const at::Tensor &state_slots, int64_t num_key_heads,
                                  int64_t head_dim, double scale, double recurrence_eps,
                                  const __nv_bfloat16 *output_gate = nullptr, int64_t gate_token_stride = 0,
                                  int64_t gate_head_stride = 0, const __nv_bfloat16 *norm_weight = nullptr,
                                  double norm_eps = 0.0, const at::Tensor *out_slots = nullptr,
                                  const at::Tensor *verify_cu = nullptr, bool programmatic = false,
                                  const TokenQuantBuffers &token_quant = {}, const FusedConvInputs &fused_conv = {}) {
    for (const auto *tensor : {&mixed_qkv, &gate_owner, &A_log, &dt_bias, &recurrent_state, &state_slots}) {
        TORCH_CHECK(tensor->is_cuda() && tensor->device() == mixed_qkv.device(),
                    "gdn_decode_core requires all tensors on the same CUDA device");
    }
    for (const auto *tensor : {&gate_owner, &A_log, &dt_bias, &recurrent_state, &state_slots}) {
        TORCH_CHECK(tensor->is_contiguous(), "gdn_decode_core requires contiguous inputs (except mixed_qkv rows)");
    }
    // mixed_qkv 只要求最后维连续：它通常是 in_proj_qkvz 输出 [B, C + value_dim] 的前 C 列视图，
    // 由 causal_conv_update_packed 原地写好；行步长直接取 stride(0)（B<=1 时不参与寻址）。
    TORCH_CHECK(mixed_qkv.dim() == 2 && (mixed_qkv.size(1) == 0 || mixed_qkv.stride(1) == 1),
                "gdn_decode_core requires mixed_qkv [B, C] with a contiguous last dim, got strides ",
                mixed_qkv.strides());
    TORCH_CHECK(mixed_qkv.size(0) <= 1 || mixed_qkv.stride(0) >= mixed_qkv.size(1),
                "gdn_decode_core requires mixed_qkv.stride(0) >= C, got stride ", mixed_qkv.stride(0),
                " for C=", mixed_qkv.size(1));
    TORCH_CHECK(mixed_qkv.scalar_type() == at::kBFloat16, "gdn_decode_core only supports bfloat16 mixed_qkv, got ",
                mixed_qkv.scalar_type());
    TORCH_CHECK(A_log.scalar_type() == at::kFloat, "A_log must be float32, got ", A_log.scalar_type());
    TORCH_CHECK(dt_bias.scalar_type() == at::kBFloat16 || dt_bias.scalar_type() == at::kFloat,
                "dt_bias must be bfloat16 or float32, got ", dt_bias.scalar_type());
    // state 格式由 recurrent_state 的 dtype 决定：FP32 不带缩放因子；int8 / float8_e4m3fn 必须带
    // [capacity, HV, V] FP32 列缩放因子（与 GDN 同格式检查点一致）。两者不匹配显式报错，不猜测。
    const at::ScalarType state_dtype = recurrent_state.scalar_type();
    const StateFormat state_format = state_dtype == at::kChar             ? StateFormat::Int8
                                     : state_dtype == at::kFloat8_e4m3fn ? StateFormat::Fp8
                                                                          : StateFormat::Fp32;
    TORCH_CHECK(state_format != StateFormat::Fp32 || state_dtype == at::kFloat,
                "recurrent_state must be float32, int8 or float8_e4m3fn, got ", state_dtype);
    const bool quantized_state = state_format != StateFormat::Fp32;
    TORCH_CHECK(quantized_state == state_scale.has_value(),
                "int8 / float8_e4m3fn recurrent_state requires state_scale, float32 recurrent_state must not pass it");
    TORCH_CHECK(state_slots.scalar_type() == at::kLong, "state_slots must be int64");
    TORCH_CHECK(mixed_qkv.dim() == 2 && A_log.dim() == 1 && dt_bias.dim() == 1 && recurrent_state.dim() == 4 &&
                    state_slots.dim() == 1,
                "gdn_decode_core: mixed_qkv [B,C], A_log/dt_bias [HV], recurrent_state [capacity,HV,K,V], "
                "state_slots [B]");
    TORCH_CHECK(head_dim == kHeadDim && recurrent_state.size(2) == kHeadDim && recurrent_state.size(3) == kHeadDim,
                "gdn_decode_core only supports K = V = 128, got head_dim=", head_dim,
                " state=", recurrent_state.sizes());

    const int64_t rows = mixed_qkv.size(0);
    const int64_t conv_dim = mixed_qkv.size(1);
    // kPerPosition 下各序列的行按 verify_cu 连续排布，state_slots 仍是每序列一个初始槽。
    // cu 的内容在 device 上，host 不做同步校验；行区间越界由 kernel 内 assert 拦截。
    int64_t max_tokens = 1;
    int64_t batch = rows;
    if constexpr (kPerPosition) {
        TORCH_CHECK(out_slots != nullptr && verify_cu != nullptr, "逐位置 decode core 需要 out_slots 与 verify_cu");
        TORCH_CHECK(out_slots->is_cuda() && out_slots->device() == mixed_qkv.device() && out_slots->is_contiguous() &&
                        out_slots->scalar_type() == at::kLong && out_slots->dim() == 2,
                    "out_slots must be contiguous int64 [B, T_max] on the same CUDA device");
        TORCH_CHECK(verify_cu->is_cuda() && verify_cu->device() == mixed_qkv.device() && verify_cu->is_contiguous() &&
                        verify_cu->scalar_type() == at::kLong && verify_cu->dim() == 1 &&
                        verify_cu->size(0) == out_slots->size(0) + 1,
                    "verify_cu must be contiguous int64 [B+1] matching out_slots [B, T_max]");
        batch = out_slots->size(0);
        max_tokens = out_slots->size(1);
        TORCH_CHECK(max_tokens >= 1 && rows <= batch * max_tokens && rows >= batch,
                    "mixed_qkv rows ", rows, " must lie in [B, B*T_max] for out_slots ", out_slots->sizes());
    }
    const int64_t qkv_stride = rows > 1 ? mixed_qkv.stride(0) : conv_dim;
    const int64_t capacity = recurrent_state.size(0);
    const int64_t num_value_heads = recurrent_state.size(1);
    TORCH_CHECK(num_key_heads > 0 && num_value_heads % num_key_heads == 0, "HV must be a multiple of H");
    TORCH_CHECK(A_log.size(0) == num_value_heads && dt_bias.size(0) == num_value_heads, "A_log/dt_bias must be [HV]");
    TORCH_CHECK(conv_dim == 2 * num_key_heads * head_dim + num_value_heads * head_dim, "mixed_qkv width ", conv_dim,
                " != 2*H*K + HV*V");
    TORCH_CHECK(state_slots.size(0) == batch, "state_slots must hold one slot per sequence, got ", state_slots.size(0),
                " for batch ", batch);
    TORCH_CHECK(capacity <= std::numeric_limits<int>::max(), "capacity exceeds the CUDA kernel index range");
    TORCH_CHECK(gate_stride <= std::numeric_limits<int>::max(), "gate stride exceeds the CUDA kernel index range");
    // FP32 state 按 float4、8-bit 负载按 4 字节读写，kernel 入口还对每个 (slot, head) 块发 L2 bulk prefetch，
    // 源地址须 16 字节对齐；块大小是 16 的倍数，只需校验基址。contiguous 不蕴含对齐（任意 storage offset
    // 的 view 也 contiguous）。
    TORCH_CHECK((reinterpret_cast<uintptr_t>(recurrent_state.data_ptr()) & 0xF) == 0,
                "recurrent_state must be 16-byte aligned for vector access and L2 bulk prefetch");
    float *state_scale_ptr = nullptr;
    if (quantized_state) {
        const at::Tensor &sc = *state_scale;
        TORCH_CHECK(sc.is_cuda() && sc.device() == mixed_qkv.device(),
                    "gdn_decode_core requires all tensors on the same CUDA device");
        TORCH_CHECK(sc.scalar_type() == at::kFloat && sc.is_contiguous() && sc.dim() == 3 &&
                        sc.size(0) == recurrent_state.size(0) && sc.size(1) == recurrent_state.size(1) &&
                        sc.size(2) == kHeadDim,
                    "state_scale must be contiguous float32 [capacity, HV, V], got ", sc.sizes(), " ",
                    sc.scalar_type());
        TORCH_CHECK((reinterpret_cast<uintptr_t>(sc.data_ptr()) & 0xF) == 0,
                    "state_scale must be 16-byte aligned for float4 access");
        state_scale_ptr = sc.data_ptr<float>();
    }

    const at::cuda::CUDAGuard guard(mixed_qkv.device());
    // 与 causal_conv_update_qkv 同一理由：首次调用核对 launch 配置并解析 function handle；这里还多守
    // 一条零 spill 门禁（见文件头）。每个 (epilogue, state 格式, 逐位置, token quant) 实例各自持有独立
    // 门禁，一个变体的寄存器增长不会让其它变体失效。
    if (state_format == StateFormat::Int8) {
        check_launch_config_once<kEpilogue, StateFormat::Int8, kPerPosition, TokenQuant, kFusedConv>();
    } else if (state_format == StateFormat::Fp8) {
        check_launch_config_once<kEpilogue, StateFormat::Fp8, kPerPosition, TokenQuant, kFusedConv>();
    } else {
        check_launch_config_once<kEpilogue, StateFormat::Fp32, kPerPosition, TokenQuant, kFusedConv>();
    }

    // 融合 conv：同一 key head 的 r = HV / H 个 CTA 组成 cluster，需要 sm_90+；其余契约与 causal_conv_update_packed
    // 相同（BF16、W=4、8 字节对齐、conv pool 与 recurrent pool 同一 slot 空间）。
    unsigned int cluster_x = 1;
    __nv_bfloat16 *conv_state_ptr = nullptr;
    const __nv_bfloat16 *conv_weight_ptr = nullptr;
    if constexpr (kFusedConv) {
        TORCH_CHECK(fused_conv.conv_state != nullptr && fused_conv.conv_weight != nullptr,
                    "融合 conv 需要 conv_state 与 conv_weight");
        const at::Tensor &conv_state = *fused_conv.conv_state;
        const at::Tensor &conv_weight = *fused_conv.conv_weight;
        TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 9,
                    "gdn_decode_core 融合 conv 依赖 thread block cluster，需要 sm_90+；当前设备请走 causal_conv_update_packed");
        const int64_t conv_dim = mixed_qkv.size(1);
        for (const auto *tensor : {&conv_state, &conv_weight}) {
            TORCH_CHECK(tensor->is_cuda() && tensor->device() == mixed_qkv.device() &&
                            tensor->scalar_type() == at::kBFloat16 && tensor->is_contiguous() &&
                            (reinterpret_cast<uintptr_t>(tensor->data_ptr()) & 0x7) == 0,
                        "conv_state / conv_weight must be contiguous, 8-byte aligned bfloat16 CUDA tensors");
        }
        TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(0) == recurrent_state.size(0) &&
                        conv_state.size(1) == conv_dim && conv_state.size(2) == conv_update::kConvWidth,
                    "conv_state must be [capacity, C, 4] matching recurrent_state capacity, got ", conv_state.sizes());
        TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(0) == conv_dim &&
                        conv_weight.size(1) == conv_update::kConvWidth,
                    "conv_weight must be [C, 4], got ", conv_weight.sizes());
        const int64_t heads_per_key_head = recurrent_state.size(1) / num_key_heads;
        TORCH_CHECK(heads_per_key_head >= 1 && heads_per_key_head <= 8,
                    "融合 conv 的 cluster 大小 HV / H 必须在 [1, 8]，got ", heads_per_key_head);
        cluster_x = static_cast<unsigned int>(heads_per_key_head);
        conv_state_ptr = reinterpret_cast<__nv_bfloat16 *>(conv_state.data_ptr<at::BFloat16>());
        conv_weight_ptr = reinterpret_cast<const __nv_bfloat16 *>(conv_weight.data_ptr<at::BFloat16>());
    }

    auto out = at::empty({rows, num_value_heads, head_dim}, mixed_qkv.options());
    if (batch == 0) {
        return out;
    }
    const float resolved_scale = scale > 0.0 ? static_cast<float>(scale) : 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned int>(num_value_heads), static_cast<unsigned int>(batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto kernel) {
        programmatic_launch::launch(
            kernel, grid, dim3(kThreads), stream, programmatic, cluster_x,
            reinterpret_cast<const __nv_bfloat16 *>(mixed_qkv.data_ptr<at::BFloat16>()), a, b, A_log.data_ptr<float>(),
            dt_bias.data_ptr(), recurrent_state.data_ptr(), state_scale_ptr, state_slots.data_ptr<int64_t>(),
            kPerPosition ? out_slots->data_ptr<int64_t>() : nullptr,
            kPerPosition ? verify_cu->data_ptr<int64_t>() : nullptr, static_cast<int>(max_tokens),
            reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()), output_gate, norm_weight,
            static_cast<int>(num_key_heads), static_cast<int>(num_value_heads), qkv_stride, static_cast<int>(capacity),
            static_cast<int>(gate_stride), gate_token_stride, gate_head_stride, resolved_scale,
            static_cast<float>(recurrence_eps), static_cast<float>(norm_eps), static_cast<float>(state_qmax),
            static_cast<float>(state_scale_min), token_quant.payload, token_quant.scale, token_quant.head_absmax,
            token_quant.counters, conv_state_ptr, conv_weight_ptr);
    };
    const bool bf16_bias = dt_bias.scalar_type() == at::kBFloat16;
    auto launch_format = [&](auto format) {
        constexpr StateFormat kFormat = decltype(format)::value;
        bf16_bias ? launch(gdn_decode_core_kernel<true, kEpilogue, kFormat, kPerPosition, TokenQuant, kFusedConv>)
                  : launch(gdn_decode_core_kernel<false, kEpilogue, kFormat, kPerPosition, TokenQuant, kFusedConv>);
    };
    if (state_format == StateFormat::Int8) {
        launch_format(std::integral_constant<StateFormat, StateFormat::Int8>{});
    } else if (state_format == StateFormat::Fp8) {
        launch_format(std::integral_constant<StateFormat, StateFormat::Fp8>{});
    } else {
        launch_format(std::integral_constant<StateFormat, StateFormat::Fp32>{});
    }
    return out;
}

}  // namespace

/// \brief Qwen3.5 GDN 单 token decode core：按 state_slots 原地更新 recurrent pool 并返回 per-head 输出。
/// \param mixed_qkv [B, C] BF16，packed [Q | K | V]，C = 2·H·K + HV·V；最后维连续，行步长可大于 C
///        （in_proj_qkvz 输出的前 C 列视图）。
/// \param ba [B, 2·HV] BF16 contiguous，前 HV 列是 b、后 HV 列是 a（`in_proj_ba = [in_proj_b | in_proj_a]` 的输出）。
/// \param A_log [HV] FP32 contiguous。
/// \param dt_bias [HV] BF16 或 FP32 contiguous，按参数实际 dtype；kernel 载入后升 FP32。
/// \param recurrent_state [capacity, HV, K, V] FP32 或 int8 / float8_e4m3fn 负载，基址 16 字节对齐，contiguous；
///        原地改写 state_slots 指向的行。
/// \param state_scale 8-bit state 时必传：[capacity, HV, V] FP32 contiguous 列缩放因子，与负载同步原地改写；
///        FP32 state 时必须为空。
/// \param state_qmax / state_scale_min 8-bit state 的量化上界（INT8 127、FP8 448）与缩放因子下限（GDN 检查点契约常量）。
/// \param state_slots [B] int64 contiguous，互异且落在 [0, capacity)；越界 device assert。
/// \param scale 非正表示按 head_dim^-0.5 解析。
/// \return [B, HV, V] BF16，新分配。
///
/// 当前 stream 上异步执行，无 host 同步、无 kernel 内分配，可被 CUDA graph 捕获。B=0 在解析 packed 指针
/// 偏移之前直接返回空结果、不 launch。只接受 K = V = 128、HV % H == 0；其它几何显式报错，不做 fallback。
at::Tensor gdn_decode_core_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &A_log,
                                       const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                       const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                       double state_scale_min, const at::Tensor &state_slots, int64_t num_key_heads,
                                       int64_t head_dim, double scale, double eps) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::Raw>(mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias,
                                                    recurrent_state, state_scale, state_qmax, state_scale_min,
                                                    state_slots, num_key_heads, head_dim, scale, eps);
}

/// \brief 生产 decode core + Gated RMSNorm epilogue，返回 BF16 gated 输出。
/// \param mixed_qkv / ba / A_log / dt_bias / recurrent_state / state_scale / state_qmax / state_scale_min /
///        state_slots / scale 同 gdn_decode_core_packed_cuda。
/// \param output_gate [B, HV, V] BF16，qkvz split 后 z 的 view：stride(2)==1、stride(1)==V，
///        stride(0) 允许大于 HV·V；不要求 contiguous。
/// \param norm_weight [V] BF16 contiguous，即 Qwen3_5RMSNormGated.weight。
/// \param recurrence_eps Q/K L2 norm 的 epsilon。
/// \param norm_eps Gated RMSNorm 的 epsilon（与 recurrence_eps 是两个独立数学含义）。
/// \param conv_state / conv_weight 可选，必须同时给出：给出时 mixed_qkv 是 conv 之前的 raw projection（in_proj_qkvz
///        输出的前 C 列视图），conv + SiLU 在 core 内完成并原地更新 conv_state（[capacity, C, 4] BF16，与
///        recurrent_state 同一 slot 空间），数值与先调用 causal_conv_update_packed 逐位相同；需要 sm_90+
///        （同一 key head 的 HV / H 个 CTA 组成 cluster），其它设备显式报错。
/// \param programmatic 以 PDL 发射（programmatic_launch.cuh）：调用方保证流内前驱不写 state_slots，且前驱
///        若是 PDL kernel，则它在 griddepcontrol.wait 之后才 launch_dependents；cc < 9.0 时忽略。
/// \return [B, HV, V] BF16，新分配；数值边界与「gdn_decode_core_packed → standalone
///         gated_rmsnorm_quant 的 norm/gate 段」一致。
///
/// 当前 stream 上异步执行，可被 CUDA graph 捕获。token-wide INT8/FP8 量化由调用方在该输出上
/// 使用现有 per-token producer 完成。
at::Tensor gdn_decode_core_gated_norm_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                  const at::Tensor &output_gate, const at::Tensor &A_log,
                                                  const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                  const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                                  double state_scale_min, const at::Tensor &state_slots,
                                                  const at::Tensor &norm_weight, int64_t num_key_heads,
                                                  int64_t head_dim, double scale, double recurrence_eps,
                                                  double norm_eps, const c10::optional<at::Tensor> &conv_state,
                                                  const c10::optional<at::Tensor> &conv_weight, bool programmatic) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    TORCH_CHECK(conv_state.has_value() == conv_weight.has_value(), "conv_state 与 conv_weight 必须同时给出或同时省略");
    const auto *gate_ptr = mixed_qkv.size(0) == 0
                               ? nullptr
                               : reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>());
    const auto *weight_ptr = mixed_qkv.size(0) == 0
                                 ? nullptr
                                 : reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>());
    if (conv_state.has_value()) {
        return launch_gdn_decode_core<GdnEpilogue::GatedNorm, false, NoTokenQuant, true>(
            mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_scale, state_qmax,
            state_scale_min, state_slots, num_key_heads, head_dim, scale, recurrence_eps, gate_ptr,
            output_gate.stride(0), output_gate.stride(1), weight_ptr, norm_eps, nullptr, nullptr, programmatic, {},
            FusedConvInputs{&*conv_state, &*conv_weight});
    }
    return launch_gdn_decode_core<GdnEpilogue::GatedNorm>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_scale, state_qmax,
        state_scale_min, state_slots, num_key_heads, head_dim, scale, recurrence_eps, gate_ptr, output_gate.stride(0),
        output_gate.stride(1), weight_ptr, norm_eps, nullptr, nullptr, programmatic);
}

/// \brief 投机验证用的逐位置 decode core：每条序列连续推进 T_b 个 token，逐位置写状态槽。
/// \param mixed_qkv / ba / output_gate [N, ...]，序列 b 占行 [verify_cu[b], verify_cu[b+1])；
///        其余布局契约同 gdn_decode_core_gated_norm_packed_cuda。
/// \param recurrent_state / state_scale / state_qmax / state_scale_min 同 gdn_decode_core_packed_cuda：FP32 或
///        INT8 / FP8（带 [capacity, HV, V] 列缩放因子）；8-bit 时每个位置各自量化并写出负载与缩放因子。
/// \param state_slots [B] int64，初始状态所在槽（上一步已提交的状态），只读。
/// \param out_slots [B, T_max] int64 contiguous，第 t 个 token 之后的状态写进 out_slots[b, t]；
///        允许与 state_slots[b] 相同（同一 CTA 先读后写），不同序列之间必须互不相交。
/// \param verify_cu [B+1] int64 device，行区间前缀和，1 <= T_b <= T_max。
/// \param programmatic 同 gdn_decode_core_gated_norm_packed_cuda；前驱同样不得写 out_slots / verify_cu。
/// \return [N, HV, V] BF16 gated 输出，新分配。
///
/// 当前 stream 上异步执行，无 host 同步，可被 CUDA graph 捕获。
at::Tensor gdn_decode_core_gated_norm_multi_packed_cuda(const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                                        const at::Tensor &output_gate, const at::Tensor &A_log,
                                                        const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                                        const c10::optional<at::Tensor> &state_scale,
                                                        double state_qmax, double state_scale_min,
                                                        const at::Tensor &state_slots, const at::Tensor &out_slots,
                                                        const at::Tensor &verify_cu, const at::Tensor &norm_weight,
                                                        int64_t num_key_heads, int64_t head_dim, double scale,
                                                        double recurrence_eps, double norm_eps, bool programmatic) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    return launch_gdn_decode_core<GdnEpilogue::GatedNorm, true>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_scale, state_qmax,
        state_scale_min, state_slots, num_key_heads, head_dim, scale, recurrence_eps,
        mixed_qkv.size(0) == 0
            ? nullptr
            : reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>()),
        output_gate.stride(0), output_gate.stride(1),
        mixed_qkv.size(0) == 0 ? nullptr
                               : reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>()),
        norm_eps, &out_slots, &verify_cu, programmatic);
}

namespace {

// 融合 per-token 量化的公共骨架：校验计数器、分配 payload / scale / head absmax，再走同一个 launch。
template <bool kPerPosition, typename TokenQuant, bool kFusedConv>
std::vector<at::Tensor> launch_gated_norm_token_quant(
    const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &output_gate, const at::Tensor &A_log,
    const at::Tensor &dt_bias, const at::Tensor &recurrent_state, const c10::optional<at::Tensor> &state_scale,
    double state_qmax, double state_scale_min, const at::Tensor &state_slots, const at::Tensor *out_slots,
    const at::Tensor *verify_cu, const at::Tensor &norm_weight, const at::Tensor &token_counters,
    int64_t num_key_heads, int64_t head_dim, double scale, double recurrence_eps, double norm_eps,
    at::ScalarType payload_dtype, bool programmatic, const FusedConvInputs &fused_conv) {
    const int64_t num_value_heads = recurrent_state.dim() == 4 ? recurrent_state.size(1) : -1;
    const auto [a, b] = resolve_packed_ba(mixed_qkv, ba, num_value_heads);
    check_output_gate_and_weight(output_gate, norm_weight, mixed_qkv, num_value_heads);
    const int64_t rows = mixed_qkv.size(0);
    TORCH_CHECK(num_value_heads > 0 && num_value_heads <= kThreads, "per-token quant 需要 0 < HV <= ", kThreads,
                "（每个线程归约一个 head 的 absmax），got HV=", num_value_heads);
    TORCH_CHECK(token_counters.is_cuda() && token_counters.device() == mixed_qkv.device() &&
                    token_counters.scalar_type() == at::kInt && token_counters.dim() == 1 &&
                    token_counters.is_contiguous() && token_counters.size(0) >= rows,
                "token_counters must be a contiguous int32 [>= rows] CUDA tensor of zeros, got ",
                token_counters.sizes(), " ", token_counters.scalar_type(), " for rows=", rows);
    const auto options = mixed_qkv.options();
    auto payload = at::empty({rows, num_value_heads * kHeadDim}, options.dtype(payload_dtype));
    auto token_scale = at::empty({rows}, options.dtype(at::kFloat));
    if (rows == 0) {
        return {payload, token_scale};
    }
    auto head_absmax = at::empty({rows, num_value_heads}, options.dtype(at::kFloat));
    TokenQuantBuffers buffers;
    buffers.payload = payload.data_ptr();
    buffers.scale = token_scale.data_ptr<float>();
    buffers.head_absmax = head_absmax.data_ptr<float>();
    buffers.counters = token_counters.data_ptr<int>();
    launch_gdn_decode_core<GdnEpilogue::GatedNorm, kPerPosition, TokenQuant, kFusedConv>(
        mixed_qkv, ba, a, b, 2 * num_value_heads, A_log, dt_bias, recurrent_state, state_scale, state_qmax,
        state_scale_min, state_slots, num_key_heads, head_dim, scale, recurrence_eps,
        reinterpret_cast<const __nv_bfloat16 *>(output_gate.data_ptr<at::BFloat16>()), output_gate.stride(0),
        output_gate.stride(1), reinterpret_cast<const __nv_bfloat16 *>(norm_weight.data_ptr<at::BFloat16>()),
        norm_eps, out_slots, verify_cu, programmatic, buffers, fused_conv);
    return {payload, token_scale};
}

template <bool kPerPosition, bool kFusedConv>
std::vector<at::Tensor> dispatch_token_quant(bool fp8, const at::Tensor &mixed_qkv, const at::Tensor &ba,
                                             const at::Tensor &output_gate, const at::Tensor &A_log,
                                             const at::Tensor &dt_bias, const at::Tensor &recurrent_state,
                                             const c10::optional<at::Tensor> &state_scale, double state_qmax,
                                             double state_scale_min, const at::Tensor &state_slots,
                                             const at::Tensor *out_slots, const at::Tensor *verify_cu,
                                             const at::Tensor &norm_weight, const at::Tensor &token_counters,
                                             int64_t num_key_heads, int64_t head_dim, double scale,
                                             double recurrence_eps, double norm_eps, bool programmatic,
                                             const FusedConvInputs &fused_conv) {
    if (fp8) {
        return launch_gated_norm_token_quant<kPerPosition, nano_activation_quant::Fp8Policy, kFusedConv>(
            mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_scale, state_qmax, state_scale_min,
            state_slots, out_slots, verify_cu, norm_weight, token_counters, num_key_heads, head_dim, scale,
            recurrence_eps, norm_eps, at::kFloat8_e4m3fn, programmatic, fused_conv);
    }
    return launch_gated_norm_token_quant<kPerPosition, nano_activation_quant::Int8Policy, kFusedConv>(
        mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state, state_scale, state_qmax, state_scale_min,
        state_slots, out_slots, verify_cu, norm_weight, token_counters, num_key_heads, head_dim, scale, recurrence_eps,
        norm_eps, at::kChar, programmatic, fused_conv);
}

}  // namespace

/// \brief 生产 decode core + Gated RMSNorm + per-token 激活量化，直接产出 out_proj 的 W8A8 输入。
/// \param mixed_qkv / ba / output_gate / A_log / dt_bias / recurrent_state / state_scale / state_qmax /
///        state_scale_min / state_slots / norm_weight / scale / recurrence_eps / norm_eps / programmatic
///        同 gdn_decode_core_gated_norm_packed_cuda。
/// \param token_counters [>= B] int32 contiguous，初值全 0；每个 token 的最后一个 CTA 用完后复位为 0，
///        可跨层、跨步复用。同一 buffer 不得被并发执行的两个 launch 共用。
/// \param fp8 true：FP8 E4M3 payload（Fp8Policy）；false：对称 INT8 payload（Int8Policy）。
/// \param conv_state / conv_weight 同 gdn_decode_core_gated_norm_packed_cuda（可选融合 conv，sm_90+）。
/// \return {payload [B, HV*V], scale [B] FP32}，与「gdn_decode_core_gated_norm_packed 的输出展平后交给
///         standalone quant_per_token / fp8_quant_per_token」逐位相同。
///
/// 当前 stream 上异步执行，无 host 同步，可被 CUDA graph 捕获。HV > 256 显式报错。
std::vector<at::Tensor> gdn_decode_core_gated_norm_quant_packed_cuda(
    const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &output_gate, const at::Tensor &A_log,
    const at::Tensor &dt_bias, const at::Tensor &recurrent_state, const c10::optional<at::Tensor> &state_scale,
    double state_qmax, double state_scale_min, const at::Tensor &state_slots, const at::Tensor &norm_weight,
    const at::Tensor &token_counters, int64_t num_key_heads, int64_t head_dim, double scale, double recurrence_eps,
    double norm_eps, bool fp8, const c10::optional<at::Tensor> &conv_state,
    const c10::optional<at::Tensor> &conv_weight, bool programmatic) {
    TORCH_CHECK(conv_state.has_value() == conv_weight.has_value(), "conv_state 与 conv_weight 必须同时给出或同时省略");
    if (conv_state.has_value()) {
        return dispatch_token_quant<false, true>(fp8, mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state,
                                                 state_scale, state_qmax, state_scale_min, state_slots, nullptr,
                                                 nullptr, norm_weight, token_counters, num_key_heads, head_dim, scale,
                                                 recurrence_eps, norm_eps, programmatic,
                                                 FusedConvInputs{&*conv_state, &*conv_weight});
    }
    return dispatch_token_quant<false, false>(fp8, mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state,
                                              state_scale, state_qmax, state_scale_min, state_slots, nullptr, nullptr,
                                              norm_weight, token_counters, num_key_heads, head_dim, scale,
                                              recurrence_eps, norm_eps, programmatic, {});
}

/// \brief 投机验证逐位置变体的融合量化入口：参数同 gdn_decode_core_gated_norm_multi_packed_cuda，另加
///        token_counters（[>= N]）与 fp8；返回 {payload [N, HV*V], scale [N]}。
std::vector<at::Tensor> gdn_decode_core_gated_norm_quant_multi_packed_cuda(
    const at::Tensor &mixed_qkv, const at::Tensor &ba, const at::Tensor &output_gate, const at::Tensor &A_log,
    const at::Tensor &dt_bias, const at::Tensor &recurrent_state, const c10::optional<at::Tensor> &state_scale,
    double state_qmax, double state_scale_min, const at::Tensor &state_slots, const at::Tensor &out_slots,
    const at::Tensor &verify_cu, const at::Tensor &norm_weight, const at::Tensor &token_counters,
    int64_t num_key_heads, int64_t head_dim, double scale, double recurrence_eps, double norm_eps, bool fp8,
    bool programmatic) {
    return dispatch_token_quant<true, false>(fp8, mixed_qkv, ba, output_gate, A_log, dt_bias, recurrent_state,
                                             state_scale, state_qmax, state_scale_min, state_slots, &out_slots,
                                             &verify_cu, norm_weight, token_counters, num_key_heads, head_dim, scale,
                                             recurrence_eps, norm_eps, programmatic, {});
}

/// \brief 融合 per-token 量化变体（INT8 state、FP8 payload）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_fp8_quant_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Int8, false,
                                  nano_activation_quant::Fp8Policy>();
}

/// \brief 融合 conv + INT8 state + FP8 payload 的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_int8_fp8_quant_fused_conv_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Int8, false,
                                  nano_activation_quant::Fp8Policy, true>();
}

/// \brief 融合 per-token 量化变体（FP8 state、FP8 payload）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_fp8_fp8_quant_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Fp8, false,
                                  nano_activation_quant::Fp8Policy>();
}

/// \brief sm_120 生产组合（融合 conv + FP8 state + FP8 payload）的资源属性，口径同上。
std::map<std::string, int64_t> gdn_decode_core_gated_norm_fp8_fp8_quant_fused_conv_kernel_attributes() {
    return decode_core_attributes<GdnEpilogue::GatedNorm, StateFormat::Fp8, false,
                                  nano_activation_quant::Fp8Policy, true>();
}

}  // namespace nano_gdn
