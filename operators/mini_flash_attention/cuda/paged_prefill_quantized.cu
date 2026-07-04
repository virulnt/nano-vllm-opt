// INT8/FP8 scale-only paged prefill 的原生 CUDA 实现，独立于上游 CuTe prefill 模板与 decode 路径。
// grid=(total_q,q_head)，一个 CTA 算一整行输出：4 个 warp 交错扫描 token，warp 内 lane 分摊
// head_dim 并用 XOR-shuffle 归约 QK，最后按 LSE 合并四路 online softmax（与 decode kernel 同一映射）。
// prefill 在 QK/PV 累加前逐元素反量化，不复用 decode 的 scale folding；非法 device metadata 在解引用前拒绝。

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp8.h>
#include <torch/types.h>

namespace mfa_prefill_quant {
namespace {

constexpr int kThreadsPerWarp = 32;
constexpr int kNumWarps = 4;
constexpr int kThreads = kThreadsPerWarp * kNumWarps;  // 128
// 每 lane 的累加寄存器上限，决定支持的最大 head_dim；超出的形状在入口显式报错。
constexpr int kMaxElemsPerLane = 16;
constexpr int kMaxHeadDim = kMaxElemsPerLane * kThreadsPerWarp;  // 512

// metadata 常驻 CUDA, 可在 CUDA graph 下重放. 非法 prefix sum 或 page ID 在越界
// 解引用前 trap, 不通过 host readback 校验而引入同步.
__device__ __forceinline__ void require_valid_metadata(bool condition) {
    if (!condition) asm volatile("trap;");
}

struct Shape {
    int total_q;
    int num_seqs;
    int q_heads;
    int kv_heads;
    int head_dim;
    int block_size;
    int num_blocks;
    int max_blocks;
};

Shape check_inputs(const char *op_name, const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc,
                   const at::Tensor &ks, const at::Tensor &vs, const at::Tensor &table, const at::Tensor &cuq,
                   const at::Tensor &cuk) {
    TORCH_CHECK(q.is_cuda() && kc.is_cuda() && vc.is_cuda() && ks.is_cuda() && vs.is_cuda() && table.is_cuda() &&
                    cuq.is_cuda() && cuk.is_cuda(),
                op_name, " requires CUDA tensors");
    TORCH_CHECK(q.device() == kc.device() && q.device() == vc.device() && q.device() == ks.device() &&
                    q.device() == vs.device() && q.device() == table.device() && q.device() == cuq.device() &&
                    q.device() == cuk.device(),
                op_name, " requires one CUDA device");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16, op_name, ": q must be fp16/bf16");
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 && q.stride(-1) == 1, op_name,
                ": q must be nonempty [total_q,q_heads,head_dim] with contiguous last dimension");
    TORCH_CHECK((kc.scalar_type() == at::kChar || kc.scalar_type() == c10::ScalarType::Float8_e4m3fn) &&
                    vc.scalar_type() == kc.scalar_type() && kc.sizes() == vc.sizes() && kc.dim() == 4 &&
                    kc.size(0) > 0 && kc.size(1) > 0 && kc.size(2) > 0 && kc.size(3) > 0 && kc.is_contiguous() &&
                    vc.is_contiguous(),
                op_name, ": K/V must be nonempty matching contiguous int8 or E4M3FN [blocks,block,kv_heads,head_dim]");
    TORCH_CHECK(q.size(2) == kc.size(3) && q.size(1) % kc.size(2) == 0, op_name, ": q/KV head shape is invalid");
    TORCH_CHECK(q.size(2) <= kMaxHeadDim, op_name, ": head_dim must be <= ", kMaxHeadDim, ", got ", q.size(2));
    TORCH_CHECK(ks.scalar_type() == at::kFloat && vs.scalar_type() == at::kFloat &&
                    ks.sizes() == kc.sizes().slice(0, 3) && vs.sizes() == kc.sizes().slice(0, 3) &&
                    ks.is_contiguous() && vs.is_contiguous(),
                op_name, ": scales must be contiguous float32 payload.shape[:-1]");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.size(1) > 0 && table.stride(1) == 1,
                op_name, ": block_table must be nonempty row-contiguous int32 [batch,max_blocks]");
    TORCH_CHECK(cuq.scalar_type() == at::kInt && cuk.scalar_type() == at::kInt && cuq.dim() == 1 && cuk.dim() == 1 &&
                    cuq.is_contiguous() && cuk.is_contiguous() && cuq.numel() == cuk.numel() && cuq.numel() >= 1 &&
                    table.size(0) == cuq.numel() - 1,
                op_name, ": cu_seqlens_q/k must be contiguous int32 [batch+1] matching block_table");
    return {static_cast<int>(q.size(0)),  static_cast<int>(cuq.numel() - 1), static_cast<int>(q.size(1)),
            static_cast<int>(kc.size(2)), static_cast<int>(q.size(2)),       static_cast<int>(kc.size(1)),
            static_cast<int>(kc.size(0)), static_cast<int>(table.size(1))};
}

// 一个 CTA 算一行 (query, q_head) 的输出。4 个 warp 交错扫描可见 token，warp 内 32 个 lane
// 各自持有 head_dim 的一段并用 XOR-shuffle 归约 QK，四路 online softmax 状态最后按 LSE 合并。
// 这取代了「每线程一个输出维度」的映射——那种映射让同一 CTA 的 128 个线程各自重算整条
// QK 点积，K 的读取被放大 head_dim 倍。
// 与 decode 的 scale-folding 不同，这里保持 prefill 的逐元素反量化口径：K/V 的 payload 先乘
// scale 再进入 FP32 累加，只有 warp 内归约顺序由顺序累加变为树形。
template <typename scalar_t, typename payload_t, int kElemsPerLane>
__global__ void paged_prefill_quantized_kernel(const scalar_t *__restrict__ q, const payload_t *__restrict__ kc,
                                               const payload_t *__restrict__ vc, const float *__restrict__ ks,
                                               const float *__restrict__ vs, scalar_t *__restrict__ out,
                                               const int32_t *__restrict__ table, const int32_t *__restrict__ cuq,
                                               const int32_t *__restrict__ cuk, int64_t qts, int64_t qhs, int64_t kbs,
                                               int64_t kts, int64_t khs, int64_t vbs, int64_t vts, int64_t vhs,
                                               int64_t ksbs, int64_t ksts, int64_t kshs, int64_t vsbs, int64_t vsts,
                                               int64_t vshs, int64_t ots, int64_t ohs, int64_t table_bs, int total_q,
                                               int num_seqs, int q_heads, int kv_heads, int head_dim, int block_size,
                                               int num_blocks, int max_blocks, float softmax_scale) {
    // 阶段 1: 定位本 CTA 的输出行与 lane 负责的 head_dim 分段。
    // lane 取连续的 kElemsPerLane 个维度, 使一个 warp 的 K/V 读取覆盖连续
    // head_dim * sizeof(payload_t) 字节; head_dim 不被 32 整除时尾部 lane 空转。
    const int q_index = blockIdx.x;
    const int q_head = blockIdx.y;
    const int warp_id = static_cast<int>(threadIdx.x) / kThreadsPerWarp;
    const int lane_id = static_cast<int>(threadIdx.x) % kThreadsPerWarp;

    // cu_seqlens 常驻设备. 有界扫描避免 host 同步, 支持任意 continuous-batch 序列数.
    require_valid_metadata(cuq[0] == 0 && cuk[0] == 0 && cuq[num_seqs] == total_q);
    // 阶段 2: 直接解析 CUDA 上的 prefix sum, 不做 host readback.
    int sequence = 0;
    while (sequence + 1 < num_seqs && q_index >= cuq[sequence + 1])
        ++sequence;
    const int q_start = cuq[sequence];
    const int q_end = cuq[sequence + 1];
    const int q_len = q_end - q_start;
    const int k_start = cuk[sequence];
    const int k_end = cuk[sequence + 1];
    const int k_len = k_end - k_start;
    require_valid_metadata(q_start >= 0 && q_len > 0 && q_index >= q_start && q_index < q_end);
    require_valid_metadata(k_start >= 0 && k_len >= q_len);
    const int q_position = q_index - q_start;
    const int visible_k = k_len - q_len + q_position + 1;  // right-aligned causal mask

    scalar_t *out_row = out + int64_t(q_index) * ots + int64_t(q_head) * ohs;
    if (visible_k <= 0) {
        // 整个 CTA 同时命中该分支（只依赖 blockIdx），提前返回不会漏掉后面的 __syncthreads。
        if (warp_id == 0) {
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                const int d = lane_id * kElemsPerLane + i;
                if (d < head_dim) out_row[d] = static_cast<scalar_t>(0.f);
            }
        }
        return;
    }

    const int kv_head = q_head * kv_heads / q_heads;
    const scalar_t *q_row = q + int64_t(q_index) * qts + int64_t(q_head) * qhs;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane_id * kElemsPerLane + i;
        q_reg[i] = d < head_dim ? static_cast<float>(q_row[d]) : 0.f;
    }

    const int32_t *table_row = table + int64_t(sequence) * table_bs;
    float m = -1e38f;
    float l = 0.f;
    float acc[kElemsPerLane];
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i)
        acc[i] = 0.f;

    // 阶段 3: 每个 warp 扫描 token 的一个交错子集, 各自维护一组 online-softmax 状态。
    for (int token = warp_id; token < visible_k; token += kNumWarps) {
        const int pos = token % block_size;
        const int logical_block = token / block_size;
        require_valid_metadata(logical_block >= 0 && logical_block < max_blocks);
        const int64_t physical_block = table_row[logical_block];
        require_valid_metadata(physical_block >= 0 && physical_block < num_blocks);
        const int64_t k_base = physical_block * kbs + int64_t(pos) * kts + int64_t(kv_head) * khs;
        const float k_scale = ks[physical_block * ksbs + int64_t(pos) * ksts + int64_t(kv_head) * kshs];
        float partial = 0.f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane_id * kElemsPerLane + i;
            if (d < head_dim) partial += q_reg[i] * (k_scale * static_cast<float>(kc[k_base + d]));
        }
        // warp 内 XOR-shuffle 归约: 5 步覆盖 32 个 lane, 归约后全部 lane 持有同一个点积。
#pragma unroll
        for (int offset = kThreadsPerWarp / 2; offset > 0; offset >>= 1)
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);

        const float score = partial * softmax_scale;
        const float next_m = fmaxf(m, score);
        const float correction = __expf(m - next_m);
        const float p = __expf(score - next_m);
        const int64_t v_base = physical_block * vbs + int64_t(pos) * vts + int64_t(kv_head) * vhs;
        const float v_scale = vs[physical_block * vsbs + int64_t(pos) * vsts + int64_t(kv_head) * vshs];
        // V 也在加权 PV 前反量化, 不像 decode 那样把 scale 折叠进 p.
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane_id * kElemsPerLane + i;
            if (d < head_dim) acc[i] = acc[i] * correction + p * (v_scale * static_cast<float>(vc[v_base + d]));
        }
        l = l * correction + p;
        m = next_m;
    }

    // 阶段 4: 四路 LSE 合并。smem 布局 [m(kNumWarps)][l(kNumWarps)][acc(kNumWarps * head_dim)],
    // 大小由 host 侧按 head_dim 给出。
    extern __shared__ float smem[];
    float *smem_m = smem;
    float *smem_l = smem + kNumWarps;
    float *smem_acc = smem + 2 * kNumWarps;

    if (lane_id == 0) {
        smem_m[warp_id] = m;
        smem_l[warp_id] = l;
    }
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane_id * kElemsPerLane + i;
        if (d < head_dim) smem_acc[warp_id * head_dim + d] = acc[i];
    }
    // 保护 warp 0 对其余三个 warp 私有 (m, l, acc) 的可见性。
    __syncthreads();

    if (warp_id == 0) {
        float final_m = -1e38f;
#pragma unroll
        for (int w = 0; w < kNumWarps; ++w)
            final_m = fmaxf(final_m, smem_m[w]);

        float final_l = 0.f;
        float final_acc[kElemsPerLane];
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i)
            final_acc[i] = 0.f;

#pragma unroll
        for (int w = 0; w < kNumWarps; ++w) {
            // visible_k < kNumWarps 时空 warp 的 m 仍是 -1e38, r 下溢为 0, 不污染合并结果。
            const float r = __expf(smem_m[w] - final_m);
            final_l += smem_l[w] * r;
#pragma unroll
            for (int i = 0; i < kElemsPerLane; ++i) {
                const int d = lane_id * kElemsPerLane + i;
                if (d < head_dim) final_acc[i] += smem_acc[w * head_dim + d] * r;
            }
        }

        // 保护分母, 保持空行输出为零.
        const float safe_l = final_l > 0.f ? final_l : 1.f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            const int d = lane_id * kElemsPerLane + i;
            if (d < head_dim) out_row[d] = static_cast<scalar_t>(final_acc[i] / safe_l);
        }
    }
}

template <typename scalar_t, typename payload_t, int kElemsPerLane>
void launch_tiled(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc, const at::Tensor &ks,
                  const at::Tensor &vs, const at::Tensor &table, const at::Tensor &cuq, const at::Tensor &cuk,
                  at::Tensor &out, const Shape &shape, float scale) {
    const dim3 grid(shape.total_q, shape.q_heads);
    const size_t smem_bytes = sizeof(float) * (2 * kNumWarps + size_t(kNumWarps) * shape.head_dim);
    paged_prefill_quantized_kernel<scalar_t, payload_t, kElemsPerLane>
        <<<grid, kThreads, smem_bytes, at::cuda::getCurrentCUDAStream()>>>(
            q.data_ptr<scalar_t>(), reinterpret_cast<const payload_t *>(kc.data_ptr()),
            reinterpret_cast<const payload_t *>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(),
            out.data_ptr<scalar_t>(), table.data_ptr<int32_t>(), cuq.data_ptr<int32_t>(), cuk.data_ptr<int32_t>(),
            q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
            vc.stride(2), ks.stride(0), ks.stride(1), ks.stride(2), vs.stride(0), vs.stride(1), vs.stride(2),
            out.stride(0), out.stride(1), table.stride(0), shape.total_q, shape.num_seqs, shape.q_heads,
            shape.kv_heads, shape.head_dim, shape.block_size, shape.num_blocks, shape.max_blocks, scale);
}

template <typename scalar_t, typename payload_t>
void launch(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc, const at::Tensor &ks, const at::Tensor &vs,
            const at::Tensor &table, const at::Tensor &cuq, const at::Tensor &cuk, at::Tensor &out, const Shape &shape,
            float scale) {
    // 每 lane 的累加寄存器数在编译期固定, 按 head_dim 选最小够用的一档;
    // 上界由 check_inputs 保证, 这里的 TORCH_CHECK 只是不可达的兜底。
    const int per_lane = (shape.head_dim + kThreadsPerWarp - 1) / kThreadsPerWarp;
    if (per_lane <= 1) {
        launch_tiled<scalar_t, payload_t, 1>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    } else if (per_lane <= 2) {
        launch_tiled<scalar_t, payload_t, 2>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    } else if (per_lane <= 4) {
        launch_tiled<scalar_t, payload_t, 4>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    } else if (per_lane <= 8) {
        launch_tiled<scalar_t, payload_t, 8>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    } else {
        TORCH_CHECK(per_lane <= kMaxElemsPerLane, "paged_prefill_quantized: head_dim exceeds ", kMaxHeadDim);
        launch_tiled<scalar_t, payload_t, kMaxElemsPerLane>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape, scale);
    }
}

}  // namespace

/// \brief 在当前 CUDA stream 上融合执行 scale-only INT8/FP8 paged prefill。
/// \param q CUDA FP16/BF16 [total_q,q_heads,head_dim]，最后一维连续。
/// \param kc/vc 形状一致且连续的 INT8 或 E4M3FN [blocks,block,kv_heads,head_dim] payload 页。
/// \param ks/vs 连续的 FP32 [blocks,block,kv_heads] scale 页，索引与 payload 一致。
/// \param table CUDA int32 [batch,max_blocks] 物理 block table；行可以有 stride。
/// \param cuq/cuk 连续的 CUDA int32 [batch+1] 新 query 与总 KV prefix sum；首元素必须为零，
///        cuq 的末元素必须为 total_q，且每个活跃行均须满足 0 < q_len <= k_len。
/// \param scale softmax scale；该入口既不同步，也不写入输入。
/// \returns 带有缓存前缀右对齐 causal mask 的 CUDA [total_q,q_heads,head_dim]，dtype 与 q 相同。
/// \throws device 上的 prefix sum 或物理 block ID 非法时异步报告 CUDA 错误。
at::Tensor paged_prefill_quantized_cuda(const at::Tensor &q, const at::Tensor &kc, const at::Tensor &vc,
                                        const at::Tensor &ks, const at::Tensor &vs, const at::Tensor &table,
                                        const at::Tensor &cuq, const at::Tensor &cuk, double scale) {
    const at::cuda::CUDAGuard guard(q.device());
    const auto shape = check_inputs("paged_prefill_quantized", q, kc, vc, ks, vs, table, cuq, cuk);
    auto out = at::empty_like(q);
    AT_DISPATCH_SWITCH(q.scalar_type(), "paged_prefill_quantized_cuda", AT_DISPATCH_CASE_REDUCED_FLOATING_TYPES([&] {
                           if (kc.scalar_type() == at::kChar) {
                               launch<scalar_t, int8_t>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape,
                                                        static_cast<float>(scale));
                           } else {
                               launch<scalar_t, __nv_fp8_e4m3>(q, kc, vc, ks, vs, table, cuq, cuk, out, shape,
                                                               static_cast<float>(scale));
                           }
                       }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace mfa_prefill_quant
