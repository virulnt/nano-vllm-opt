#pragma once

#include <c10/cuda/CUDAException.h>

#include "dispatch.h"
#include "flash.h"
#include "flash_dtype_entry.h"
#include "prefill.cuh"
#include "static_switch.h"
#include "traits.h"

namespace mfa {

template <typename KernelTraits>
static void run_mha_prefill(const ForwardParams &params, cudaStream_t stream) {
    dim3 block = dim3(KernelTraits::kNThreads);

    const int m_blocks = cute::ceil_div(params.seqlen_q, KernelTraits::kBlockM);
    dim3 grid = dim3(m_blocks, params.heads, params.batch);

    auto kernel = flash_attention_fwd_kernel<KernelTraits>;

    using Element = typename KernelTraits::Element;
    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kHeadDim = KernelTraits::kHeadDim;
    constexpr int kBlockM = KernelTraits::kBlockM;

    // Q tile 一块 + K/V double buffer 两块。
    constexpr int smem_size = (kBlockM + 2 * kBlockN) * kHeadDim * sizeof(Element);
    if constexpr (smem_size > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }

    kernel<<<grid, block, smem_size, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename Element>
void run_prefill_dtype(const ForwardParams &params, cudaStream_t stream) {
    MFA_HEAD_DIM_SWITCH(params.head_dim, [&] {
        BOOL_SWITCH(params.cu_seqlens_k != nullptr, IsVarlen, [&] {
            // paged KV 只在 varlen 路径下被 prefill kernel 读取（prefill.cuh 的
            // get_{k,v}_gmem_ptr 把 block_table 分支放在 is_varlen 内），因此非 varlen
            // 不需要额外的 kBlockN 特化。
            if constexpr (IsVarlen) {
                if (params.block_table != nullptr) {
                    PAGED_BLOCK_N_SWITCH(paged_block_n(params.page_block_size), kBlockN, [&] {
                        run_mha_prefill<ForwardKernelTraits<Element, kHeadDim, 64, kBlockN, 4, true>>(params, stream);
                    });
                    return;
                }
            }
            run_mha_prefill<ForwardKernelTraits<Element, kHeadDim, 64, 64, 4, IsVarlen>>(params, stream);
        });
    });
}

}  // namespace mfa
