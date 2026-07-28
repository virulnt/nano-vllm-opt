#pragma once

#include <c10/cuda/CUDAException.h>

#include "decode.cuh"
#include "dispatch.h"
#include "flash.h"
#include "flash_dtype_entry.h"
#include "static_switch.h"
#include "traits.h"

namespace mfa {

template <typename KernelTraits, bool Split>
static void run_mha_decode(const ForwardParams &params, cudaStream_t stream) {
    dim3 block = dim3(KernelTraits::kNThreads);
    dim3 grid;
    if constexpr (Split) {
        grid = dim3(params.num_splits, params.heads, params.batch);
    } else {
        grid = dim3(params.heads, params.batch);
    }

    auto kernel = flash_attention_fwd_split_kv_kernel<KernelTraits, Split>;

    using Element = typename KernelTraits::Element;
    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kHeadDim = KernelTraits::kHeadDim;

    int smem_size = kHeadDim * sizeof(Element);             // Q（decode 只有一行）
    smem_size += kBlockN * kHeadDim * 2 * sizeof(Element);  // K/V tile

    if (smem_size > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }

    kernel<<<grid, block, smem_size, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if constexpr (Split) {
        dim3 grid_combine(params.batch, params.heads);
        // 每个 split 的 O 累加器 + softmax 累加器。
        smem_size = kHeadDim * params.num_splits * sizeof(float) + params.num_splits * sizeof(float);
        flash_attention_fwd_split_kv_combine_kernel<KernelTraits>
            <<<grid_combine, KernelTraits::kNThreads, smem_size, stream>>>(params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <typename Element>
void run_decode_dtype(const ForwardParams &params, cudaStream_t stream) {
    MFA_HEAD_DIM_SWITCH(params.head_dim, [&] {
        BOOL_SWITCH(params.num_splits > 1, Split, [&] {
            // decode.cuh 无条件读 block_table，所以 paged 与 dense 都要在这里定 tile 宽度。
            if (params.block_table != nullptr) {
                PAGED_BLOCK_N_SWITCH(paged_block_n(params.page_block_size), kBlockN, [&] {
                    run_mha_decode<ForwardKernelTraits<Element, kHeadDim, 64, kBlockN, 4>, Split>(params, stream);
                });
                return;
            }
            run_mha_decode<ForwardKernelTraits<Element, kHeadDim, 64, 64, 4>, Split>(params, stream);
        });
    });
}

}  // namespace mfa
