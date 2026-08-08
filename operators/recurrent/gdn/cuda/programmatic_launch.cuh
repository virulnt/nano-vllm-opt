#pragma once

// GDN decode 链上的 Programmatic Dependent Launch（PDL，sm_90+）。
//
//   in_proj_ba GEMM --PDL--> packed conv --PDL--> decode core
//                              |                    |
//                         读 conv 权重         读 slot、预取状态
//                              |                    |
//                         wait(GEMM)            wait(conv)
//                              |                    |
//                         放行 core             读取激活并计算
//                              |
//                         conv + SiLU
//
// launch_dependents 只允许后继启动；wait 才保证前驱完成且写入可见。
// 调用方通过 programmatic=True 开启，须保证 wait 前读取的数据不被前驱修改，
// 并在 forward 前写好 state_slots / out_slots / verify_cu。
// core 的激活与状态读写均在 wait 后；wait 前的状态预取只是缓存提示。
//
// 需要 sm_90+ 和 CUDA 12.3+；stream capture 会记录 PDL 依赖。
// 未启用或设备不支持时按普通 launch 排序，wait / launch_dependents 不改变结果。

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <utility>

namespace nano_gdn {
namespace programmatic_launch {

/// \brief 等待流内前驱 grid 完成且其写入对本 grid 可见；未以 PDL 发射时立即返回。
__device__ __forceinline__ void wait_for_prerequisite_grids() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

/// \brief 允许以 PDL 发射的后继 grid 开始 launch；不影响后继 wait 的完成语义。
__device__ __forceinline__ void allow_dependent_grids() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

/// \brief 当前设备是否允许 PDL：cc >= 9.0 且编译期 CUDA runtime >= 12.3。
inline bool active() {
#if CUDART_VERSION >= 12030
    return at::cuda::getCurrentDeviceProperties()->major >= 9;
#else
    return false;
#endif
}

/// \brief 在 stream 上发射 kernel；programmatic 且 active() 时附带 programmatic stream serialization 属性，
/// cluster_x > 1 时按 (cluster_x, 1, 1) 组成 thread block cluster（sm_90+，调用方先校验设备能力）。
template <typename... Params, typename... Args>
void launch(void (*kernel)(Params...), dim3 grid, dim3 block, cudaStream_t stream, bool programmatic,
            unsigned int cluster_x, Args &&...args) {
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attributes[2]{};
    unsigned int count = 0;
    if (programmatic && active()) {
        attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    if (cluster_x > 1) {
        attributes[count].id = cudaLaunchAttributeClusterDimension;
        attributes[count].val.clusterDim.x = cluster_x;
        attributes[count].val.clusterDim.y = 1;
        attributes[count].val.clusterDim.z = 1;
        ++count;
    }
    config.attrs = attributes;
    config.numAttrs = count;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...));
}

}  // namespace programmatic_launch
}  // namespace nano_gdn
