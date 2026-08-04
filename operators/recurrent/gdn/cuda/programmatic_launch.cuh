#pragma once

// GDN decode 链上的 Programmatic Dependent Launch（PDL，sm_90+）。
//
//   in_proj_ba GEMM ──PDL──> causal_conv_update_packed ──PDL──> gdn_decode_core
//
// 以 cudaLaunchAttributeProgrammaticStreamSerialization 发射的 kernel 可以在流内前一个 kernel 尚未结束时
// 被调度：它的 CTA 先做与前驱无关的工作（slot 读取、状态行 L2 预取），再在 griddepcontrol.wait 处等前驱
// 整个 grid 完成且写入可见。前驱执行 griddepcontrol.launch_dependents 后，依赖者即可开始 launch。
//
// PDL 由调用点显式 opt-in（各入口的 programmatic 参数，默认关闭）。打开它的调用方保证：
//   - 流内前驱 kernel 不写本 kernel 在 wait 之前读取的任何数据；
//   - state_slots / out_slots / verify_cu 在 forward 开始前已写好（引擎由 H2D 拷贝写入 metadata 缓冲）。
// kernel 侧不变式：
//   - causal_conv_update_packed(_multi)：wait 之前只读 conv 权重；wait 之后才 launch_dependents，于是
//     decode core 开始执行时 conv 的前驱已完成，core 在 wait 之前读 slot 不会与之竞争；
//   - gdn_decode_core：wait 之前只读 slot / verify_cu，并对递归状态发 L2 预取（缓存提示，不读入寄存器）；
//     mixed_qkv、ba、z 与 conv / recurrent state 的读写全部排在 wait 之后。
// 未以 PDL 发射时 wait 立即返回、launch_dependents 无效果，数值与普通 launch 逐位相同。
//
// CUDA graph：stream capture 把该属性记成 programmatic 依赖边（CUDA 12.3+），可直接被 torch.cuda.graph 捕获。
// cc < 9.0 的设备没有 PDL，launch 侧不设该属性（只是调度差异，不改变执行路径或数值）。

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <atomic>
#include <utility>

namespace nano_gdn {
namespace programmatic_launch {

// 进程级总开关，默认开启；只供 A/B 对拍与性能对照。调用点的 programmatic 参数与它同时为真才生效。
inline std::atomic<bool> g_enabled{true};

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

/// \brief 当前设备是否允许 PDL：总开关打开、cc >= 9.0 且编译期 CUDA runtime >= 12.3。
inline bool active() {
#if CUDART_VERSION >= 12030
    return g_enabled.load(std::memory_order_relaxed) && at::cuda::getCurrentDeviceProperties()->major >= 9;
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
