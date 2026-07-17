// 本地 CuTe prefill 模板的 BF16 显式实例化。
// 本文件不含绑定或分派策略：kernel.cu 拥有 extension 接口，量化 paged prefill 在专属翻译单元
// 实现，不能经由此路径路由。
#include "flash_prefill_inl.h"

namespace mfa {
template void run_prefill_dtype<cutlass::bfloat16_t>(const ForwardParams &, cudaStream_t);
}  // namespace mfa
