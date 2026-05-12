#include "mfa/flash_decode_inl.h"

namespace mfa {
template void run_decode_dtype<cutlass::bfloat16_t>(const ForwardParams&, cudaStream_t);
} // namespace mfa
