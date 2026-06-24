#include "mfa/flash_prefill_inl.h"

namespace mfa {
template void run_prefill_dtype<cutlass::half_t>(const ForwardParams&, cudaStream_t);
} // namespace mfa
