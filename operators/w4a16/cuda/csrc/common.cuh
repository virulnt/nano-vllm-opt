#pragma once

#include <cuda_runtime.h>

namespace nano_w4a16 {

#define NANO_W4A16_CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

}  // namespace nano_w4a16
