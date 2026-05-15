#!/usr/bin/env bash
# 显式预编译 operators.mini_flash_attention 的 CUDA extension。
#
# 为什么需要它：extension 是懒加载的，第一次调用会当场触发 nvcc（CuTe 模板编译数分钟）。
# benchmark 若不预编译，首次计时会把编译算进去。correctness 测试可以直接懒加载，
# benchmark 前请先跑这个脚本。
#
# 用法：
#   CUTLASS_DIR=/path/to/cutlass ./operators/mini_flash_attention/cuda/build.sh
# 或先把 CUTLASS clone 到仓库的 third_party/cutlass。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
fi

exec "$PYTHON_BIN" -c "
from operators.mini_flash_attention.cuda import load_extension
load_extension(verbose=True)
print('operators.mini_flash_attention.cuda extension ready')
"
