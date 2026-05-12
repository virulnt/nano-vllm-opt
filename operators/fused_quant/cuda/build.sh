#!/usr/bin/env bash
# 显式预编译 operators.fused_quant 的 CUDA extension。
#
# extension 是懒加载的：不预编译的话，第一次调用会当场触发 nvcc。correctness 测试可以
# 直接懒加载，benchmark 前请先跑这个脚本，否则首次计时会把编译算进去。
#
# 用法： ./operators/fused_quant/cuda/build.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
fi

exec "$PYTHON_BIN" -c "
from operators.fused_quant.cuda import load_extension
load_extension(verbose=True)
print('operators.fused_quant.cuda extension ready')
"
