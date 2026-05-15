#!/usr/bin/env bash
# 预编译 operators.kv_cache 的手写 CUDA extension。
#
# 存在的理由同 operators/gemm/cuda/build.sh：把首次 JIT 编译挪出计时窗口。
#
# host compiler：nvcc 12.8 解析不了 GCC 15/16 的 libstdc++ 头文件，系统默认 gcc
# 较新时会报几十条 `error: type name is not allowed`。
set -euo pipefail

if [ -z "${CXX:-}" ]; then
    for cc in g++-14 g++-13 g++-12 g++; do
        if command -v "$cc" >/dev/null 2>&1; then
            export CXX="$cc"
            export CC="${cc/g++/gcc}"
            break
        fi
    done
fi
echo "host compiler: ${CXX:-<default>}"

cd "$(dirname "$0")/../../.."
exec uv run python -c "
from operators.kv_cache.cuda import load_extension
load_extension(verbose=True)
print('operators.kv_cache.cuda extension ready')
"
