#!/usr/bin/env bash
# 预编译 operators.gemm.int8 的 CUTLASS extension。
#
# 存在的理由同 operators/gemm/int8/cuda/build.sh：把首次 JIT 编译（CUTLASS 模板展开比
# 手写 kernel 慢得多）挪出 benchmark 的计时窗口。correctness 入口不需要先跑这个。
#
# 需要先初始化 submodule：
#   git submodule update --init third_party/cutlass
#
# host compiler 的坑同 cuda/build.sh：nvcc 12.8 解析不了 GCC 15/16 的 libstdc++。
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

cd "$(dirname "$0")/../../../.."
exec uv run python -c "
from operators.gemm.int8.cutlass import load_extension
load_extension(verbose=True)
print('operators.gemm.int8.cutlass extension ready')
"
