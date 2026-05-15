#!/usr/bin/env bash
# 预编译 operators.gemm 的手写 CUDA extension。
#
# 存在的理由：把首次 JIT 编译挪出计时窗口。benchmark.py 的 time_op 假定调用方已完成
# 编译与 autotune（`operators/_harness.py` 的纪律），直接跑未编译的 extension 会把
# 几十秒的 nvcc 时间算进第一次迭代。correctness 入口不需要先跑这个。
#
# host compiler：nvcc 12.8 解析不了 GCC 15/16 的 libstdc++ 头文件，系统默认 gcc 较新时
# 会报几十条 `error: type name is not allowed`。torch 的 cpp_extension 走的是
# $CXX，所以这里探测一个 nvcc 能接受的 g++ 并导出。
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
from operators.gemm.cuda import load_extension
load_extension(verbose=True)
print('operators.gemm.cuda extension ready')
"
