#!/usr/bin/env bash
# 在 AutoDL 上运行（开卡后）：环境门禁 + sm_120 冒烟。不跑任何 GPU pytest。
#
# 前置条件：sm_120 算子适配线程验证通过；本脚本全部通过后才能进入 02 标定。
# 步骤：
#   1. nvidia-smi 身份（GPU UUID、驱动、时钟、PCIe）、compute capability=12.0、pinned H2D/D2H 带宽、
#      ulimit -l、flash-attn 在 sm_120 上的 BF16 varlen prefill + paged decode 对拍、模型/trace/语料身份；
#   2. 10 个 CUDA extension 在本机 JIT 编译；
#   3. BF16 与 FP8 生产路径各一次短 greedy 生成（各自独立进程）。
# 输出异常时优先排查 operators/attention/cuda/prefill.cuh 的 STSM 分支（sm_120 首次执行）。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"
detach 01-env-check "$0" "$@"
remote_env

OUT=$CALDIR/env
mkdir -p "$OUT"
nvidia-smi -q > "$OUT/nvidia-smi-q.txt"
echo "== 1/4 环境门禁"
py -m benchmark.autodl.env_check --config "$TEMPLATE" --out "$OUT/env_check.json"
echo "== 2/4 JIT 编译"
py -m benchmark.autodl.smoke --config "$TEMPLATE" --stage jit --out "$OUT/smoke-jit.json"
echo "== 3/4 BF16 短生成"
py -m benchmark.autodl.smoke --config "$TEMPLATE" --stage bf16 --out "$OUT/smoke-bf16.json"
echo "== 4/4 FP8 短生成"
py -m benchmark.autodl.smoke --config "$TEMPLATE" --stage fp8 --out "$OUT/smoke-fp8.json"
echo "环境检查与冒烟全部通过；结果在 $OUT。GPU UUID 记入 metadata.calibration_note。"
