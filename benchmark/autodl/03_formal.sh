#!/usr/bin/env bash
# 在 AutoDL 上运行：正式批次。只读冻结配置 benchmark/readme-27b-frozen.json（由用户按 02 report
# 的建议值手工填写，TBD 全部替换、calibration_note 写明 GPU UUID 与选择理由）。
#
# 前置条件：sm_120 算子适配线程验证通过、01 冒烟通过、02 标定结果已确认并冻结。
# 中断后原样重跑即续跑：普通格按 --resume 跳过，表 3 固定抢占组会整组重跑。
# 冻结配置改动后不能向同一输出目录追加（指纹不同，汇总会拒绝）；换 RUNDIR。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"
detach 03-formal "$0" "$@"
remote_env

[[ -f $FROZEN ]] || { echo "缺冻结配置 $FROZEN；先按 02 report 手工填写" >&2; exit 1; }
if [[ -e $RUNDIR/pilot-config.json ]]; then
    cmp -s "$FROZEN" "$RUNDIR/pilot-config.json" || {
        echo "$RUNDIR 里是另一份冻结配置的结果；换 RUNDIR，不能混跑" >&2
        exit 1
    }
    resume=(--resume)
else
    resume=()
fi
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader | tee -a "$LOGDIR/03-formal-gpu.txt"
py -m benchmark.experiments pilot --config "$FROZEN" --out "$RUNDIR" "${resume[@]}"
