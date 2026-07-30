#!/usr/bin/env bash
# 在 AutoDL 或本地运行：从正式批次出表（纯 CPU，不加载模型）。
# 汇总有 blocker（缺格、失败格、容量不一致、配置快照被改）时不出表并以非零退出；
# 样本量提示只作提示保留，不删除。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"
if [[ -f $RROOT/env.sh ]]; then
    remote_env
else
    cd "$HERE/../.."
fi
py -m benchmark.experiments render --batch "${1:-$RUNDIR}"
