# shellcheck shell=bash
# AutoDL 27B 批次脚本的共享变量与脱离会话启动器；由各阶段脚本 source，不单独执行。
#
# 前置条件：sm_120 算子适配线程验证通过，且 01 冒烟通过后才能进入 02 标定。

RROOT=${RROOT:-/root/autodl-tmp}
RREPO=${RREPO:-$RROOT/nano-vllm-opt}
LOGDIR=${LOGDIR:-$RROOT/logs}
CALDIR=${CALDIR:-$RREPO/data/readme-27b-calib}
TEMPLATE=${TEMPLATE:-benchmark/readme-27b.json}
FROZEN=${FROZEN:-benchmark/readme-27b-frozen.json}
RUNDIR=${RUNDIR:-data/readme-27b-run}

# 小时级运行随 ssh 会话结束会被杀；首次调用把整个脚本以 setsid nohup 重新拉起，
# 日志带 EXIT 标记，调用方立即返回。NVO_DETACHED 防止二次脱离。
detach() {
    local name=$1
    shift
    if [[ -n ${NVO_DETACHED:-} ]]; then
        return 0
    fi
    mkdir -p "$LOGDIR"
    local log
    log="$LOGDIR/$name-$(date +%Y%m%d-%H%M%S).log"
    NVO_DETACHED=1 setsid nohup bash -c '"$@"; echo "EXIT=$?"' _ "$@" >"$log" 2>&1 </dev/null &
    echo "已脱离会话启动（pid $!），日志：$log"
    echo "跟踪：tail -f $log    完成标记：grep EXIT= $log"
    exit 0
}

# 远端统一入口：环境变量、仓库目录与 ninja（缺 ninja 时 JIT 首个用例假失败、其余静默加载旧 .so）。
remote_env() {
    # shellcheck disable=SC1091
    source "$RROOT/env.sh"
    cd "$RREPO"
}

# --no-sync：主环境已同步；让 uv 重新解析会去 GitHub 拉 flash-attn wheel，未开 network_turbo 时超时。
py() {
    uv run --no-sync --with ninja python "$@"
}
