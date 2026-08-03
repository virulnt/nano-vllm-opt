#!/usr/bin/env bash
# 在 AutoDL 上运行：目标卡标定。每个阶段单独调用、单独确认，不自动串联，也不回填冻结配置。
#
# 前置条件：sm_120 算子适配线程验证通过，且 01 冒烟通过。
#
# 用法（依次执行，前一阶段看完结果再跑下一阶段）：
#   02_calibrate.sh capacity [步预算候选...]    # 各性能表各臂自然 KV 容量；默认压力步预算 1024 2048
#   02_calibrate.sh stretch [拉伸...]           # 表 2 no_prefix 拉伸 pilot；默认 6 9，窗口 WINDOW_S=60
#   02_calibrate.sh pressure <步预算> <到达率...> # 压力档 pilot：recompute、水位关闭单臂（固定长度负载）
#   02_calibrate.sh servegen <S> <rate_scale...>  # ServeGen 基线 pilot：recompute 单臂、自然容量
#   02_calibrate.sh report                       # 汇总各 TBD 建议值（纯 CPU）
# 中断后原样重跑同一阶段即可：pilot 以 --resume 跳过已完成的格（表 3 固定抢占组除外，会重跑）。
# 环境变量：WINDOW_S、PROMPT_TOKENS、OUTPUT_TOKENS、WARMUP_S、MEASUREMENT_S 覆盖 pilot 参数；
# PRESSURE_SEQS（默认 "128 256"）是 ServeGen 压力档容量探针的 S 候选。
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"
stage=${1:?用法见脚本头部}
shift
if [[ $stage != report ]]; then
    detach "02-calibrate-$stage" "$0" "$stage" "$@"
fi
remote_env
mkdir -p "$CALDIR"
cal() { py -m benchmark.autodl.calibrate --base "$TEMPLATE" "$@"; }

# 标定批次各有独立目录；同一配置重跑走 --resume，配置变了就要换目录（指纹不同的格不能混在一起）。
run_pilot() {
    local config=$1 out=$2
    if [[ -e $out/pilot-config.json ]] && ! cmp -s "$config" "$out/pilot-config.json"; then
        echo "$out 已有不同配置的结果；换目录或先手工归档，不能混跑" >&2
        exit 1
    fi
    local resume=()
    [[ -e $out/pilot-config.json ]] && resume=(--resume)
    py -m benchmark.experiments pilot --config "$config" --out "$out" "${resume[@]}"
}

case $stage in
    capacity)
        batched=("$@")
        [[ ${#batched[@]} -gt 0 ]] || batched=(1024 2048)
        # shellcheck disable=SC2086
        cal make-probe --pressure-batched "${batched[@]}" --pressure-seqs ${PRESSURE_SEQS:-128 256} \
            --out "$CALDIR/capacity-probe.json"
        # 探针格失败不在这里中止：先落盘，再由 capacity 汇总逐格报出。
        run_pilot "$CALDIR/capacity-probe.json" "$CALDIR/capacity-run" || true
        cal capacity --batch "$CALDIR/capacity-run" --out "$CALDIR/capacity.json"
        ;;
    stretch)
        stretches=("$@")
        [[ ${#stretches[@]} -gt 0 ]] || stretches=(6 9)
        cal make-stretch --capacity "$CALDIR/capacity.json" --stretch "${stretches[@]}" \
            --window-s "${WINDOW_S:-60}" --out "$CALDIR/stretch.json"
        tag=$(printf '%s-' "${stretches[@]}")
        run_pilot "$CALDIR/stretch.json" "$CALDIR/stretch-run-${tag%-}"
        ;;
    pressure)
        batched=${1:?需要步预算，例如 2048}
        shift
        [[ $# -gt 0 ]] || { echo "需要至少一个到达率（req/s）" >&2; exit 1; }
        extra=()
        [[ -n ${PROMPT_TOKENS:-} ]] && extra+=(--prompt-tokens "$PROMPT_TOKENS")
        [[ -n ${OUTPUT_TOKENS:-} ]] && extra+=(--output-tokens "$OUTPUT_TOKENS")
        tag="b$batched-r$(printf '%s-' "$@")"
        tag=${tag%-}
        cal make-pressure --capacity "$CALDIR/capacity.json" --batched "$batched" --rates "$@" \
            --warmup-s "${WARMUP_S:-60}" --measurement-s "${MEASUREMENT_S:-180}" "${extra[@]}" \
            --out "$CALDIR/pressure-$tag.json"
        run_pilot "$CALDIR/pressure-$tag.json" "$CALDIR/pressure-run-$tag"
        ;;
    servegen)
        seqs=${1:?需要 S，例如 128}
        shift
        [[ $# -gt 0 ]] || { echo "需要至少一个 rate_scale" >&2; exit 1; }
        tag="s$seqs-r$(printf '%s-' "$@")"
        tag=${tag%-}
        cal make-servegen-pilot --rate-scales "$@" --max-num-seqs "$seqs" \
            --warmup-s "${WARMUP_S:-300}" --measurement-s "${MEASUREMENT_S:-600}" \
            --out "$CALDIR/servegen-$tag.json"
        run_pilot "$CALDIR/servegen-$tag.json" "$CALDIR/servegen-run-$tag"
        ;;
    report)
        args=(--capacity "$CALDIR/capacity.json")
        latest() { find "$CALDIR" -maxdepth 1 -type d -name "$1" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-; }
        stretch_dir=${STRETCH_DIR:-$(latest 'stretch-run-*')}
        pressure_dir=${PRESSURE_DIR:-$(latest 'servegen-run-*')}
        pressure_dir=${pressure_dir:-$(latest 'pressure-run-*')}
        [[ -n $stretch_dir ]] && args+=(--stretch-batch "$stretch_dir")
        [[ -n $pressure_dir ]] && args+=(--pressure-batch "$pressure_dir")
        cal report "${args[@]}" --out "$CALDIR/suggested.json"
        ;;
    *)
        echo "未知阶段 $stage；用法见脚本头部" >&2
        exit 1
        ;;
esac
