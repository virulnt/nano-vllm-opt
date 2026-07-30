#!/usr/bin/env bash
# 在 arch 本地运行：把当前检出同步到 AutoDL（tar over ssh；本机没有 rsync）。
#
# 代码只在本地 jj change 里改，远端只做同步与运行。同步内容：
#   - 当前检出的源码（排除 .jj/.git、data/、logs/、缓存与 .venv）；
#   - 不入库但运行必需的本地文件：tests/（harness 与 WikiText-2 语料）、third_party/cutlass、
#     data/mooncake/toolagent_trace.jsonl。
# jj 的额外 workspace 里没有这些文件，此时用 LOCAL_ONLY_ROOT 指向主检出。
# tar 解包只覆盖、不删除远端旧文件；删过模块时先在远端手工清理对应目录。
#
# 前置条件：sm_120 算子适配线程验证通过；同步后先跑 01，冒烟通过后才能进入 02 标定。
set -euo pipefail

REMOTE=${REMOTE:-autodl}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
# shellcheck source=common.sh
source "$HERE/common.sh"

if [[ -d $REPO/tests && -f $REPO/third_party/cutlass/CMakeLists.txt ]]; then
    LOCAL_ONLY_ROOT=${LOCAL_ONLY_ROOT:-$REPO}
fi
if [[ -z ${LOCAL_ONLY_ROOT:-} ]]; then
    echo "当前检出缺 tests/ 或 third_party/cutlass；请设置 LOCAL_ONLY_ROOT=<主检出路径>" >&2
    exit 1
fi
for need in tests/benchmarks/wikitext2_test.raw.txt third_party/cutlass/CMakeLists.txt \
            data/mooncake/toolagent_trace.jsonl; do
    [[ -e $LOCAL_ONLY_ROOT/$need ]] || { echo "缺 $LOCAL_ONLY_ROOT/$need" >&2; exit 1; }
done

# 27B 的 sm_120 放行（runtime_backends 的 (12,0) 与 preflight 的 16/48 几何）在 change zvnzqnrx；
# 同步不含它的检出会在远端直接被能力检查拒绝。
if command -v jj >/dev/null; then
    if [[ -z $(jj -R "$REPO" log --ignore-working-copy --no-graph -r 'zvnzqnrx & ::@' -T 'change_id' 2>/dev/null) ]]; then
        echo "当前检出不包含 sm_120 放行 change zvnzqnrx，拒绝同步" >&2
        exit 1
    fi
    jj -R "$REPO" log --ignore-working-copy --no-graph -r @ \
        -T '"同步检出 " ++ change_id.short() ++ " " ++ commit_id.short() ++ " " ++ description.first_line() ++ "\n"'
fi

excludes=(--exclude=./.jj --exclude=./.git --exclude=./data --exclude=./logs --exclude=./.venv
          --exclude=./tests --exclude=./third_party --exclude=__pycache__ --exclude='*.egg-info'
          --exclude=./.superpowers --exclude=./.pi --exclude=./.claude --exclude=./openwiki
          --exclude=.git)
tar -czf - "${excludes[@]}" -C "$REPO" . \
    -C "$LOCAL_ONLY_ROOT" tests third_party/cutlass data/mooncake/toolagent_trace.jsonl \
    | ssh "$REMOTE" "mkdir -p '$RREPO' && tar -xzf - -C '$RREPO'"
echo "已同步到 $REMOTE:$RREPO"
ssh "$REMOTE" "cd '$RREPO' && sha256sum data/mooncake/toolagent_trace.jsonl tests/benchmarks/wikitext2_test.raw.txt"
