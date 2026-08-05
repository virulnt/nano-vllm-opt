#!/usr/bin/env bash
# FP8 主线：无平滑、RTN 权重、动态 per-token 激活；不需要校准数据。
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m myvllm.quant.offline --method rtn --scheme w8a8_fp8 "$@"
