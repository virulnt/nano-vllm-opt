#!/usr/bin/env bash
# INT8 主线：无平滑、GPTQ 权重、动态 per-token 激活；校准参数原样交给 Python 接口。
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m myvllm.quant.offline --method gptq --scheme w8a8_int8 "$@"
