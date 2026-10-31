#!/usr/bin/env bash
# FP8 主线：权重配方由 config.py 或 --method 指定，激活使用动态 per-token scale。
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m quant.offline --scheme w8a8_fp8 "$@"
