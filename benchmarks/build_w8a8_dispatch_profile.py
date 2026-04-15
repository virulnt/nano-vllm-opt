"""生成运行时可加载的 W8A8 dispatch profile（slim）。

profile 只记录本机的 CUDA/PyTorch/Triton ABI 签名与 kernel 版本，供运行时严格比对：
ABI 不符则禁用 producer fusion 并结构化告警。它不再测量逐 M 的融合交叉点——decode
恒为带宽受限、prefill 恒为大 M，两侧都恒走融合，逐 M 交叉点没有可利用的意义
（理由见 `myvllm/quant/dispatch.py`）。
"""

from __future__ import annotations

import argparse
import re
import sys
from hashlib import sha256
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import torch
import triton

from myvllm.quant.artifact import canonical_json_text, dump_canonical_json
from myvllm.quant.dispatch import DISPATCH_PROFILE_VERSION, W8A8_KERNEL_VERSION


def build_profile() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("生成 W8A8 dispatch profile 需要 CUDA")
    capability = list(torch.cuda.get_device_capability())
    gpu_name = torch.cuda.get_device_name()
    base = {
        "schema_version": DISPATCH_PROFILE_VERSION,
        "gpu_name": gpu_name,
        "gpu_capability": capability,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "kernel_version": W8A8_KERNEL_VERSION,
        "generated_command": [sys.executable, *sys.argv],
    }
    fingerprint = sha256(
        canonical_json_text(base, indent=None).encode("utf-8")
    ).hexdigest()[:12]
    gpu_slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    return {
        "profile_id": f"sm{capability[0]}{capability[1]}-{gpu_slug}-{fingerprint}",
        **base,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = build_profile()
    dump_canonical_json(profile, args.output)
    print(f"已写 dispatch profile：{args.output} ({profile['profile_id']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
