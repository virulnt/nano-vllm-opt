"""用 llm-compressor ``FP8_DYNAMIC`` 预设导出小模型探针，钉死产物容器的真实结构。

Commit 0A（见 ``.superpowers/specs/2026-08-18-w8a8-fp8-runtime-design.md`` §8）：
这是设计阶段的第一步，目的是拿实测结构替换设计文档里的假设——`format` 字符串、
张量 dtype 记号、`weight_scale` 的形状/dtype、张量命名——而不是继续按 INT8 产物的
既有认知去猜 FP8 产物长什么样。跑完直接读 stdout 或落盘的
``fp8-probe-manifest.json``，不要凭经验补全。

用法：
    uv run python scripts/export_fp8_probe.py --src ~/huggingface/Qwen3-0.6B \
        --dst ~/huggingface/qwen3-0.6b-fp8-probe
"""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))


def export(src: Path, dst: Path) -> None:
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖：{dst}")

    oneshot(
        model=str(src),
        recipe=QuantizationModifier(
            targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]
        ),
        output_dir=str(dst),
    )
    print(f"[export] FP8_DYNAMIC compressed-tensors 已写入：{dst}")


def inspect(dst: Path) -> dict:
    """读回 ``config.json`` 与首个 safetensors 分片的张量头，原样落盘不加解释。"""
    from safetensors import safe_open

    config_path = dst / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quant_config = config.get("quantization_config", {})

    shards = sorted(dst.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"{dst} 没有 safetensors 分片")

    headers: dict[str, dict] = {}
    with safe_open(shards[0], framework="pt", device="cpu") as handle:
        keys = sorted(handle.keys())
        layer0_keys = [k for k in keys if ".layers.0." in k] or keys[:20]
        for key in layer0_keys:
            sl = handle.get_slice(key)
            headers[key] = {"dtype": sl.get_dtype(), "shape": list(sl.get_shape())}

    manifest = {
        "quantization_config": quant_config,
        "tensor_count_first_shard": len(keys),
        "layer0_tensor_headers": headers,
    }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src", type=Path, default=Path("~/huggingface/Qwen3-0.6B").expanduser()
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("~/huggingface/qwen3-0.6b-fp8-probe").expanduser(),
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="dst 已存在探针产物时跳过导出，只重新读取并打印 manifest",
    )
    args = parser.parse_args()

    src = Path(str(args.src)).expanduser()
    dst = Path(str(args.dst)).expanduser()

    if not args.skip_export:
        export(src, dst)

    manifest = inspect(dst)
    manifest_path = dst / "fp8-probe-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[inspect] manifest 写入：{manifest_path}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
