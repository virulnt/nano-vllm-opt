"""用 llm-compressor RTN 生成标准 W4A16 compressed-tensors checkpoint。

RTN 不需要校准集，用作 GPTQ 的速度/精度基线。生产 GPTQ 请使用
``scripts/quantize_qwen3_4b_gptq.py``。
"""

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src", type=Path, default=Path("~/huggingface/Qwen3-4B").expanduser()
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("~/huggingface/Qwen3-4B-rtn-w4a16").expanduser(),
    )
    args = parser.parse_args()
    if args.dst.exists() and any(args.dst.iterdir()):
        raise SystemExit(f"输出目录非空，拒绝覆盖：{args.dst}")

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    oneshot(
        model=str(args.src),
        recipe=QuantizationModifier(
            targets="Linear", scheme="W4A16", ignore=["lm_head"]
        ),
        output_dir=str(args.dst),
    )
    print(f"RTN W4A16 compressed-tensors 已写入：{args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
