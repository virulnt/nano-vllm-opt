"""FP16 vs 真实 W8A8 保真度门禁 CLI：两子进程 dump fp16 logits → 父进程算 KL/top-1。

--w8a8 必须是 compressed-tensors 产物（真实引擎路径只认它），非 nano-native int8_w8a8。

运行:
    .venv/bin/python scripts/eval_fidelity.py \
        --fp ~/huggingface/Qwen3-4B --w8a8 ~/huggingface/w8a8-community/llmc-a0.8 \
        --num-chunks 4 --chunk-len 256
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.subprocess_quant import WorkerRequest, run_worker
from benchmarks.fidelity_gate import compute_fidelity


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp", required=True)
    p.add_argument("--w8a8", required=True)
    p.add_argument("--num-chunks", type=int, default=4)
    p.add_argument("--chunk-len", type=int, default=256)
    p.add_argument("--split", default="test")
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as d:
        common = {"num_chunks": args.num_chunks, "chunk_len": args.chunk_len, "split": args.split}
        a = run_worker(
            WorkerRequest("dump_logits", args.fp, None, {**common, "out_path": f"{d}/fp16.pt"}),
            f"{d}/wa",
        )
        b = run_worker(
            WorkerRequest("dump_logits", args.w8a8, "w8a8", {**common, "out_path": f"{d}/w8a8.pt"}),
            f"{d}/wb",
        )
        result = compute_fidelity(a["logits_path"], b["logits_path"])
    print("FIDELITY_JSON " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
