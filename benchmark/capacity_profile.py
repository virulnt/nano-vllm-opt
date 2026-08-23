"""README 表 1 附表（量化的容量与质量）的权重显存与 KV 容量两列。

cache-aware PPL 不在本脚本里：它由 `tests/benchmarks/ppl_eval.py` 单独实测，且显存预算与
这里不同——PPL 要给 2048 上下文的输出 logits 留 970 MiB（Qwen3.5 vocab 248,320），只能用
`--gpu-memory-utilization 0.80 --disable-prefix-cache`，而这里为了量出容量上限固定 0.97。
两者共用一次引擎构建会同时测不准，因此刻意分开；命令见 README 表 1 附表下方。

对每个 (权重, KV) 档：用同一 `gpu_memory_utilization` 建一次引擎，读
`sum(p.numel() * p.element_size() for p in model.parameters())` 作权重显存，
`engine.config.num_kvcache_blocks * engine.config.kvcache_block_size` 作可用 KV 容量
（token 数，跨 KV dtype 的 block size 不同，因此只在 token 口径下可比）。

一键复现（不带参数即用 README 表 1 附表的实测配置）：

```bash
uv run python -m benchmark.capacity_profile
```
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_DEFAULT_BF16_MODEL = str(Path.home() / "huggingface" / "Qwen3.5-4B")
_DEFAULT_FP8_MODEL = str(Path.home() / "huggingface" / "Qwen3.5-4B-W8A8-FP8")
_DEFAULT_JSON = str(_REPO_ROOT / "data" / "quant_cuda_fusion" / "capacity.json")

ROWS = [
    {
        "label": "BF16 权重 + 原精度 KV",
        "model_key": "bf16_model",
        "kwargs": {"kvcache_dtype": "fp16", "attention_backend": "flash_attn", "kvcache_block_size": 256},
    },
    {
        "label": "FP8 W8A8 + 原精度 KV",
        "model_key": "fp8_model",
        "kwargs": {
            "quantization": "w8a8_fp8",
            "kvcache_dtype": "fp16",
            "attention_backend": "flash_attn",
            "kvcache_block_size": 256,
        },
    },
    {
        "label": "FP8 W8A8 + FP8 KV",
        "model_key": "fp8_model",
        "kwargs": {
            "quantization": "w8a8_fp8",
            "kvcache_dtype": "fp8_per_token_head",
            "attention_backend": "triton",
            "kvcache_block_size": 16,
        },
    },
]


def measure_one(model_path: str, kwargs: dict, gpu_memory_utilization: float) -> dict:
    from myvllm import LLM
    from tests.helpers import close_engine

    engine = LLM(
        model_path,
        enforce_eager=True,
        enable_prefix_cache=False,
        gpu_memory_utilization=gpu_memory_utilization,
        # 引擎默认 max_num_seqs 按激活显存推得很大，会把 GDN active state pool 撑爆；
        # 这里只关心权重/KV 容量，并发规模无关，但三档必须用同一个值才可比——BF16
        # 权重在这张 12GB 卡上已经吃掉几乎全部预算，1 是三档都能跑通的唯一公约值。
        max_num_seqs=1,
        **kwargs,
    )
    try:
        weight_bytes = sum(
            p.numel() * p.element_size() for p in engine.model_runner.model.parameters()
        )
        kv_tokens = engine.config.num_kvcache_blocks * engine.config.kvcache_block_size
        return {
            "status": "ok",
            "weight_gib": weight_bytes / 2**30,
            "kv_capacity_tokens": kv_tokens,
            "num_kvcache_blocks": engine.config.num_kvcache_blocks,
            "kvcache_block_size": engine.config.kvcache_block_size,
        }
    finally:
        close_engine(engine)


def measure_one_in_subprocess(model_path: str, kwargs: dict, gpu_memory_utilization: float) -> dict:
    import subprocess

    from tests.benchmarks.protocol import RESULT_PREFIX

    payload = json.dumps({"model_path": model_path, "kwargs": kwargs, "gpu_memory_utilization": gpu_memory_utilization})
    script = (
        f"import json, sys; sys.path[:0] = [{str(_REPO_ROOT)!r}]\n"
        "from benchmark.capacity_profile import measure_one\n"
        f"payload = json.loads({payload!r})\n"
        "from tests.benchmarks.protocol import RESULT_PREFIX\n"
        "print(RESULT_PREFIX + json.dumps(measure_one(**payload)), flush=True)\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600)
    for line in completed.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    return {"status": "error", "error": (completed.stdout[-1500:] + completed.stderr[-1500:]).strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16-model", default=_DEFAULT_BF16_MODEL)
    parser.add_argument("--fp8-model", default=_DEFAULT_FP8_MODEL)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.97)
    parser.add_argument("--json", default=_DEFAULT_JSON)
    args = parser.parse_args()

    models = {"bf16_model": args.bf16_model, "fp8_model": args.fp8_model}
    rows = []
    for row in ROWS:
        obs = measure_one_in_subprocess(models[row["model_key"]], row["kwargs"], args.gpu_memory_utilization)
        obs["label"] = row["label"]
        rows.append(obs)
        print(f"{row['label']}: {obs}", flush=True)

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as handle:
        json.dump({"gpu_memory_utilization": args.gpu_memory_utilization, "rows": rows}, handle, indent=2)
    print(f"结果：{args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
