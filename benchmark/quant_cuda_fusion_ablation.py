"""README 表 1（量化与 CUDA 融合）的 2×2 消融实验：GDN decode frontend 融合 × producer 量化
融合，固定 `quantization="w8a8_fp8"` + `kvcache_dtype="fp8_per_token_head"`。

四种配置：

| 配置 | `gdn_decode_frontend_backend` | `w8a8_producer_fusion` | `w8a8_fp8_producer_backend` |
| --- | --- | --- | --- |
| both_off | `unfused` | `False` | `triton`（历史默认，不生效） |
| gdn_only | `cuda` | `False` | `triton` |
| producer_only | `unfused` | `True` | `cuda` |
| both_on | `cuda` | `True` | `cuda` |

每格独立子进程建一次引擎（同进程串行建两个引擎、且后一个走 CUDA graph 时本仓库有一个与本
消融无关的既有缺陷，见 `tests/benchmarks/gdn_frontend.py` 的 `run_e2e_cell_in_subprocess` 说明；
这里固定 `enforce_eager=True` 不受影响，但仍每格独立进程以消除跨引擎 allocator/graph pool 污染）。

计时复用 `tests/benchmarks/steploop.run_decode_diagnostic` 的稳态口径（`decode_interval_mean_s`
只统计「全部序列已出首字、且本步未混入其它序列 prefill」的区间，一次性提交场景下即 TPOT），
`tests/benchmarks/serving_common.warmup_shapes` 补足 W8A8 GEMM 与 Triton FP8 producer 的
autotune 预热。这些模块及其传递依赖（包括 protocol、`tests.helpers`）目前只在本地保留，见仓库根
`.gitignore` 的 `tests/` 一行。该入口不是自包含脚本；换机需要完整的本地测试依赖与模型，
不能只复制上述两个文件。吞吐使用含 prefill 的整段 wall，与稳态 TPOT 的过滤窗口不同。

一键复现（不带参数即用 README 表 1 的实测配置：`~/huggingface/Qwen3.5-4B-W8A8-FP8`，
并发 1/8，5 组，128/256 token，结果写到 `data/quant_cuda_fusion/table1.json`）：

```bash
uv run python -m benchmark.quant_cuda_fusion_ablation
```
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CELLS: dict[str, dict] = {
    "both_off": {"gdn_decode_frontend_backend": "unfused", "w8a8_producer_fusion": False},
    "gdn_only": {"gdn_decode_frontend_backend": "cuda", "w8a8_producer_fusion": False},
    "producer_only": {
        "gdn_decode_frontend_backend": "unfused",
        "w8a8_producer_fusion": True,
        "w8a8_fp8_producer_backend": "cuda",
    },
    "both_on": {
        "gdn_decode_frontend_backend": "cuda",
        "w8a8_producer_fusion": True,
        "w8a8_fp8_producer_backend": "cuda",
    },
}
CELL_ORDER = ("both_off", "gdn_only", "producer_only", "both_on")


def run_cell(
    model_path: str,
    cell: str,
    *,
    concurrency: int,
    prompt_len: int,
    output_len: int,
) -> dict:
    """建一个 FP8 W8A8 + FP8 KV 引擎，跑一格并发，返回稳态 TPOT / 吞吐观测。

    只应在一个刚启动的进程里执行一次，见 `run_cell_in_subprocess`。
    """
    from myvllm import LLM, SamplingParams
    from tests.benchmarks.serving_common import warmup_shapes
    from tests.benchmarks.steploop import run_decode_diagnostic

    overrides = CELLS[cell]
    engine = LLM(
        model_path,
        quantization="w8a8_fp8",
        kvcache_dtype="fp8_per_token_head",
        attention_backend="triton",
        kvcache_block_size=16,
        enforce_eager=True,
        enable_prefix_cache=False,
        max_model_len=prompt_len + output_len + 64,
        max_num_batched_tokens=prompt_len + output_len + 64,
        max_num_seqs=max(concurrency, 8),
        **overrides,
    )
    try:
        def params(tokens):
            return SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True)

        # FP8 GEMM/producer 的 Triton autotune 与 CUDA kernel 的 lazy 初始化都要落在
        # 计时窗口外：一次调优会整段落进某个 token 间隔，测到的是调优而不是推理。
        warmup_shapes(engine, params, prompt_len, max_batch=concurrency)
        prompts = [
            [(index * 131 + step) % 30000 for step in range(prompt_len)] for index in range(concurrency)
        ]
        summary = run_decode_diagnostic(engine, prompts, params(output_len)).summary()
        return {
            "status": "ok",
            "cell": cell,
            "concurrency": concurrency,
            "tpot_s": summary["decode_interval_mean_s"],
            "itl_p99_s": summary["decode_interval_p99_s"],
            "output_tok_s": summary["output_tok_s"],
            "output_tokens": summary["output_tokens"],
            "kv_blocks": engine.config.num_kvcache_blocks,
        }
    finally:
        from tests.helpers import close_engine

        close_engine(engine)


_WORKER = """
import json, sys
sys.path[:0] = [{root!r}]
from benchmark.quant_cuda_fusion_ablation import run_cell
from tests.benchmarks.protocol import RESULT_PREFIX
print(RESULT_PREFIX + json.dumps(run_cell(**json.loads({payload!r}))), flush=True)
"""


def run_cell_in_subprocess(timeout_s: float = 900.0, **cell_kwargs) -> dict:
    import subprocess

    from tests.benchmarks.protocol import RESULT_PREFIX

    script = _WORKER.format(root=str(_REPO_ROOT), payload=json.dumps(cell_kwargs))
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout_s
    )
    for line in completed.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    return {
        "status": "error",
        "cell": cell_kwargs.get("cell"),
        "concurrency": cell_kwargs.get("concurrency"),
        "returncode": completed.returncode,
        "error": (completed.stdout[-1500:] + completed.stderr[-1500:]).strip(),
    }


_DEFAULT_MODEL = str(Path.home() / "huggingface" / "Qwen3.5-4B-W8A8-FP8")
_DEFAULT_JSON = str(_REPO_ROOT / "data" / "quant_cuda_fusion" / "table1.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=_DEFAULT_MODEL)
    parser.add_argument("--concurrency", default="1,8")
    parser.add_argument("--groups", type=int, default=5, help="成对/成组重复次数，取中位数")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--json", default=_DEFAULT_JSON)
    args = parser.parse_args()

    concurrencies = [int(c) for c in args.concurrency.split(",")]
    rows = []
    for group in range(args.groups):
        # 每组内轮换消融配置的顺序，避免系统性温度/时钟漂移把某一档系统性地测高或测低。
        order = list(CELL_ORDER) if group % 2 == 0 else list(reversed(CELL_ORDER))
        for cell in order:
            for concurrency in concurrencies:
                obs = run_cell_in_subprocess(
                    model_path=args.model,
                    cell=cell,
                    concurrency=concurrency,
                    prompt_len=args.prompt_tokens,
                    output_len=args.output_tokens,
                )
                obs["group"] = group
                rows.append(obs)
                print(
                    f"[group {group}] {cell} @ concurrency={concurrency}: "
                    f"{obs.get('status')} tpot_s={obs.get('tpot_s')}",
                    flush=True,
                )

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as handle:
        json.dump(
            {
                "config": {
                    "model": args.model,
                    "quantization": "w8a8_fp8",
                    "kvcache_dtype": "fp8_per_token_head",
                    "attention_backend": "triton",
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                    "concurrency": concurrencies,
                    "groups": args.groups,
                    "cells": CELLS,
                },
                "rows": rows,
            },
            handle,
            indent=2,
        )

    print("\n## 稳态 TPOT 中位数（ms）", flush=True)
    for concurrency in concurrencies:
        print(f"\n### 并发 {concurrency}", flush=True)
        for cell in CELL_ORDER:
            values = [
                r["tpot_s"] * 1000
                for r in rows
                if r.get("cell") == cell and r.get("concurrency") == concurrency and r.get("status") == "ok"
            ]
            if values:
                print(f"{cell}: median={statistics.median(values):.3f} ms (n={len(values)})", flush=True)
            else:
                print(f"{cell}: 无成功样本", flush=True)

    print(f"\n结果：{args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
