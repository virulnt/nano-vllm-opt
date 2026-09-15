"""目标卡冒烟：全部 CUDA extension 在本机 JIT 编译，再用 BF16 与 FP8 路径各做一次短 greedy 生成。

PRO 6000 上不跑 GPU pytest；sm_120 的正确性在进入标定前由这里兜底。输出异常时优先排查
`operators/attention/cuda/prefill.cuh` 的 `__CUDA_ARCH__ >= 900` STSM 写回分支——它在
sm_120 上首次执行，4070S（sm_89）走的是 #else 分支。
"""

from __future__ import annotations

import argparse
import atexit
import importlib
import json
import sys
import time
from pathlib import Path

EXTENSION_MODULES = (
    "operators.attention.cuda.qk_norm_rope_store",
    "operators.attention.cuda.kernel",
    "operators.kv_scoring.cuda.kernel",
    "operators.kv.cuda.kernel",
    "operators.recurrent.gdn.cuda.kernel",
    "operators.gemm.int8.cutlass.kernel",
    "operators.gemm.int8.cuda.kernel",
    "operators.gemm.fp8.cutlass.kernel",
    "operators.gemm.fp8.cuda.kernel",
    "operators.quant.cuda.kernel",
)

# 答案确定、容易肉眼判断的 prompt；关键词检查只是粗筛，最终以打印出的全文为准。
PROMPTS = (
    ("The capital of France is", "Paris"),
    ("1, 2, 3, 4, 5, 6,", "7"),
    ("中国的首都是", "北京"),
)
# 冒烟用 Table A TPOT 的生产融合栈，与正式批次的 BF16 / FP8 路径一致（含 CUDA Graph）；
# fp8_baseline 是表 1 的基线臂（FLA decode core、无 producer 融合），正式批次前单独验一次。
PATH_ARMS = {"bf16": ("tableA_tpot", "bf16_fp16kv"), "fp8": ("tableA_tpot", "w8a8_fp8kv"),
             "fp8_baseline": ("table1", "baseline")}


def build_extensions() -> dict:
    result = {}
    for name in EXTENSION_MODULES:
        start = time.perf_counter()
        try:
            importlib.import_module(name)._EXTENSION.load()
            result[name] = {"ok": True, "seconds": round(time.perf_counter() - start, 1)}
        except Exception as exc:  # 逐个记录，全部编译完再判定。
            result[name] = {"ok": False, "error": repr(exc)}
    return result


def generate(path: str, config_path: Path, max_tokens: int) -> dict:
    from benchmark.orchestrator import arm_engine_kwargs
    from myvllm import LLM, SamplingParams

    config = json.loads(config_path.read_text(encoding="utf-8"))
    table, arm = PATH_ARMS[path]
    model, kwargs = arm_engine_kwargs(table, arm, models=config["models"],
                                      overrides={"gpu_memory_utilization": 0.9, "max_num_seqs": 8,
                                                 "max_model_len": 2048,
                                                 "max_num_batched_tokens": 2048})
    engine = LLM(model, **kwargs)
    try:
        texts = engine.generate([p for p, _ in PROMPTS],
                                SamplingParams(temperature=0.0, max_tokens=max_tokens),
                                use_tqdm=False)
    finally:
        atexit.unregister(engine.exit)
        engine.exit()
    outputs = []
    for (prompt, expected), completion in zip(PROMPTS, texts):
        text = completion["text"]
        outputs.append({"prompt": prompt, "text": text, "expected_keyword": expected,
                        "keyword_found": expected in text,
                        # 退化输出（空串、单字符刷屏）是 kernel 写错最常见的样子。
                        "degenerate": len(set(text.strip())) <= 2})
    return {"path": path, "engine_kwargs": kwargs, "outputs": outputs,
            "ok": all(o["keyword_found"] and not o["degenerate"] for o in outputs)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmark/readme-27b.json")
    parser.add_argument("--stage", choices=("jit", *PATH_ARMS), required=True,
                        help="每个 stage 单独进程运行，避免上一台引擎的显存残留影响下一台")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.stage == "jit":
        result = {"stage": "jit", "extensions": build_extensions()}
        result["ok"] = all(item["ok"] for item in result["extensions"].values())
    else:
        result = {"stage": args.stage, **generate(args.stage, Path(args.config), args.max_tokens)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        print("冒烟失败。输出异常时优先排查 operators/attention/cuda/prefill.cuh 的 STSM 分支"
              "（__CUDA_ARCH__ >= 900，sm_120 首次执行）；不要进入标定。", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
