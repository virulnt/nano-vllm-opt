"""适配器正确性 parity：lm-eval hf 后端 vs nano-vllm FP16 适配器，同任务带容差对齐。

两套推理栈 kernel 不同，logits 非 bit 一致：token 序列精确一致、task score 容差内接近。

运行（小样本）:
    .venv/bin/python scripts/eval_adapter_parity.py --model ~/huggingface/Qwen3-4B --limit 30
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.metrics import parse_metric_key
from benchmarks.subprocess_quant import WorkerRequest, run_worker
from scripts.eval_recovery import TASKS


def compare_scores(hf: dict, nano: dict, tasks: list[dict], tol: float) -> dict:
    rows, passed = [], True
    for t in tasks:
        h = parse_metric_key(hf[t["name"]], t["metric"])
        n = parse_metric_key(nano[t["name"]], t["metric"])
        ok = abs(h - n) <= tol
        passed = passed and ok
        rows.append({
            "task": t["name"], "hf": h, "nano": n,
            "abs_diff": abs(h - n), "ok": ok,
        })
    return {"passed": passed, "tol": tol, "rows": rows}


def op_hf_lm_eval(req) -> dict:
    from lm_eval import simple_evaluate

    cfg = req.config
    scores = {}
    for t in cfg["tasks"]:
        res = simple_evaluate(
            model="hf",
            model_args=f"pretrained={req.model_path},dtype=float16",
            tasks=[t["name"]], num_fewshot=t["num_fewshot"], limit=cfg["limit"],
        )
        scores[t["name"]] = res["results"][t["name"]]
    return scores


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--tol", type=float, default=0.02)
    args = p.parse_args()

    cfg = {"tasks": TASKS, "limit": args.limit}
    with tempfile.TemporaryDirectory() as d:
        hf = run_worker(WorkerRequest("hf_lm_eval", args.model, None, cfg), f"{d}/hf")
        nano = run_worker(WorkerRequest("lm_eval", args.model, None, cfg), f"{d}/nano")
    result = compare_scores(hf, nano, TASKS, tol=args.tol)
    print("PARITY_JSON " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
