"""下游任务 Recovery%：FP16 与真实 W8A8 各起子进程跑 lm-eval，父进程算 Recovery% + Δ。

--w8a8 必须是 compressed-tensors `int-quantized` 产物（真实引擎路径只认它），
非 nano-native int8_w8a8；--fp8 是另一条血缘的 `float-quantized`（FP8_DYNAMIC）产物，
两者是不同文件，不能互相顶替。

运行（regression 档）:
    .venv/bin/python scripts/eval_recovery.py \
        --fp ~/huggingface/Qwen3-4B --w8a8 ~/huggingface/w8a8-community/llmc-a0.8 \
        --profile regression

加 `--fp8 ~/huggingface/qwen3-4b-fp8` 时多跑一列 FP8 权重（KV 仍是原精度），
口径与 W8A8 列完全相同（同 profile、同任务、同 few-shot、同 limit）。
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.metrics import (
    parse_metric_key,
    recovery_pct,
    abs_delta,
    macro_recovery,
    worst_task_recovery,
)
from benchmarks.subprocess_quant import WorkerRequest, run_worker

# 标准 shot 数与 headline metric,filter。metric,filter 键（如 exact_match,flexible-extract）
# 与 lm-eval 的 task yaml 版本绑定：升级 harness 若改了 filter 命名，parse_metric_key 会
# 直接 KeyError 报出缺失键而非静默取错值。锁定的 harness 版本见 pyproject（lm-eval>=0.4.3）。
TASKS = [
    {"name": "gsm8k", "num_fewshot": 5, "metric": "exact_match,flexible-extract"},
    {"name": "arc_challenge", "num_fewshot": 25, "metric": "acc_norm,none"},
    {"name": "hellaswag", "num_fewshot": 10, "metric": "acc_norm,none"},
]
PROFILE_LIMIT = {"smoke": 30, "regression": 300, "release": None}


def build_recovery_table(fp: dict, w8: dict, tasks: list[dict]) -> dict:
    rows, pairs = [], []
    for t in tasks:
        f = parse_metric_key(fp[t["name"]], t["metric"])
        w = parse_metric_key(w8[t["name"]], t["metric"])
        rows.append({
            "task": t["name"], "metric": t["metric"],
            "fp16": f, "w8a8": w,
            "delta": abs_delta(f, w), "recovery": recovery_pct(f, w),
        })
        pairs.append((f, w))
    return {
        "rows": rows,
        "macro_recovery": macro_recovery(pairs),
        "worst_recovery": worst_task_recovery(pairs),
    }


def build_kv_column(fp_task: dict, kv_task: dict, task: dict, label: str) -> dict:
    """单任务 FP16 vs 某基线的 Recovery 行（组合配置质量列）。"""
    f = parse_metric_key(fp_task, task["metric"])
    w = parse_metric_key(kv_task, task["metric"])
    return {
        "task": task["name"], "metric": task["metric"], "label": label,
        "fp16": f, "score": w,
        "delta": abs_delta(f, w), "recovery": recovery_pct(f, w),
    }


def op_lm_eval(req) -> dict:
    from transformers import AutoTokenizer
    from lm_eval import simple_evaluate

    from myvllm import LLM
    from benchmarks.lm_eval_adapter import NanoVLLMLM
    from benchmarks.quality_utils import (
        QUALITY_GPU_MEMORY_UTILIZATION,
        QUALITY_MAX_MODEL_LEN,
        QUALITY_MAX_NUM_BATCHED_TOKENS,
    )

    cfg = req.config
    # few-shot（尤其 ARC-C 25-shot）prompt 常超默认 1024，故 max_model_len 可配；
    # 单序列 forward_logits 绕开调度器 token 预算，max_num_batched_tokens 取够即可。
    max_model_len = cfg.get("max_model_len", QUALITY_MAX_MODEL_LEN)
    tokenizer = AutoTokenizer.from_pretrained(req.model_path)
    llm = LLM(
        req.model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        quantization=req.quantization,
        kvcache_dtype=req.kvcache_dtype,
        gpu_memory_utilization=QUALITY_GPU_MEMORY_UTILIZATION,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(max_model_len, QUALITY_MAX_NUM_BATCHED_TOKENS),
    )
    adapter = NanoVLLMLM(llm=llm, tokenizer=tokenizer, max_length=max_model_len)
    scores = {}
    for t in cfg["tasks"]:
        res = simple_evaluate(
            model=adapter, tasks=[t["name"]],
            num_fewshot=t["num_fewshot"], limit=cfg["limit"],
        )
        scores[t["name"]] = res["results"][t["name"]]
    return scores


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp", required=True)
    p.add_argument("--w8a8", required=True, help="compressed-tensors int-quantized 产物")
    p.add_argument("--fp8", default=None,
                   help="compressed-tensors float-quantized（FP8_DYNAMIC）产物；"
                        "给了才多跑 FP8 权重那一列")
    p.add_argument("--profile", choices=list(PROFILE_LIMIT), default="regression")
    p.add_argument("--tasks", default=None, help="逗号分隔任务名子集，默认全部")
    p.add_argument("--limit", type=int, default=None, help="覆盖 profile 的样本上限")
    p.add_argument("--max-model-len", type=int, default=4096)
    args = p.parse_args()

    tasks = TASKS if not args.tasks else [
        t for t in TASKS if t["name"] in set(args.tasks.split(","))
    ]
    limit = args.limit if args.limit is not None else PROFILE_LIMIT[args.profile]
    cfg = {"tasks": tasks, "limit": limit, "max_model_len": args.max_model_len}
    with tempfile.TemporaryDirectory() as d:
        fp = run_worker(WorkerRequest("lm_eval", args.fp, None, cfg), f"{d}/fp")
        w8 = run_worker(WorkerRequest("lm_eval", args.w8a8, "w8a8", cfg), f"{d}/w8")
    table = build_recovery_table(fp, w8, tasks)
    if args.fp8:
        # FP8 权重列与 W8A8-INT8 列共用同一份 FP16 分母和同一套任务配置，两列因此
        # 可直接横比；跑的是 float-quantized 产物，quantization 显式给 "w8a8_fp8"
        # 而不是靠 Config 从 config.json 反推，免得产物换了却没人发现列名变了义。
        with tempfile.TemporaryDirectory() as d:
            fp8 = run_worker(
                WorkerRequest("lm_eval", args.fp8, "w8a8_fp8", cfg), f"{d}/fp8"
            )
        table["fp8_rows"] = [
            build_kv_column(fp[t["name"]], fp8[t["name"]], t, "w8a8_fp8") for t in tasks
        ]
    # 两条 INT8 KV 基线（B2 原精度权重 + INT8 KV、B3 W8A8 + INT8 KV）各起一 worker。
    # 只跑 GSM8K：另两项走 lm-eval loglikelihood → forward_logits 整段 fresh prefill，
    # 读的是原精度 KV，测不到 KV 量化，跑了也只是复制 B0/B1 的数（既有局限）。
    gsm8k = next(t for t in TASKS if t["name"] == "gsm8k")
    kv_cfg = {"tasks": [gsm8k], "limit": limit, "max_model_len": args.max_model_len}
    int8kv_rows = {}
    for label, path, quant in (
        ("bf16_int8kv", args.fp, None), ("w8a8_int8kv", args.w8a8, "w8a8"),
    ):
        with tempfile.TemporaryDirectory() as d:
            res = run_worker(
                WorkerRequest("lm_eval", path, quant, kv_cfg, kvcache_dtype="int8"),
                f"{d}/{label}",
            )
        int8kv_rows[label] = build_kv_column(fp["gsm8k"], res["gsm8k"], gsm8k, label)
    table["gsm8k_int8kv"] = int8kv_rows
    table["profile"] = args.profile
    table["sampled"] = args.profile != "release"
    print("RECOVERY_JSON " + json.dumps(table, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
