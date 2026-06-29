"""FP16/W8A8/HF 三方对比的子进程隔离：显式 operation 协议，经文件传 request/result。

引擎用全局 process group / 固定 shm，一个进程只能建一个 LLM；三方对比须各起子进程。
避免'任意 callback'在 spawn 下的 pickle/closure/stdout 问题；每种 operation 由
worker_main 分派到对应 op_* 实现（分散在各评测脚本中）。
"""
import dataclasses
import json
import os
import subprocess
import sys


@dataclasses.dataclass
class WorkerRequest:
    operation: str            # "dump_logits" | "lm_eval" | "hf_lm_eval"
                              # | "needle" | "perf" | "kv_tier_scan" | "prefix_ttft"
                              # | "eviction_matrix" | "mixed_batch_trace" | "serving_cell"
    model_path: str
    quantization: str | None
    config: dict
    # KV Cache 精度轴，与 quantization 正交；默认 fp16 保持旧调用点行为不变。
    kvcache_dtype: str = "fp16"

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(s: str) -> "WorkerRequest":
        return WorkerRequest(**json.loads(s))


def run_worker(request: "WorkerRequest", workdir: str) -> dict:
    """父进程：写 request.json → spawn 子进程 → 读 result.json。"""
    os.makedirs(workdir, exist_ok=True)
    req_path = os.path.join(workdir, "request.json")
    res_path = os.path.join(workdir, "result.json")
    with open(req_path, "w", encoding="utf-8") as f:
        f.write(request.to_json())
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.subprocess_quant", req_path, res_path],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not os.path.exists(res_path):
        raise RuntimeError(
            f"worker 失败 rc={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}"
        )
    with open(res_path, encoding="utf-8") as f:
        return json.load(f)


def worker_main(req_path: str, res_path: str) -> None:
    req = WorkerRequest.from_json(open(req_path, encoding="utf-8").read())
    if req.operation == "dump_logits":
        from benchmarks.fidelity_gate import op_dump_logits
        result = op_dump_logits(req)
    elif req.operation == "lm_eval":
        from scripts.eval_recovery import op_lm_eval
        result = op_lm_eval(req)
    elif req.operation == "hf_lm_eval":
        from scripts.eval_adapter_parity import op_hf_lm_eval
        result = op_hf_lm_eval(req)
    elif req.operation == "needle":
        from benchmarks.needle_probe import op_needle
        result = op_needle(req)
    elif req.operation == "perf":
        from benchmarks.perf_matrix import op_perf
        result = op_perf(req)
    elif req.operation == "kv_tier_scan":
        from benchmarks.kv_engine_scan import op_kv_tier_scan
        result = op_kv_tier_scan(req)
    elif req.operation == "prefix_ttft":
        from benchmarks.prefix_ttft import op_prefix_ttft
        result = op_prefix_ttft(req)
    elif req.operation == "eviction_matrix":
        from benchmarks.eviction_matrix import op_eviction_matrix
        result = op_eviction_matrix(req)
    elif req.operation == "mixed_batch_trace":
        from benchmarks.mixed_batch_trace import op_mixed_batch_trace
        result = op_mixed_batch_trace(req)
    elif req.operation == "serving_cell":
        from benchmarks.bench_serving import op_serving_cell
        result = op_serving_cell(req)
    else:
        raise ValueError(f"未知 operation：{req.operation}")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    # 让子进程能 import 到项目包（benchmarks/scripts）
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker_main(sys.argv[1], sys.argv[2])
