"""FP16、W8A8 与 HF 对比的子进程隔离和文件 request/result 协议。引擎的全局 process group 与固定 shm 限制每个进程只能构建一个 LLM。"""

import dataclasses
import json
import os
import socket
import subprocess
import sys


@dataclasses.dataclass
class WorkerRequest:
    operation: str  # "kv_tier_scan" | "eviction_matrix" | "serving_cell"
    #                | "prefix_cache_capacity" | "prefix_cache_group" | "paper_cell_group"
    #                | "quality_eval" | "retention_cell" | "ppl_eval" | "hybrid_swap_cell"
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


def _worker_env(request: "WorkerRequest") -> dict[str, str] | None:
    """为隔离 worker 选择不会与现有 engine 冲突的 rendezvous 地址。

    port 在 bind 后须释放才能由子进程的 TCPStore 接管，因此它不是跨进程 reservation；
    但每个 benchmark cell 顺序启动且只需避开已活跃服务，足以消除固定 2333 的确定冲突。
    """
    if request.operation != "serving_cell":
        return None
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return {**os.environ, "NANO_VLLM_DIST_URL": f"tcp://127.0.0.1:{port}"}


def run_worker(request: "WorkerRequest", workdir: str, *, stream_output: bool = False) -> dict:
    """父进程：写 request.json → spawn 子进程 → 读 result.json。

    长时间质量评测可令子进程直接继承终端，实时显示 tqdm；其他 benchmark 默认仍捕获
    完整输出，以便失败时附在异常中。
    """
    os.makedirs(workdir, exist_ok=True)
    req_path = os.path.join(workdir, "request.json")
    res_path = os.path.join(workdir, "result.json")
    with open(req_path, "w", encoding="utf-8") as f:
        f.write(request.to_json())
    proc = subprocess.run(
        [sys.executable, "-m", "tests.benchmarks.subprocess_quant", req_path, res_path],
        capture_output=not stream_output,
        text=True,
        check=False,
        env=_worker_env(request),
    )
    if proc.returncode != 0 or not os.path.exists(res_path):
        if stream_output:
            raise RuntimeError(f"worker 失败 rc={proc.returncode}；完整输出已实时打印到终端")
        raise RuntimeError(
            f"worker 失败 rc={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    with open(res_path, encoding="utf-8") as f:
        return json.load(f)


def worker_main(req_path: str, res_path: str) -> None:
    with open(req_path, encoding="utf-8") as f:
        req = WorkerRequest.from_json(f.read())
    if req.operation == "kv_tier_scan":
        from tests.benchmarks.kv_engine_scan import op_kv_tier_scan

        result = op_kv_tier_scan(req)
    elif req.operation == "eviction_matrix":
        from tests.benchmarks.eviction_matrix import op_eviction_matrix

        result = op_eviction_matrix(req)
    elif req.operation == "serving_cell":
        from tests.benchmarks.bench_serving import op_serving_cell

        result = op_serving_cell(req)
    elif req.operation == "prefix_cache_capacity":
        from tests.benchmarks.bench_prefix_cache import op_prefix_cache_capacity

        result = op_prefix_cache_capacity(req)
    elif req.operation == "prefix_cache_group":
        from tests.benchmarks.bench_prefix_cache import op_prefix_cache_group

        result = op_prefix_cache_group(req)
    elif req.operation == "paper_cell_group":
        from tests.benchmarks.paper_bench import op_paper_cell_group

        result = op_paper_cell_group(req)
    elif req.operation == "quality_eval":
        from tests.benchmarks.quality_eval import op_quality_eval

        result = op_quality_eval(req)
    elif req.operation == "retention_cell":
        from tests.benchmarks.eviction_retention import op_retention_cell

        result = op_retention_cell(req)
    elif req.operation == "hybrid_swap_cell":
        from tests.benchmarks.hybrid_swap_bench import op_hybrid_swap_cell

        result = op_hybrid_swap_cell(req)
    elif req.operation == "ppl_eval":
        from tests.benchmarks.ppl_eval import op_ppl_eval

        result = op_ppl_eval(req)
    else:
        raise ValueError(f"未知 operation：{req.operation}")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    # 由 tests.benchmarks 包路径启动，避免恢复仓库根独立入口。
    worker_main(sys.argv[1], sys.argv[2])
