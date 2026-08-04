"""FP16、W8A8 与 HF 对比的子进程隔离和文件 request/result 协议。"""

import dataclasses
import json
import os
import subprocess
import sys


@dataclasses.dataclass
class WorkerRequest:
    operation: str  # "serving_cell" | "ppl_eval" | "readme_fp8_cell"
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
        [sys.executable, "-m", "benchmark.subprocess_quant", req_path, res_path],
        capture_output=not stream_output,
        text=True,
        check=False,
    )
    if not stream_output:
        # 成功路径同样保留完整诊断。只在异常消息里附输出会让正式批次的成功格
        # 无法审计 backend dispatch、容量分配与 warning，且进程退出后无法补录。
        for name, content in (("stdout.log", proc.stdout), ("stderr.log", proc.stderr)):
            with open(os.path.join(workdir, name), "w", encoding="utf-8") as handle:
                handle.write(content)
    if proc.returncode != 0 or not os.path.exists(res_path):
        if stream_output:
            raise RuntimeError(f"worker 失败 rc={proc.returncode}；完整输出已实时打印到终端")
        raise RuntimeError(
            f"worker 失败 rc={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    with open(res_path, encoding="utf-8") as f:
        result = json.load(f)
    if not stream_output:
        result["stdout"] = proc.stdout
        result["stderr"] = proc.stderr
    return result


def worker_main(req_path: str, res_path: str) -> None:
    with open(req_path, encoding="utf-8") as f:
        req = WorkerRequest.from_json(f.read())
    # 长会话的进度快照写在结果旁边：result.json 只在结束时写，中途只能靠它观察与留存。
    os.environ.setdefault("NVO_PROGRESS_PATH", os.path.join(os.path.dirname(res_path), "progress.json"))
    if req.operation == "serving_cell":
        from benchmark.bench_serving import op_serving_cell

        result = op_serving_cell(req)
    elif req.operation == "ppl_eval":
        from benchmark.ppl_eval import op_ppl_eval

        result = op_ppl_eval(req)
    elif req.operation == "readme_fp8_cell":
        from benchmark.readme_fp8_worker import op_readme_fp8_cell

        result = op_readme_fp8_cell(req)
    else:
        raise ValueError(f"未知 operation：{req.operation}")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    # 由 benchmark.workers 包路径启动，独立进程隔离测量状态。
    worker_main(sys.argv[1], sys.argv[2])
