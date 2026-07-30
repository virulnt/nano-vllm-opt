"""目标卡环境门禁：记录 GPU 身份与传输带宽，并核对 27B 批次依赖的执行路径可用。

只读检查，不改配置。任何一项失败都以非零退出，不降级继续：27B 批次的可比性依赖
同一张卡、同一套依赖，换卡或缺依赖后的结果不能与之前的格混用。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NVSMI_FIELDS = ("name", "uuid", "driver_version", "memory.total", "clocks.max.sm", "clocks.sm",
                 "pcie.link.gen.current", "pcie.link.width.current", "persistence_mode")


def gpu_identity() -> list[dict]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(_NVSMI_FIELDS)}", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    ).stdout
    return [dict(zip(_NVSMI_FIELDS, (item.strip() for item in line.split(","))))
            for line in out.strip().splitlines()]


def pinned_bandwidth(size_bytes: int, repeats: int) -> dict:
    """pinned host ↔ device 拷贝带宽；swap 与 host 检查点层的搬运上限由它决定。"""
    import torch

    host = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
    device = torch.empty(size_bytes, dtype=torch.uint8, device="cuda")
    result = {}
    for name, dst, src in (("h2d", device, host), ("d2h", host, device)):
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(repeats):
            start.record()
            dst.copy_(src, non_blocking=True)
            end.record()
            end.synchronize()
            samples.append(size_bytes / (start.elapsed_time(end) / 1e3) / 1e9)
        result[f"{name}_gb_s"] = {"median": sorted(samples)[len(samples) // 2],
                                  "min": min(samples), "max": max(samples)}
    return result


def flash_attn_bf16_check(num_heads: int, num_kv_heads: int, head_dim: int, block_size: int) -> dict:
    """BF16 KV 路径（表 A 的 BF16 臂）依赖 flash-attn 的 varlen prefill 与 paged decode。

    按引擎的调用形状各跑一次并与 SDPA 对拍；sm_120 上 flash-attn 的构建是否覆盖
    head_dim=256 只有实际跑一次才知道。
    """
    import flash_attn
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    seqlen = 2 * block_size + 17
    scale = head_dim ** -0.5
    q = torch.randn(seqlen, num_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(seqlen, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    cu = torch.tensor([0, seqlen], dtype=torch.int32, device="cuda")
    out = flash_attn.flash_attn_varlen_func(q, k, v, max_seqlen_q=seqlen, cu_seqlens_q=cu,
                                            max_seqlen_k=seqlen, cu_seqlens_k=cu,
                                            softmax_scale=scale, causal=True)
    groups = num_heads // num_kv_heads
    ref = F.scaled_dot_product_attention(
        q.transpose(0, 1).float(), k.repeat_interleave(groups, 1).transpose(0, 1).float(),
        v.repeat_interleave(groups, 1).transpose(0, 1).float(), is_causal=True, scale=scale,
    ).transpose(0, 1)
    prefill_err = (out.float() - ref).abs().max().item()

    num_blocks = (seqlen + block_size - 1) // block_size
    k_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim,
                          dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    k_cache.view(-1, num_kv_heads, head_dim)[:seqlen] = k
    v_cache.view(-1, num_kv_heads, head_dim)[:seqlen] = v
    block_table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").unsqueeze(0)
    decode = flash_attn.flash_attn_with_kvcache(
        q[-1:].unsqueeze(0), k_cache, v_cache,
        cache_seqlens=torch.tensor([seqlen], dtype=torch.int32, device="cuda"),
        block_table=block_table, softmax_scale=scale, causal=True,
    ).squeeze(0)
    decode_err = (decode.float() - ref[-1:]).abs().max().item()
    return {"flash_attn_version": getattr(flash_attn, "__version__", "?"),
            "shape": {"heads": num_heads, "kv_heads": num_kv_heads, "head_dim": head_dim,
                      "block_size": block_size, "seqlen": seqlen},
            "prefill_max_abs_err": prefill_err, "decode_max_abs_err": decode_err}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_identity(config_path: Path) -> dict:
    """模型、trace 与语料都不入库；运行前逐项核对存在性与冻结的 sha256。"""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    report: dict = {"models": {}, "errors": []}
    for key, model in config["models"].items():
        path = Path(model).expanduser()
        entry = {"path": str(path), "exists": path.is_dir()}
        if key == "fp8_model":
            manifest = path / "artifact_manifest.json"
            entry["artifact_manifest"] = manifest.is_file()
            if not manifest.is_file():
                report["errors"].append(f"{key} 缺 artifact_manifest.json，loader 会拒载")
        if not entry["exists"]:
            report["errors"].append(f"{key} 模型目录不存在：{path}")
        report["models"][key] = entry
    t2 = config["matrix"].get("table2", {}).get("workload", {})
    if t2:
        trace = _REPO_ROOT / t2["trace_path"]
        actual = file_sha256(trace) if trace.is_file() else None
        report["trace"] = {"path": str(trace), "sha256": actual}
        if actual != t2["trace_sha256"]:
            report["errors"].append(f"trace 缺失或 sha256 不符：{actual}")
    ppl = config["matrix"].get("tableA_ppl", {}).get("workload", {})
    if ppl:
        corpus = _REPO_ROOT / ppl["corpus"]
        report["corpus"] = {"path": str(corpus),
                            "sha256": file_sha256(corpus) if corpus.is_file() else None}
        if not corpus.is_file():
            report["errors"].append(f"PPL 语料缺失：{corpus}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmark/readme-27b.json")
    parser.add_argument("--out", required=True, help="检查结果 JSON")
    parser.add_argument("--expect-capability", default="12.0", help="目标卡 compute capability")
    parser.add_argument("--bandwidth-mib", type=int, default=1024)
    parser.add_argument("--num-heads", type=int, default=24)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=256)
    args = parser.parse_args(argv)

    import torch

    errors: list[str] = []
    report: dict = {"gpus": gpu_identity()}
    if not torch.cuda.is_available():
        errors.append("torch 看不到 CUDA 设备")
    else:
        props = torch.cuda.get_device_properties(0)
        capability = f"{props.major}.{props.minor}"
        report["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                           "device": props.name, "capability": capability,
                           "sm_count": props.multi_processor_count,
                           "total_memory_gib": props.total_memory / 2**30}
        if capability != args.expect_capability:
            errors.append(f"compute capability {capability} ≠ 期望 {args.expect_capability}")
        report["pinned_bandwidth"] = pinned_bandwidth(args.bandwidth_mib << 20, repeats=10)
        try:
            report["flash_attn_bf16"] = flash_attn_bf16_check(
                args.num_heads, args.num_kv_heads, args.head_dim, block_size=256)
            # BF16 输入、FP32 累加对拍 SDPA；超过 BF16 舍入量级说明 kernel 选错或构建不覆盖。
            for key in ("prefill_max_abs_err", "decode_max_abs_err"):
                if report["flash_attn_bf16"][key] > 2e-2:
                    errors.append(f"flash-attn {key}={report['flash_attn_bf16'][key]:.3g} 超出 BF16 容差")
        except Exception as exc:  # 记录原始异常，门禁照样失败。
            errors.append(f"flash-attn BF16 路径不可用：{exc!r}")
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    report["ulimit_memlock"] = {"soft": soft, "hard": hard}
    report["inputs"] = input_identity(_REPO_ROOT / args.config)
    errors += report["inputs"].pop("errors")
    report["errors"] = errors
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
