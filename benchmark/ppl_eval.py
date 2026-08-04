"""固定 WikiText-2 raw test 的 teacher-forced PPL quality gate。

此 benchmark 只测 token-level next-token distribution：``cache_aware`` 经分页 KV
回读，但不经过 scheduler 的 CRITICAL pressure 状态机。因此它不是 active eviction
质量证据；该证据仍由 ``eviction_retention.py`` 提供。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = _REPO_ROOT / "data" / "wikitext"
DEFAULT_CORPUS = _DATA_DIR / "wikitext2_test.raw.txt"

# WikiText 的原始 Salesforce hosting 已迁移；此固定镜像的 zip SHA256 与
# Salesforce/wikitext 历史 download checksum 一致。数据集卡标注 CC-BY-SA-3.0/GFDL。
WIKITEXT2_DATASET_ID = "Salesforce/wikitext"
WIKITEXT2_CONFIG = "wikitext-2-raw-v1"
WIKITEXT2_SPLIT = "test"
WIKITEXT2_SOURCE_REVISION = "927b3642933080f1b0e811e2f916e14c292992f9"
WIKITEXT2_SOURCE_URL = (
    "https://huggingface.co/datasets/ggml-org/ci/resolve/"
    "927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip"
)
WIKITEXT2_SOURCE_ZIP_SHA256 = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"
WIKITEXT2_RAW_TEST_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
_FINITE_CHECK_ROWS = 64


@dataclass(frozen=True)
class PPLWindow:
    """一个有显式计分后缀的 token window。

    ``target_start`` 是局部 target token 下标；其前一 logits 行预测第一个 target，
    因而永远不为零。
    """

    token_ids: list[int]
    source_start: int
    source_end: int
    target_start: int


def build_ppl_windows(token_ids: Sequence[int], context_length: int, stride: int) -> list[PPLWindow]:
    """构造覆盖每个 target token 一次的 sliding windows。

    Args:
        token_ids: 不含自动 special token 的连续 token stream。
        context_length: 每次模型前向允许的最大输入长度。
        stride: 非首窗口最多新增的计分 target 数。

    Returns:
        以 source span 顺序排列的窗口。所有绝对 target ``[1, len(token_ids))``
        恰好出现一次。

    Raises:
        ValueError: token stream 或窗口参数不满足协议。
    """
    if len(token_ids) < 2:
        raise ValueError("token stream 至少需要 2 个 token")
    if context_length < 2:
        raise ValueError("context_length 必须 >= 2")
    if not 1 <= stride <= context_length:
        raise ValueError("stride 必须满足 1 <= stride <= context_length")

    count = len(token_ids)
    first_end = min(context_length, count)
    windows = [PPLWindow(list(token_ids[:first_end]), 0, first_end, 1)]
    next_target = first_end

    while next_target < count:
        # 一个 window 至少要留下 predictor；stride==context_length 时将每窗新
        # target 限为 context_length-1，避免静默漏掉两个 window 边界之间的 token。
        scored_count = min(stride, context_length - 1, count - next_target)
        source_start = max(0, next_target - (context_length - scored_count))
        source_end = next_target + scored_count
        target_start = next_target - source_start
        windows.append(
            PPLWindow(
                list(token_ids[source_start:source_end]),
                source_start,
                source_end,
                target_start,
            )
        )
        next_target = source_end
    return windows


def _all_finite_in_row_chunks(tensor: torch.Tensor) -> bool:
    """在固定行块内检查 finite，避免全 vocab logits 额外分配同尺寸 bool tensor。"""
    for start in range(0, tensor.shape[0], _FINITE_CHECK_ROWS):
        if not torch.isfinite(tensor[start : start + _FINITE_CHECK_ROWS]).all().item():
            return False
    return True


def window_nll(logits: torch.Tensor, window: PPLWindow) -> float:
    """计算一个窗口计分后缀的 FP32 summed NLL。"""
    if logits.ndim != 2 or logits.shape[0] != len(window.token_ids):
        raise ValueError(
            "logits 必须为 (window_tokens, vocab)，实际 shape="
            f"{tuple(logits.shape)}，window tokens={len(window.token_ids)}"
        )
    # 2048 x vocab 的整块 isfinite 会在 12 GB 卡上再申请数百 MiB，掩盖真实模型路径的显存边界。
    if not _all_finite_in_row_chunks(logits):
        raise ValueError("logits 必须全部 finite")

    target_ids = torch.tensor(window.token_ids[window.target_start :], dtype=torch.long, device=logits.device)
    prediction_start = window.target_start - 1
    if logits.shape[0] - 1 - prediction_start != target_ids.numel() or target_ids.numel() == 0:
        raise ValueError("window target 与 prediction logits 未对齐")

    total_nll = 0.0
    for start in range(0, target_ids.numel(), _FINITE_CHECK_ROWS):
        stop = min(start + _FINITE_CHECK_ROWS, target_ids.numel())
        # FP32 CE 保持数值口径；分块使 2048 x vocab 的 logits 不会额外 materialize 一份 FP32 副本。
        nll = F.cross_entropy(logits[prediction_start + start : prediction_start + stop].float(), target_ids[start:stop], reduction="sum")
        if not torch.isfinite(nll).item():
            raise ValueError("NLL 必须 finite")
        total_nll += float(nll.item())
    return total_nll


def aggregate_ppl(records: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """按计分 token 数聚合窗口 NLL，绝不平均各窗口的 PPL。"""
    total_nll = 0.0
    total_tokens = 0
    for record in records:
        nll = float(record["nll"])
        count = int(record["num_scored_tokens"])
        if not math.isfinite(nll) or count <= 0:
            raise ValueError("每个窗口的 NLL 必须 finite，且计分 token 数必须为正")
        total_nll += nll
        total_tokens += count
    if total_tokens <= 0 or not math.isfinite(total_nll):
        raise ValueError("聚合 NLL 必须 finite，且至少包含一个计分 token")
    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll)
    if not math.isfinite(ppl):
        raise ValueError("PPL 必须 finite")
    return {
        "total_nll": total_nll,
        "num_scored_tokens": total_tokens,
        "num_windows": len(records),
        "mean_nll": mean_nll,
        "ppl": ppl,
    }


def _record_span(record: Mapping[str, Any]) -> tuple[int, int, int, int]:
    return (
        int(record["source_start"]),
        int(record["source_end"]),
        int(record["target_start"]),
        int(record["num_scored_tokens"]),
    )


def _validate_complete_result(result: Mapping[str, Any], label: str) -> list[tuple[int, int, int, int]]:
    try:
        records = result["records"]
        num_windows = int(result["num_windows"])
        num_scored_tokens = int(result["num_scored_tokens"])
        total_nll = float(result["total_nll"])
        mean_nll = float(result["mean_nll"])
        ppl = float(result["ppl"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"PPL {label} 结果不完整") from exc
    if not isinstance(records, list) or not records or num_windows != len(records):
        raise ValueError(f"PPL {label} 结果不完整：records 或 num_windows 无效")
    if not all(math.isfinite(value) for value in (total_nll, mean_nll, ppl)) or ppl <= 0:
        raise ValueError(f"PPL {label} 结果不完整：聚合指标必须 finite，且 ppl 为正")

    spans = []
    record_nll = 0.0
    record_tokens = 0
    for record in records:
        try:
            nll = float(record["nll"])
            record_mean_nll = float(record["mean_nll"])
            count = int(record["num_scored_tokens"])
            spans.append(_record_span(record))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"PPL {label} 结果不完整：record 字段缺失") from exc
        if not math.isfinite(nll) or not math.isfinite(record_mean_nll) or count <= 0:
            raise ValueError(f"PPL {label} 结果不完整：record 指标必须 finite")
        if not math.isclose(record_mean_nll, nll / count, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"PPL {label} 结果不完整：record mean_nll 不一致")
        record_nll += nll
        record_tokens += count
    if record_tokens != num_scored_tokens or not math.isclose(record_nll, total_nll, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"PPL {label} 结果不完整：窗口聚合不一致")
    if not math.isclose(mean_nll, total_nll / num_scored_tokens, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"PPL {label} 结果不完整：mean_nll 不一致")
    if not math.isclose(ppl, math.exp(mean_nll), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"PPL {label} 结果不完整：ppl 不一致")
    return spans


def compare_ppl_results(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
    """校验配对协议兼容后返回 candidate 相对 reference 的差值。"""
    for name in ("dataset_fingerprint", "mode", "context_length", "stride", "cache_chunk_size", "num_scored_tokens"):
        if candidate.get(name) != reference.get(name):
            raise ValueError(f"PPL 结果不兼容：{name} 不一致")
    candidate_spans = _validate_complete_result(candidate, "候选")
    reference_spans = _validate_complete_result(reference, "reference")
    if candidate_spans != reference_spans:
        raise ValueError("PPL 结果不兼容：窗口 spans 不一致")
    return {
        "delta_mean_nll": float(candidate["mean_nll"]) - float(reference["mean_nll"]),
        "delta_ppl": float(candidate["ppl"]) - float(reference["ppl"]),
        "ppl_ratio": float(candidate["ppl"]) / float(reference["ppl"]),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_corpus(path: Path | str) -> tuple[str, str]:
    """读取 corpus，并防止默认 pinned 文件被静默替换。"""
    corpus_path = Path(path)
    if not corpus_path.is_file():
        raise ValueError(f"corpus 不存在或不是文件：{corpus_path}")
    source_sha256 = _sha256_file(corpus_path)
    if corpus_path.resolve() == DEFAULT_CORPUS.resolve() and source_sha256 != WIKITEXT2_RAW_TEST_SHA256:
        raise ValueError(
            "默认 WikiText-2 raw test SHA256 不匹配："
            f"期望 {WIKITEXT2_RAW_TEST_SHA256}，实际 {source_sha256}"
        )
    return corpus_path.read_text(encoding="utf-8"), source_sha256


def _dataset_fingerprint(token_ids: Sequence[int], windows: Sequence[PPLWindow], source_sha256: str) -> str:
    from benchmark.protocol import fingerprint_dataset

    token_digest = hashlib.sha256(json.dumps(list(token_ids), separators=(",", ":")).encode("utf-8")).hexdigest()
    return fingerprint_dataset(
        [
            {
                "source_sha256": source_sha256,
                "token_stream_sha256": token_digest,
                "windows": [
                    {
                        "source_start": window.source_start,
                        "source_end": window.source_end,
                        "target_start": window.target_start,
                    }
                    for window in windows
                ],
            }
        ]
    )


def op_ppl_eval(req: Any) -> dict[str, Any]:
    """子进程 worker：构造一份 LLM 并计算一格 PPL。"""
    from benchmark.config import RESOLVED_CONFIG_FIELDS
    from myvllm import LLM

    cfg = req.config
    mode = cfg["mode"]
    if mode not in ("fresh", "cache_aware"):
        raise ValueError(f"未知 PPL mode：{mode}")
    context_length = int(cfg["context_length"])
    stride = int(cfg["stride"])
    cache_chunk_size = int(cfg["cache_chunk_size"])
    if cache_chunk_size < 1:
        raise ValueError("cache_chunk_size 必须 >= 1")
    torch.manual_seed(int(cfg["seed"]))

    llm_kwargs = {
        "quantization": req.quantization,
        "kvcache_dtype": req.kvcache_dtype,
        "attention_backend": cfg["attention_backend"],
        "kvcache_block_size": int(cfg["kvcache_block_size"]),
        "tensor_parallel_size": 1,
        "max_num_seqs": 1,
        "max_model_len": context_length,
        "max_num_batched_tokens": context_length,
        "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
        "enable_prefix_cache": bool(cfg["enable_prefix_cache"]),
        "enforce_eager": True,
    }
    # 调用方可以显式钉死 fusion / GEMM backend。默认值里 `w8a8_producer_fusion` 是 True，
    # 需要「关闭两种 fusion」的对照必须能把它压下来，否则这条路径测的就不是它声称的配置。
    llm_kwargs.update(cfg.get("engine_kwargs") or {})
    llm = LLM(req.model_path, **llm_kwargs)
    try:
        raw_text, source_sha256 = load_corpus(cfg["corpus"])
        token_ids = llm.tokenizer.encode(raw_text, add_special_tokens=False)
        max_corpus_tokens = cfg.get("max_corpus_tokens")
        if max_corpus_tokens is not None:
            token_ids = token_ids[: int(max_corpus_tokens)]
        windows = build_ppl_windows(token_ids, context_length, stride)
        tokenizer_id = str(getattr(llm.tokenizer, "name_or_path", type(llm.tokenizer).__name__))
        dataset_fingerprint = _dataset_fingerprint(token_ids, windows, source_sha256)

        records = []
        for window in windows:
            if mode == "fresh":
                logits = llm.forward_logits(window.token_ids)
            else:
                logits = llm.forward_logits_chunked(window.token_ids, cache_chunk_size)
            nll = window_nll(logits, window)
            num_scored_tokens = len(window.token_ids) - window.target_start
            records.append(
                {
                    "source_start": window.source_start,
                    "source_end": window.source_end,
                    "target_start": window.target_start,
                    "nll": nll,
                    "mean_nll": nll / num_scored_tokens,
                    "num_scored_tokens": num_scored_tokens,
                }
            )
            del logits

        aggregate = aggregate_ppl(records)
        cell = {
            **aggregate,
            "mode": mode,
            "kv_cache_read": mode == "cache_aware",
            "context_length": context_length,
            "stride": stride,
            "cache_chunk_size": cache_chunk_size,
            "max_corpus_tokens": max_corpus_tokens,
            "actual_corpus_tokens": len(token_ids),
            "source_sha256": source_sha256,
            "dataset_fingerprint": dataset_fingerprint,
            "tokenizer": tokenizer_id,
            "records": records,
        }
        # 回填真实 Config：调用方要能核对这一格实际跑的 fusion/backend，而不是请求值。
        resolved = {name: getattr(llm.config, name) for name in RESOLVED_CONFIG_FIELDS
                    if hasattr(llm.config, name)}
        # compile 模式由 worker 进程自己回报：经 pytest 与经 benchmark 入口运行时
        # TORCH_COMPILE_DISABLE 取值不同，落盘的必须是本进程实际生效的那个。
        from benchmark.readme_fp8_worker import compile_mode, hybrid_state_allocation

        cell["hybrid_state_allocation"] = hybrid_state_allocation(llm)
        return {"cell": cell, "dataset_fingerprint": dataset_fingerprint,
                "corpus_sha256": source_sha256, "resolved_config": resolved,
                "compile_mode": compile_mode()}
    finally:
        llm.exit()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--quantization", default="none", choices=("none", "w8a8", "w8a8_fp8"))
    parser.add_argument("--kvcache-dtype", default="fp16", choices=("fp16", "int8", "int8_per_token_head", "fp8_per_token_head"))
    parser.add_argument("--attention-backend", default="triton", choices=("triton", "cuda", "flash_attn"))
    # Qwen3.5 的原精度 KV 只有 flash-attn paged decode 一条路径，且要求 block size 是 256 的
    # 倍数（见 Config.__post_init__）；默认 16 是其余模型的既有工作点，故此处必须可覆盖。
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    # 含 linear_attention 的模型（Qwen3.5）会按 enable_prefix_cache 从 cache budget 里额外扣
    # hybrid_state_cache_slots 份 GDN 检查点池（4B 上 8 槽 ≈ 396 MiB）。PPL 是单序列 teacher
    # forcing，每个 window 都 fresh 分配、不跨请求复用前缀，这份池纯属占用；在 12 GB 卡上它
    # 会挤掉输出 logits 所需的显存（Qwen3.5 vocab 248,320，2048 上下文一份就要 970 MiB）。
    parser.add_argument("--disable-prefix-cache", action="store_true")
    parser.add_argument("--mode", default="cache_aware", choices=("fresh", "cache_aware"))
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--cache-chunk-size", type=int, default=256)
    parser.add_argument("--max-corpus-tokens", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--reference-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default=None)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    try:
        build_ppl_windows([0, 1], args.context_length, args.stride)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.cache_chunk_size < 1:
        raise SystemExit("--cache-chunk-size 必须 >= 1")
    if args.max_corpus_tokens is not None and args.max_corpus_tokens < 2:
        raise SystemExit("--max-corpus-tokens 必须 >= 2")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise SystemExit("--gpu-memory-utilization 必须在 (0, 1] 内")


def _load_result(path: Path) -> Mapping[str, Any]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, Mapping):
        raise TypeError("reference JSON 必须是 object")
    return payload.get("cell", payload)


def format_report(cell: Mapping[str, Any]) -> str:
    line = (
        f"PPL mode={cell['mode']} mean_nll={cell['mean_nll']:.6f} ppl={cell['ppl']:.6f} "
        f"scored_tokens={cell['num_scored_tokens']} windows={cell['num_windows']} "
        f"kv_cache_read={cell['kv_cache_read']}"
    )
    comparison = cell.get("comparison")
    if comparison:
        line += (
            f" delta_mean_nll={comparison['delta_mean_nll']:.6f}"
            f" delta_ppl={comparison['delta_ppl']:.6f} ppl_ratio={comparison['ppl_ratio']:.6f}"
        )
    return line


def main(argv: Sequence[str] | None = None) -> int:
    from benchmark.protocol import write_result_document
    from benchmark.subprocess_quant import WorkerRequest, run_worker

    args = _parser().parse_args(argv)
    _validate_args(args)
    quantization = None if args.quantization == "none" else args.quantization
    cfg = {
        "corpus": str(args.corpus),
        "mode": args.mode,
        "context_length": args.context_length,
        "stride": args.stride,
        "cache_chunk_size": args.cache_chunk_size,
        "max_corpus_tokens": args.max_corpus_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "attention_backend": args.attention_backend,
        "kvcache_block_size": args.kvcache_block_size,
        "enable_prefix_cache": not args.disable_prefix_cache,
        "seed": args.seed,
    }
    request = WorkerRequest("ppl_eval", args.model, quantization, cfg, kvcache_dtype=args.kvcache_dtype)
    with tempfile.TemporaryDirectory() as workdir:
        worker_result = run_worker(request, workdir, stream_output=True)
    cell = worker_result["cell"]

    if args.reference_json is not None:
        cell["comparison"] = compare_ppl_results(cell, _load_result(args.reference_json))
    print(format_report(cell))

    if args.json:
        config = {
            "benchmark": "ppl_eval",
            "model": args.model,
            "quantization": quantization,
            "kvcache_dtype": args.kvcache_dtype,
            "attention_backend": args.attention_backend,
            "kvcache_block_size": args.kvcache_block_size,
            "enable_prefix_cache": not args.disable_prefix_cache,
            "mode": args.mode,
            "context_length": args.context_length,
            "stride": args.stride,
            "cache_chunk_size": args.cache_chunk_size,
            "max_corpus_tokens": args.max_corpus_tokens,
            "actual_corpus_tokens": cell["actual_corpus_tokens"],
            "corpus": str(args.corpus),
            "source_sha256": worker_result["corpus_sha256"],
            "dataset_id": WIKITEXT2_DATASET_ID if Path(args.corpus).resolve() == DEFAULT_CORPUS.resolve() else None,
            "dataset_config": WIKITEXT2_CONFIG if Path(args.corpus).resolve() == DEFAULT_CORPUS.resolve() else None,
            "dataset_split": WIKITEXT2_SPLIT if Path(args.corpus).resolve() == DEFAULT_CORPUS.resolve() else None,
            "source_url": WIKITEXT2_SOURCE_URL if Path(args.corpus).resolve() == DEFAULT_CORPUS.resolve() else None,
            "source_revision": WIKITEXT2_SOURCE_REVISION if Path(args.corpus).resolve() == DEFAULT_CORPUS.resolve() else None,
            "source_zip_sha256": WIKITEXT2_SOURCE_ZIP_SHA256
            if Path(args.corpus).resolve() == DEFAULT_CORPUS.resolve()
            else None,
            "tokenizer": cell["tokenizer"],
            "seed": args.seed,
            "enforce_eager": True,
        }
        artifact_path = args.model if quantization in ("w8a8", "w8a8_fp8") else None
        result, manifest = write_result_document(
            args.json,
            cell,
            config=config,
            artifact_path=artifact_path,
            dataset_fingerprint=worker_result["dataset_fingerprint"],
            repeats=1,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
