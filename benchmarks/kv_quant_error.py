"""真实 K/V 分布上的 KV 量化误差表。

对应 `.superpowers/specs/2026-08-18-kv-quant-contract-refactor-design.md` 的 Commit 0：
该 spec §2.2 的三档误差表跑在合成分布上，只是方向性证据；本脚本在引擎真实写入 KV
cache 的张量上复测同一张表，作为整个契约重构的前提闸门（对称/非对称 > 3× 触发停止条件）。

三档 payload 均为 1 B/元素、元数据均为 4 B/(token, kv_head)，是等存储足迹对照：

    甲 asym_uint8 —— **已退役**的旧生产契约（uint8 payload + 模型 dtype
                     [scale, zero]），Commit 2b 之后 operators 里不再有这套数学，
                     为保持本表可复现，其实现冻结在本文件里；
    乙 sym_int8   —— 现生产契约，FP32 scale，spec §3.4；
    丙 fp8_e4m3   —— 提案 FP8 档，FP32 scale，spec §3.4。

三档的量化数学都写在本文件内且不再随 operators 变动：这张表是契约重构的**前提闸门**，
其数字被 `results/kv-cache/quant-error/report.md` 引用，跟着生产实现漂移会让已发布的
结论失去可复现性。

K/V 来源是 `myvllm.layers.attention.Attention` 的 forward pre-hook：拿到的就是写入核
的入参（post-RoPE K 与 V，展平 token 维 `(T, Hkv, D)`，模型 dtype），因此三档量化面对
的分布与生产路径逐元素相同。引擎自身固定跑 `kvcache_dtype="fp16"`——KV 量化误差会经
attention 输出反馈进下一层的 K/V，开着 INT8 KV 测到的就不再是"对同一份干净分布的
量化误差"，而是误差累积。

只统计 prefill。decode 每步每层只贡献 1 个 token 向量，混进来改变不了分布，却会让
"样本量"这个口径变得说不清。位置维度上因此覆盖 `[0, seq_len)`，不覆盖更长的
RoPE 位置——K 的分布随位置变化，这条写在结果的未覆盖项里。

运行（一进程一 LLM 是引擎硬约束，多档模型分多次跑）：

    .venv/bin/python -m benchmarks.kv_quant_error \\
        --model ~/huggingface/w8a8-controlled-llmc-scale-a0.8/gptq-a0.8 \\
        --quantization w8a8 --num-samples 8 --seq-len 1024 \\
        --json data/kv-quant-error/kv-quant-error-w8a8.json
"""

import argparse
import os
from collections import OrderedDict
from pathlib import Path

import torch

from benchmarks.activation_quant_analysis import fingerprint_chunks, load_corpus_chunks
from benchmarks.protocol import write_result_document
# 12GB 卡上 BF16 Qwen3-4B 权重约 7.5GB。KV 池只需装下一条 seq_len 序列，利用率不必
# 拉满；留出的余量给 hook 里的 FP32/FP64 中间量（(T, Hkv, D) 量级，几 MB）。
_GPU_MEMORY_UTILIZATION = 0.85

# spec §3.4：scale 下限与写入核的 `SCORE_EPS` 同源，是三处实现共享的单一常量。
_SCALE_EPS = 1e-6

_SCHEMES = ("asym_uint8", "sym_int8", "fp8_e4m3")


def quantize_symmetric_int8(x: torch.Tensor) -> torch.Tensor:
    """spec §3.4 的对称 INT8：FP32 scale，`floor(x/scale + 0.5)`，返回反量化结果。

    Args:
        x: `(..., head_dim)`，模型 dtype。

    Returns:
        与 `x` 同形的 FP32 反量化张量。
    """
    values = x.float()
    scale = (values.abs().amax(dim=-1) / 127.0).clamp(min=_SCALE_EPS)
    q = torch.floor(values / scale.unsqueeze(-1) + 0.5).clamp_(-128, 127)
    return q * scale.unsqueeze(-1)


def quantize_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """spec §3.4 的 FP8 E4M3：FP32 scale，转换前必须钳位（torch 对 >448 返回 NaN 而非饱和）。

    Args:
        x: `(..., head_dim)`，模型 dtype。

    Returns:
        与 `x` 同形的 FP32 反量化张量。
    """
    qmax = float(torch.finfo(torch.float8_e4m3fn).max)
    values = x.float()
    scale = (values.abs().amax(dim=-1) / qmax).clamp(min=_SCALE_EPS)
    q = (values / scale.unsqueeze(-1)).clamp_(-qmax, qmax).to(torch.float8_e4m3fn)
    return q.float() * scale.unsqueeze(-1)


def quantize_asymmetric(x: torch.Tensor) -> torch.Tensor:
    """已退役的非对称 uint8 契约，逐步复刻退役前 oracle 的全部数值卫生。

    保留的细节缺一不可，否则这一列与已发布的表对不上：先除后减求 scale（避免 BF16
    正负极值直接相减溢出 FP32）、scale/zero 先经模型 dtype 舍入再回 FP32 参与
    payload 计算、退化情形（`max == min` 或舍入后非有限）固定 `scale=1, payload=0`、
    反量化结果先落回模型 dtype。

    Args:
        x: `(..., head_dim)`，模型 dtype。

    Returns:
        与 `x` 同形的 FP32 反量化张量。
    """
    values = x.float()
    xmin = values.amin(dim=-1)
    xmax = values.amax(dim=-1)
    dynamic = xmax != xmin
    scale_fp32 = xmax / 255.0 - xmin / 255.0
    safe_scale = torch.where(dynamic, scale_fp32, torch.ones_like(scale_fp32))
    zero_fp32 = -xmin / safe_scale
    scale = safe_scale.to(x.dtype)
    zero = zero_fp32.to(x.dtype)
    invalid = (~dynamic) | (scale == 0) | ~torch.isfinite(scale) | ~torch.isfinite(zero)
    scale = torch.where(invalid, torch.ones_like(scale), scale)
    zero = torch.where(invalid, -xmin.to(x.dtype), zero)

    scale_f32 = scale.float().unsqueeze(-1)
    zero_f32 = zero.float().unsqueeze(-1)
    payload = torch.floor(values / scale_f32 + zero_f32 + 0.5).clamp_(0, 255)
    payload = torch.where(invalid.unsqueeze(-1), torch.zeros_like(payload), payload)
    return ((payload - zero_f32) * scale_f32).to(x.dtype).float()


class ErrorAccumulator:
    """按 (kind, layer) 累积平方和与分布描述量，避免把 K/V 原始张量留在显存里。

    误差用 Frobenius 口径：`rel_fro = sqrt(Σ(x-x̂)² / Σx²)`，可分解成逐 chunk 求和，
    因此不需要一次性持有全部样本。累加走 float64——几百个 chunk 的 FP32 求和会漂。
    """

    def __init__(self) -> None:
        self._cells: dict[tuple[str, int], dict[str, float]] = OrderedDict()

    def update(self, kind: str, layer: int, x: torch.Tensor) -> None:
        """x: `(T, Hkv, D)`，模型 dtype，只接受有限值。"""
        cell = self._cells.setdefault(
            (kind, layer),
            {
                "n_vectors": 0.0,
                "n_elements": 0.0,
                "sum_sq": 0.0,
                **{f"sse_{name}": 0.0 for name in _SCHEMES},
                "sum_abs_mean_over_std": 0.0,
                "sum_kurtosis": 0.0,
                "sum_amax_over_rms": 0.0,
                "n_nondegenerate": 0.0,
            },
        )
        values = x.float()
        cell["n_vectors"] += float(values.shape[0] * values.shape[1])
        cell["n_elements"] += float(values.numel())
        cell["sum_sq"] += values.double().square().sum().item()

        for name, dequantized in (
            ("asym_uint8", quantize_asymmetric(x)),
            ("sym_int8", quantize_symmetric_int8(x)),
            ("fp8_e4m3", quantize_fp8_e4m3(x)),
        ):
            error = (dequantized.double() - values.double()).square().sum().item()
            cell[f"sse_{name}"] += error

        # 分布描述量解释误差比值的来源：对称量化在非零均值上吃亏（spec §2.2），
        # FP8 在重尾上追回来。std==0 的退化向量三档都精确表示，从描述量里剔除。
        mean = values.mean(dim=-1, keepdim=True)
        centered = values - mean
        var = centered.square().mean(dim=-1)
        std = var.sqrt()
        alive = std > 0
        n_alive = int(alive.sum().item())
        if n_alive:
            cell["n_nondegenerate"] += float(n_alive)
            cell["sum_abs_mean_over_std"] += (
                (mean.squeeze(-1).abs() / std)[alive].double().sum().item()
            )
            kurtosis = centered.square().square().mean(dim=-1) / var.square()
            cell["sum_kurtosis"] += kurtosis[alive].double().sum().item()
            rms = values.square().mean(dim=-1).sqrt()
            cell["sum_amax_over_rms"] += (
                (values.abs().amax(dim=-1) / rms)[alive].double().sum().item()
            )

    def rows(self) -> list[dict]:
        """逐 (kind, layer) 展开成结果行，附全模型聚合行（`layer=-1`）。"""
        totals: dict[str, dict[str, float]] = {}
        for (kind, _), cell in self._cells.items():
            bucket = totals.setdefault(kind, {key: 0.0 for key in cell})
            for key, value in cell.items():
                bucket[key] += value

        rows = [
            _row(kind, layer, cell) for (kind, layer), cell in sorted(self._cells.items())
        ]
        rows.extend(_row(kind, -1, cell) for kind, cell in sorted(totals.items()))
        return rows


def _row(kind: str, layer: int, cell: dict[str, float]) -> dict:
    sum_sq = cell["sum_sq"]
    row: dict = {
        "kind": kind,
        "layer": layer,
        "n_vectors": int(cell["n_vectors"]),
        "n_elements": int(cell["n_elements"]),
        "rms": (sum_sq / cell["n_elements"]) ** 0.5 if cell["n_elements"] else 0.0,
    }
    for name in _SCHEMES:
        row[f"rel_fro_{name}"] = (cell[f"sse_{name}"] / sum_sq) ** 0.5 if sum_sq else 0.0
    base = row["rel_fro_asym_uint8"]
    for name in ("sym_int8", "fp8_e4m3"):
        row[f"ratio_{name}"] = row[f"rel_fro_{name}"] / base if base else float("inf")
    alive = cell["n_nondegenerate"]
    row["abs_mean_over_std"] = cell["sum_abs_mean_over_std"] / alive if alive else 0.0
    row["kurtosis"] = cell["sum_kurtosis"] / alive if alive else 0.0
    row["amax_over_rms"] = cell["sum_amax_over_rms"] / alive if alive else 0.0
    return row


def attach_hooks(model, accumulator: ErrorAccumulator) -> list:
    """给每个 `Attention` 模块挂 forward pre-hook，按 `named_modules` 顺序编层号。"""
    from myvllm.layers.attention import Attention
    from myvllm.utils.context import get_context

    handles = []
    attentions = [m for _, m in model.named_modules() if isinstance(m, Attention)]
    if not attentions:
        raise RuntimeError("模型里没有找到 Attention 模块，hook 无处可挂")
    for layer, module in enumerate(attentions):

        def hook(_module, args, layer=layer):
            if not get_context().is_prefill:
                return None
            _q, k, v = args
            accumulator.update("k", layer, k)
            accumulator.update("v", layer, v)
            return None

        handles.append(module.register_forward_pre_hook(hook))
    return handles


def format_table(rows: list[dict], gate: float) -> str:
    """全模型聚合行的对照表；逐层明细留在 JSON 里。"""
    lines = [
        "",
        f"{'kind':<5} {'层':>4} {'向量数':>10} {'非对称':>10} {'对称int8':>10} "
        f"{'FP8':>10} {'对称/非对称':>11} {'FP8/非对称':>10} {'|均值|/σ':>9} {'峰度':>7}",
    ]
    for row in rows:
        if row["layer"] != -1:
            continue
        lines.append(
            f"{row['kind']:<5} {'全部':>4} {row['n_vectors']:>10d} "
            f"{row['rel_fro_asym_uint8']:>10.5f} {row['rel_fro_sym_int8']:>10.5f} "
            f"{row['rel_fro_fp8_e4m3']:>10.5f} {row['ratio_sym_int8']:>11.2f} "
            f"{row['ratio_fp8_e4m3']:>10.2f} {row['abs_mean_over_std']:>9.3f} "
            f"{row['kurtosis']:>7.2f}"
        )
    worst = max(rows, key=lambda r: r["ratio_sym_int8"])
    lines.append("")
    lines.append(
        f"# 最差层：kind={worst['kind']} layer={worst['layer']} "
        f"对称/非对称={worst['ratio_sym_int8']:.2f}"
    )
    globals_ = [r for r in rows if r["layer"] == -1]
    verdict = max(r["ratio_sym_int8"] for r in globals_)
    lines.append(
        f"# 闸门（spec §11）：全模型对称/非对称 {verdict:.2f} vs 阈值 {gate:.1f} → "
        f"{'PASS' if verdict <= gate else 'FAIL'}"
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="模型或 compressed-tensors 产物目录")
    parser.add_argument("--quantization", default=None, help="None | int8 | w8a8 | w4a16")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--split", default="test", help="wikitext-2 划分，默认评估侧 test")
    parser.add_argument("--gate", type=float, default=3.0, help="spec §11 的停止条件阈值")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from myvllm import LLM, SamplingParams

    model_path = Path(os.path.expanduser(args.model))
    if not model_path.is_dir():
        raise SystemExit(f"模型路径不存在: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    chunks = load_corpus_chunks(tokenizer, args.num_samples, args.seq_len, split=args.split)
    dataset_fingerprint = fingerprint_chunks(chunks)

    llm = LLM(
        str(model_path),
        enforce_eager=True,
        tensor_parallel_size=1,
        quantization=args.quantization,
        kvcache_dtype="fp16",
        gpu_memory_utilization=_GPU_MEMORY_UTILIZATION,
        max_model_len=args.seq_len + 16,
    )
    model = llm.model_runner.model
    accumulator = ErrorAccumulator()
    handles = attach_hooks(model, accumulator)
    try:
        llm.generate(chunks, SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
    finally:
        for handle in handles:
            handle.remove()

    rows = accumulator.rows()
    print(f"# 模型 {model_path} quantization={args.quantization} dtype={next(model.parameters()).dtype}")
    print(f"# 样本 {args.num_samples} × {args.seq_len} token（wikitext-2 {args.split}），"
          f"指纹 {dataset_fingerprint[:16]}")
    print(format_table(rows, args.gate))

    if args.json:
        result, manifest = write_result_document(
            args.json,
            rows,
            config={
                "benchmark": "kv_quant_error",
                "model": str(model_path),
                "quantization": args.quantization,
                "kvcache_dtype": "fp16",
                "num_samples": args.num_samples,
                "seq_len": args.seq_len,
                "split": args.split,
                "schemes": list(_SCHEMES),
                "scale_eps": _SCALE_EPS,
                "gate": args.gate,
            },
            artifact_path=model_path if args.quantization == "w8a8" else None,
            dataset_fingerprint=dataset_fingerprint,
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
