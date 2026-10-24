"""MTP FP8 Draft Head A/B：固定 FP8 权重和 scale，对照 GEMM→Argmax 与 CuTe 融合。"""

import argparse
import random
import statistics
from copy import copy
from pathlib import Path

import torch

from benchmark.mtp_gemm_sm89_bench import capture, timings
from benchmark.protocol import fingerprint_dataset, write_result_document
from myvllm.layers.draft_head import DraftLMHead
from operators.gemm.fp8.cute import fp8_gemm, fp8_gemm_argmax
from operators.gemm.fp8.cute.argmax import _fused_plan
from operators.gemm.fp8.cute.kernel import _default_version, _plan
from operators.quant.cuda import fp8_quant_per_token

_INPUTS = 8


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def _measure(paths, inputs, steps, rounds, rng):
    # 先用已预热的实际入口做正确性检查；错误格落盘，不输出可能误导的加速比。
    expected, checked_ids = [], 0
    failures, graphs = {}, {}
    for name, fn in paths.items():
        if name == "cute_fused" and "separate" not in graphs:
            failures[name] = "缺少可比较的 FP8 baseline"
            continue
        try:
            outputs = [fn(x) for x in inputs]
            if name == "separate":
                expected = outputs
            else:
                checked_ids = sum(t.numel() for t in expected)
                mismatches = sum(int((got != ref).sum().item()) for got, ref in zip(outputs, expected, strict=True))
                if mismatches:
                    failures[name] = f"{mismatches}/{checked_ids} token ID 不同"
                    continue
            graphs[name] = capture(fn, (inputs[i % len(inputs)] for i in range(steps)))
        except (RuntimeError, ValueError) as exc:
            failures[name] = str(exc)
    samples = timings(graphs, steps, rounds, rng) if graphs else {}
    return {
        "samples_us": samples,
        "p50_us": {name: statistics.median(vals) for name, vals in samples.items()},
        "p95_us": {name: statistics.quantiles(vals, n=20, method="inclusive")[18] if len(vals) > 1 else vals[0]
                   for name, vals in samples.items()},
        "checked_ids": checked_ids,
        "failures": failures,
    }


def _measure_batch(head, fused, hidden, args, rng):
    # kernel 口径不含激活量化；head 口径用 serving 入口，包含同一个 FP8 量化 kernel。
    def separate_kernel(x):
        a, sa = x
        scores = fp8_gemm(a, head.weight, sa, head.weight_scale, out_dtype=torch.bfloat16)
        return scores[:, :head.vocab_size].argmax(dim=-1)

    kernel_paths = {"separate": separate_kernel}
    head_paths = {"separate": head.argmax}
    if fused is not None:
        def fused_kernel(x):
            a, sa = x
            return fp8_gemm_argmax(a, head.weight, sa, head.weight_scale, valid_n=head.vocab_size)

        kernel_paths["cute_fused"] = fused_kernel
        head_paths["cute_fused"] = fused.argmax
    prequantized = [fp8_quant_per_token(x) for x in hidden]
    kernel = _measure(kernel_paths, prequantized, args.steps, args.rounds, rng)
    draft_head = _measure(head_paths, hidden, args.steps, args.rounds, rng)
    return {"gemm_argmax": kernel, "draft_head": draft_head}


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hidden-size", type=_positive, default=4096)
    parser.add_argument("--vocab", nargs="+", type=_positive, default=[248320])
    parser.add_argument("--batches", nargs="+", type=_positive, default=[1, 8, 16])
    parser.add_argument("--steps", type=_positive, default=24, help="每次 Graph replay 内的算子调用数")
    parser.add_argument("--rounds", type=_positive, default=21, help="交错测量的轮数")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.hidden_size % 16:
        parser.error("--hidden-size 必须能被 16 整除")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        parser.error("FP8 baseline 需要 SM89 或更新的 GPU")
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        parser.error("输出文件已存在")

    index = torch.cuda.current_device()
    use_fused = torch.cuda.get_device_capability(index) in {(8, 9), (12, 0)}
    version = _default_version(index)
    rng = random.Random(args.seed)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    config = vars(args) | {"out": str(args.out), "precision": "fp8_w8a8", "measure": "alternating_cuda_graph",
                           "weights": "seeded_synthetic_bf16", "activation_inputs": _INPUTS}
    fingerprint = fingerprint_dataset([{"seed": args.seed, "hidden_size": args.hidden_size, "vocab": args.vocab,
                                        "batches": args.batches, "inputs_per_batch": _INPUTS}])
    rows = []
    failures = False
    for vocab in args.vocab:
        weight = torch.randn(vocab, args.hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen)
        head = DraftLMHead(weight, None, quantization="fp8")
        del weight
        fused = None
        if use_fused:
            # 两臂共用同一份权重和 scale（地址也相同），避免两份头对 L2 驻留或显存造成干扰。
            fused = copy(head)
            fused.backend = "cute_fused"
        for m in args.batches:
            hidden = [torch.randn(m, args.hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen)
                      for _ in range(_INPUTS)]
            tile, _, splits, _, _ = _plan(m, head.weight.size(0), args.hidden_size, None, version, None, index)
            row = {"m": m, "n": vocab, "k": args.hidden_size, "padded_n": head.weight.size(0),
                   "fp8_weight_bytes": head.weight.nbytes, "gemm_version": version, "tile": tile, "splits": splits,
                   "fused_skip": None if use_fused else "cute_fused 需要 SM89 或 SM120"}
            if use_fused:
                fused_tile, _, fused_splits, _, _ = _fused_plan(
                    m, head.weight.size(0), args.hidden_size, None, version, None, index,
                )
                row.update(fused_tile=fused_tile, fused_splits=fused_splits)
            row.update(_measure_batch(head, fused, hidden, args, rng))
            for phase in ("gemm_argmax", "draft_head"):
                failures |= bool(row[phase]["failures"])
                print((m, vocab, args.hidden_size), phase, "p50/p95 us", row[phase]["p50_us"], row[phase]["p95_us"],
                      row[phase]["failures"] or row["fused_skip"] or "", flush=True)
            rows.append(row)
            write_result_document(args.out, rows, config=config, dataset_fingerprint=fingerprint,
                                  warmup=1, repeats=args.rounds)
        del head, fused
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
