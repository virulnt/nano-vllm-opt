"""T=1、BF16 pooled Raw 对照。只测固定 slot 稳态，不含布局转换、JIT 或 epilogue。"""

import argparse
import math
import statistics
from importlib.metadata import version
from pathlib import Path

import torch

from benchmark.protocol import fingerprint_dataset, write_result_document
from operators.recurrent.gdn.cute import gdn_decode_core_packed


def make_inputs(batch, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed + batch)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=rng, device="cuda", dtype=dtype)

    slots = 1 + torch.randperm(2 * batch, generator=rng, device="cuda")[:batch]
    return (rand(batch, 8192), rand(batch, 64), rand(32, dtype=torch.float32), rand(32),
            rand(2 * batch + 1, 32, 128, 128), slots)


def reference(inputs):
    mixed, ba, a_log, bias, initial, slots = inputs
    q, k, v = (x.reshape(len(slots), -1, 128).float() for x in mixed.split((2048, 2048, 4096), -1))
    b, a = ba.float().chunk(2, -1)

    def normalize(x):
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(2, dim=1)

    decay = torch.exp(-a_log.exp() * torch.nn.functional.softplus(a + bias.float()))
    state = initial[slots].float() * decay[:, :, None, None]
    k = normalize(k).unsqueeze(-1)
    delta = b.sigmoid().bfloat16().float().unsqueeze(-1) * (v - (state * k).sum(-2))
    state = state + k * delta.unsqueeze(-2)
    raw = ((normalize(q) * 128**-0.5).unsqueeze(-1) * state).sum(-2)
    return raw.bfloat16(), state.bfloat16()


def make_arm(inputs, tile):
    mixed, ba, a_log, bias, initial, slots = inputs
    batch = len(slots)
    out = torch.empty((batch, 32, 128), device="cuda", dtype=torch.bfloat16)
    if tile != 0:
        pool = initial.clone()

        def run():
            gdn_decode_core_packed(mixed, ba, a_log, bias, pool, slots, out=out, v_tile=tile)
    else:
        from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

        q, k, v = (x.reshape(batch, 1, -1, 128).contiguous() for x in mixed.split((2048, 2048, 4096), -1))
        b, a = (x.reshape(batch, 1, 32).contiguous() for x in ba.chunk(2, -1))
        fi_pool = initial.transpose(-2, -1).contiguous()
        pool = fi_pool.transpose(-2, -1)
        fi_out, indices = out.unsqueeze(1), slots.int()

        def run():
            gated_delta_rule_decode_pretranspose(q, k, v, None, a_log, a, bias, b, output=fi_out,
                                                 scale=128**-0.5, use_qk_l2norm=True, initial_state=fi_pool,
                                                 initial_state_indices=indices, backend="flashinfer")
    return run, pool, out


def errors(actual, target):
    diff = actual.float() - target.float()
    return {"relative_l2": finite_metric((diff.norm() / target.float().norm().clamp_min(1e-12)).item()),
            "max_abs": finite_metric(diff.abs().max().item())}


def finite_metric(value):
    # JSON 不能表示 NaN/Inf；失败行仍必须能落盘。
    return value if math.isfinite(value) else None


def measure(batch, args):
    inputs = make_inputs(batch, args.seed)
    initial, slots = inputs[-2:]
    expected_out, expected_rows = reference(inputs)
    untouched = torch.ones(len(initial), device="cuda", dtype=torch.bool)
    untouched[slots] = False
    arms, rows = [], []
    tiles = [None] if args.dispatch_only else [128, 64, 32]
    for tile in tiles + ([0] if args.flashinfer else []):
        name = "cute_auto" if tile is None else f"cute_v{tile}" if tile else "flashinfer_pooled"
        row = {"B": batch, "T": 1, "backend": name, "status": "ok",
               "state_layout": "KV" if tile != 0 else "VK", "samples_us_per_step": []}
        rows.append(row)
        try:
            run, pool, out = make_arm(inputs, tile)
            run()
            torch.cuda.synchronize()
            row["output_error"], row["state_error"] = errors(out, expected_out), errors(pool[slots], expected_rows)
            within_tol = all((err := row[key]["relative_l2"]) is not None and err < 0.02
                             for key in ("state_error", "output_error"))
            if not (torch.equal(pool[untouched], initial[untouched]) and within_tol):
                row.update(status="error", error="一步正确性检查失败")
                continue
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                run()
                torch.cuda.synchronize()
            row["gpu_events"] = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.steps):
                    run()
            graph.replay()
            torch.cuda.synchronize()
            # 保留 closure 中的设备输入，直到最后一次 graph replay 完成。
            reset = initial if tile != 0 else initial.transpose(-1, -2).contiguous().transpose(-1, -2)
            arms.append((run, graph, pool, reset, row))
        except (RuntimeError, ValueError) as exc:
            row.update(status="error", error=str(exc))
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for r in range(args.rounds):
        for j in range(len(arms)):
            _, graph, pool, reset, row = arms[(r + j) % len(arms)]
            if row["status"] != "ok":
                continue
            try:
                pool.copy_(reset)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                row["samples_us_per_step"].append(start.elapsed_time(end) * 1000 / args.steps)
            except RuntimeError as exc:
                row.update(status="error", error=str(exc))
    for row in rows:
        if row["status"] == "ok":
            row["median_us_per_step"] = statistics.median(row["samples_us_per_step"])
            print(f"B={batch} {row['backend']}: {row['median_us_per_step']:.2f} us")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dispatch-only", action="store_true", help="只测默认 CuTe 分派，不按结果挑 tile")
    parser.add_argument("--flashinfer", action="store_true", help="比较本机支持的 FlashInfer pooled BF16 入口")
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        parser.error("结果或 manifest 已存在")
    if min(args.steps, args.rounds, *args.batches) <= 0:
        parser.error("steps、rounds 和 batch 必须为正")
    config = dict(vars(args), out=str(args.out), cute_dsl=version("nvidia-cutlass-dsl"),
                  scope="one_layer_raw", cache_mode="fixed_slots", graph=True)
    if args.flashinfer:
        config["flashinfer_version"] = version("flashinfer-python")
        sm = torch.cuda.get_device_capability()
        if not ((config["flashinfer_version"] == "0.7.5" and sm >= (9, 0))
                or (config["flashinfer_version"] == "0.7.3" and sm == (8, 9))):
            parser.error("FlashInfer 对照要求 0.7.3 / SM89 或 0.7.5 / SM90+")
    fingerprint = fingerprint_dataset({"generator": "gdn-cute-raw-v1", "seed": args.seed + b, "batch": b}
                                      for b in args.batches)
    rows = []
    for batch in args.batches:
        rows.extend(measure(batch, args))
        write_result_document(args.out, {"rows": rows}, config=config, repeats=args.rounds,
                              dataset_fingerprint=fingerprint)
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit(f"存在失败格，详见 {args.out}")


if __name__ == "__main__":
    main()
