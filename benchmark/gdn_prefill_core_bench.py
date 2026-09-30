"""GDN 预填充分块递归冷 L2 微基准；FlashInfer 的 kernel / 状态编解码全链路。"""

import argparse
import hashlib
import json
import statistics
from itertools import accumulate
from pathlib import Path

import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk

from operators.recurrent.gdn.cuda import checkpoint_quantize_state
from operators.recurrent.gdn.export_slot import build_export_slot
from operators.recurrent.gdn.flashinfer_chunk import build_flashinfer_export_plan, chunk_gated_delta_rule_flashinfer


def execution_source_hashes():
    """固定执行路径文件的 SHA；不把两个不同基准脚本自身混进共同执行路径摘要。"""
    root = Path(__file__).resolve().parents[1]
    paths = (
        "operators/recurrent/gdn/flashinfer_chunk.py",
        "operators/recurrent/gdn/cuda/checkpoint_quant.cu",
        "operators/recurrent/gdn/cuda/gated_rmsnorm_quant.cu",
        "operators/recurrent/gdn/cuda/kernel.py",
        "operators/recurrent/gdn/cuda/__init__.py",
        "operators/recurrent/gdn/cuda/causal_conv_prefill.cu",
        "operators/recurrent/gdn/cuda/fp8_state_codec.cuh",
        "operators/kv/cuda/kv_quant_policy.cuh",
        "myvllm/models/qwen3_5.py", "myvllm/config.py", "myvllm/preflight.py",
        "myvllm/engine/model_runner.py", "myvllm/engine/runtime_backends.py",
    )
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}
    return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def measure(fn, flush, repeats, *, capture=True, prepare=None, samples=None):
    """两种范围都以 graph 内 external events 计时，冷 L2 清零留在计时区间外。"""
    for _ in range(3):
        if prepare is not None:
            prepare()
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True, external=capture)
    end = torch.cuda.Event(enable_timing=True, external=capture)
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            start.record()
            result = fn()
            end.record()
        replay = graph.replay
    else:
        replay = fn
        result = None
    values = []
    for _ in range(repeats):
        # 池写回是被测行为，但下一样本的初态必须相同；复位在冷 L2 清零及计时区间之前。
        if prepare is not None:
            prepare()
        flush.zero_()
        if not capture:
            start.record()
        replay()
        if not capture:
            end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000)
    if samples is not None:
        samples.extend(values)
    return statistics.median(values), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--state-dtype", choices=("fp8",), default="fp8")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--ncu-range", action="store_true")
    parser.add_argument("--unaligned", action="store_true", help="各序列长度减去 3*n+7，覆盖不齐长度")
    parser.add_argument("--output", type=str)
    parser.add_argument("--native-gva", action="store_true")
    parser.add_argument("--prebuilt-metadata", action="store_true", default=True, help="兼容旧命令，现始终复用 runner 元数据")
    parser.add_argument("--reuse-buffers", action="store_true", default=True, help="兼容旧命令，现始终复用生产工作区")
    parser.add_argument("--raw-gates", action="store_true")
    parser.add_argument("--external-gates", action="store_true")
    parser.add_argument("--export-mode", choices=("dense", "sparse", "production"), default="dense")
    parser.add_argument("--scope", choices=("all", "kernel", "full_chain"), default="all")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--use-cp", choices=("auto", "off"), default="auto",
                        help="无导出调用的 FlashInfer CP 选择；有导出时 FlashInfer 只支持非 CP")
    args = parser.parse_args()
    source = execution_source_hashes()
    if args.length < 65:
        parser.error("有导出对照要求 length >= 65")
    torch.manual_seed(905)
    lengths = [args.length - (3 * n + 7 if args.unaligned else 0) for n in range(args.batch)]
    if min(lengths) < 65:
        parser.error("每条序列必须至少 65 token")
    total, h, d = sum(lengths), args.heads, args.dim
    q, k, v = [torch.randn(1, total, h, d, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    g = -torch.rand(1, total, h, device="cuda") * 0.15
    beta = torch.rand_like(g)
    native_q, native_k = q[:, :, ::2].contiguous(), k[:, :, ::2].contiguous()
    if args.native_gva:
        q, k = native_q.repeat_interleave(2, dim=2), native_k.repeat_interleave(2, dim=2)
    raw_g = torch.randn_like(g)
    raw_beta = torch.randn_like(beta)
    a_log, dt_bias = torch.randn(h, device="cuda"), torch.randn(h, device="cuda")
    if args.raw_gates or args.external_gates:
        g = -a_log.exp() * torch.nn.functional.softplus(raw_g + dt_bias)
        beta = raw_beta.sigmoid()
    state = torch.randn(args.batch, h, d, d, device="cuda") * 0.1
    cu_host = list(accumulate(lengths, initial=0))
    cu = torch.tensor(cu_host, dtype=torch.int64, device="cuda")
    payload_dtype = torch.float8_e4m3fn
    active = torch.empty_like(state, dtype=payload_dtype)
    active_scale = torch.empty(args.batch, h, d, device="cuda")
    checkpoint_quantize_state(state, active, active_scale)
    seed_active, seed_active_scale = active.clone(), active_scale.clone()

    def reset_active():
        active.copy_(seed_active)
        active_scale.copy_(seed_active_scale)

    counts = [(length + 63) // 64 for length in lengths]
    offsets = list(accumulate(counts, initial=0))
    if args.export_mode == "production":
        # 生产每序列每步至多三个候选；这里覆盖早段、中段和尾段，不把 64-token 合法网格误当导出频率。
        positions = [sorted({256, length // 2 // 256 * 256, (length - 1) // 256 * 256} - {0})
                     for length in lengths]
        if any(any(p >= length for p in points) for length, points in zip(lengths, positions, strict=True)):
            parser.error("production 档要求每序列长度大于 256")
        selected_blocks = [offsets[n] + p // 64 for n, points in enumerate(positions) for p in points]
    else:
        selected_blocks = [offsets[n] + c for n in range(args.batch) for c in range(1, counts[n])
                           if args.export_mode == "dense" or c == counts[n] - 1]
    pairs = [(block, row) for row, block in enumerate(selected_blocks)]
    block_to_row = dict(pairs)
    slot = build_export_slot(offsets[-1], pairs, len(pairs), q.device)
    rows = torch.arange(len(pairs), dtype=torch.int64, device="cuda")
    export_pool = torch.empty(len(pairs), h, d, d, device="cuda", dtype=payload_dtype)
    export_scale = torch.empty(len(pairs), h, d, device="cuda")
    fi_state = state.transpose(-1, -2).contiguous()
    fi_final = torch.empty_like(fi_state)
    # 纯 kernel 不含布局与量化；FlashInfer 用本地块前一块尾映射检查点。
    checkpoint_indices = [
        block_to_row.get(offsets[n] + c, -1) if c < counts[n] else -1
        for n, length in enumerate(lengths)
        for c in range(1, length // 64 + 1)
    ]
    fi_cp = torch.empty(len(pairs), h, d, d, device="cuda")
    fi_cp_starts = torch.tensor(list(accumulate((length // 64 for length in lengths), initial=0)), dtype=torch.int32, device="cuda")
    fi_cp_indices = torch.tensor(checkpoint_indices, dtype=torch.int32, device="cuda")
    # runner 在 host 已知映射时跨层复用计划；graph 捕获不能把排序/动态 nonzero 混进计时。
    plan = build_flashinfer_export_plan(lengths, pairs, q.device)
    workspace = {}
    active_rows = torch.arange(args.batch, dtype=torch.int64, device="cuda")
    fi_q, fi_k = (native_q, native_k) if args.native_gva else (q, k)
    gate_kwargs = (
        {"use_gate_in_kernel": True, "A_log": a_log, "dt_bias": dt_bias, "beta_is_logit": True}
        if args.raw_gates
        else {}
    )

    def kernel(backend, export):
        gate, update = g, beta
        if args.external_gates:
            gate = -a_log.exp() * torch.nn.functional.softplus(raw_g + dt_bias)
            update = raw_beta.sigmoid()
        kwargs = (
            {
                "state_checkpoints": fi_cp,
                "checkpoint_cu_starts": fi_cp_starts,
                "checkpoint_every_n_tokens": 64,
                "checkpoint_state_indices": fi_cp_indices,
            }
            if export
            else {}
        )
        return fi_chunk(
            fi_q[0],
            fi_k[0],
            v[0],
            g=raw_g[0] if args.raw_gates else gate[0],
            beta=raw_beta[0] if args.raw_gates else update[0],
            initial_state=fi_state,
            output_state=fi_final,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_host,
            gate_domain="log",
            use_cp=False if export or args.use_cp == "off" else "auto",
            backend="flashinfer",
            use_qk_l2norm_in_kernel=True,
            **gate_kwargs,
            **kwargs,
        )

    def full_chain(backend, export):
        gate, update = g, beta
        if args.external_gates:
            gate = -a_log.exp() * torch.nn.functional.softplus(raw_g + dt_bias)
            update = raw_beta.sigmoid()
        result = chunk_gated_delta_rule_flashinfer(
            fi_q,
            fi_k,
            v,
            raw_g if args.raw_gates else gate,
            raw_beta if args.raw_gates else update,
            None,
            cu,
            slot if export else None,
            export_pool if export else None,
            export_scales=export_scale if export else None,
            query_lengths=lengths,
            export_rows=rows if export else None,
            export_plan=plan if export else None,
            workspace=workspace,
            A_log=a_log if args.raw_gates else None,
            dt_bias=dt_bias if args.raw_gates else None,
            beta_is_logit=args.raw_gates,
            state_pool=active,
            state_pool_scales=active_scale,
            state_pool_rows=active_rows,
            use_cp=False if args.use_cp == "off" else "auto",
        )
        return result

    flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    print(f"GPU={torch.cuda.get_device_name()} B={args.batch} L={args.length} HV={h} D={d} state={args.state_dtype}")
    print(f"export_mode={args.export_mode} exported_rows={len(pairs)} external_gates={args.external_gates} use_cp={args.use_cp}")
    print(
        f"native_gva={args.native_gva} prebuilt_metadata={args.prebuilt_metadata} reuse_buffers={args.reuse_buffers} raw_gates={args.raw_gates}"
    )
    print(
        f"cold_L2=128MiB_zero_before_each_run kernel_timing=graph_external_events full_chain_timing=graph_external_events median_of={args.repeats}"
    )
    records = []
    for scope, fn in (("kernel", kernel), ("full_chain", full_chain)):
        if args.scope not in ("all", scope):
            continue
        for export in ((True,) if args.export_only else (False, True)):
            for backend in ("flashinfer",):
                samples = []
                us, _ = measure(
                    lambda fn=fn, backend=backend, export=export: fn(backend, export),
                    flush,
                    args.repeats,
                    capture=True,
                    prepare=reset_active if scope == "full_chain" else None,
                    samples=samples,
                )
                deciles = statistics.quantiles(samples, n=10, method="inclusive") if len(samples) > 1 else samples * 9
                p10, p90 = deciles[0], deciles[-1]
                print(f"scope={scope:10s} export={export!s:5s} backend={backend:10s} median_us={us:.3f} p10_us={p10:.3f} p90_us={p90:.3f}", flush=True)
                records.append({"scope": scope, "export": export, "backend": backend, "median_us": us,
                                "p10_us": p10, "p90_us": p90, "samples_us": samples})
    if execution_source_hashes() != source:
        raise RuntimeError("执行路径源码在测量期间改变，本批无效")
    if args.output:
        from benchmark.protocol import fingerprint_dataset, write_result_document

        write_result_document(args.output, {"gpu": torch.cuda.get_device_name(), "lengths": lengths, "records": records,
                                          "execution_source": source, "exported_rows": len(pairs),
                                          "selected_blocks": selected_blocks,
                                          "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},

                              config={**vars(args), "seed": 905, "cold_l2_bytes": flush.numel()},
                              dataset_fingerprint=fingerprint_dataset([{"seed": 905, "lengths": lengths, "heads": h, "dim": d}]),
                              warmup=3, repeats=args.repeats)
    if args.ncu_range:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        full_chain("flashinfer", True)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    if args.profile:
        from torch.profiler import ProfilerActivity, profile, record_function

        for _ in range(3):
            full_chain("flashinfer", True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(10):
                flush.zero_()
                with record_function("flashinfer_export_full_chain"):
                    full_chain("flashinfer", True)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=25))
        # torch.profiler 不展开 Python/CuTe 缓存查找；补充 CPU 函数表以区分派发与实际编译。
        import cProfile
        import pstats

        cpu_prof = cProfile.Profile()
        cpu_prof.enable()
        for _ in range(10):
            full_chain("flashinfer", True)
        torch.cuda.synchronize()
        cpu_prof.disable()
        pstats.Stats(cpu_prof).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
