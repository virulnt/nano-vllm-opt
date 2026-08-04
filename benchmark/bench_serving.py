"""Open-loop serving 基准：按目标到达率持续加压，测 TTFT/request TPOT/E2E/ITL、
offered/admitted/completed/goodput 四种速率与 SLO 达成率。每个 `(stage, rate, seed)`
单起进程，避免 CUDA allocator 与随环境变化的 KV 池在不同实验格之间相互污染。

判读逻辑（分位数、SLO、Wilson 区间、时间线分箱）收敛在 `serving_metrics.py`；执行与
原始观测收敛在 `serving_runner.py`；stage/引擎旋钮/探针等构建期基础设施收敛在
`serving_common.py`。本文件只做：CLI 解析、cell 展开、worker 编排、结果落盘与渲染。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# 脚本直接执行时仓库根不在 sys.path；必须在 package import 前补入，README 的复现命令
# 才与 `python -m` 路径一致。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmark.serving_common import (
    _CELL_ERRORS,
    _DEFAULT_SLO_TPOT_MS,
    _DEFAULT_SLO_TTFT_MS,
    _WORKLOADS,
    StageSpec,
    _cell,
    _engine_kwargs_for_stage,
    _worker_failure_status,
    parse_float_list,
    parse_seed_list,
    parse_stage_spec,
    resolve_engine_knobs,
    resolve_workload,
)
from benchmark.serving_metrics import SCHEMA_VERSION, SchemaError, aggregate_seed_cells, validate_schema

# workload → (TTFT, request TPOT) 联合 SLO 目标（§4.3）；不再挂 MLPerf 档位名，
# 两档阈值只是借用同一套数量级，本入口不满足 MLPerf 提交要求。
_WORKLOAD_SLO: dict[str, tuple[float, float]] = {
    "short": (500.0, 30.0),
    "long": (2000.0, 100.0),
}


# --- 纯函数：cell 展开与配置 ------------------------------------------------------


def expand_cells(
    stages: Sequence[StageSpec], rates: Sequence[float], seeds: Sequence[int]
) -> list[tuple[StageSpec, float, int]]:
    """展开 `(stage, rate, seed)` 全部组合，拒绝重复。"""
    cells = [(stage, rate, seed) for stage in stages for rate in rates for seed in seeds]
    keys = [(stage.label, rate, seed) for stage, rate, seed in cells]
    if len(set(keys)) != len(keys):
        raise ValueError(f"(stage, rate, seed) 组合出现重复：{keys}")
    return cells


def _cell_config(args: argparse.Namespace, stage: StageSpec, rate: float, seed: int) -> dict[str, Any]:
    knobs = resolve_engine_knobs(args)
    return {
        "offered_rate_req_s": rate,
        "seed": seed,
        "warmup_duration_s": args.warmup_duration_s,
        "measurement_duration_s": args.measurement_duration_s,
        "drain_timeout_s": args.drain_timeout_s,
        "timeline_bin_s": args.timeline_bin_s,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "traffic_pattern": args.traffic_pattern,
        "revisit_pattern": args.revisit_pattern,
        "revisit_docs": args.revisit_docs,
        "revisit_prefix_tokens": args.revisit_prefix_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kvcache_block_size": args.kvcache_block_size,
        "enforce_eager": args.enforce_eager == "1",
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "engine_kwargs": {
            **_engine_kwargs_for_stage(stage),
            # 跨级恒定的共享设置在这里合入，保持 stage 之间只差消融轴本身。
            "enable_prefix_cache": args.enable_prefix_cache == "1",
            # 钉死实际 KV 块数（CPU 层 staging 会扣 auto 值，不钉则两臂 KV 容量不同）；
            # 缺省不传，保持 auto。
            **({"num_kvcache_blocks": args.num_kvcache_blocks}
               if args.num_kvcache_blocks is not None else {}),
        },
        **knobs,
    }


# --- 子进程 op -------------------------------------------------------------------


def _servegen_plan(cfg: Mapping[str, Any], seed: int, *, duration_s: float, params_factory):
    """ServeGen 流量的计划请求表与生成统计；给出 `servegen_rate_segments` 时按分段速率生成。"""
    from benchmark.servegen_trace import GEN_ALGORITHM, directory_sha256, generate, generate_segments, load_clients
    from benchmark.serving_common import _make_prompts
    from benchmark.serving_runner import PlannedRequest

    # 数据目录不入库：内容与冻结指纹不符时中止，不在另一份分布上出表。
    directory = cfg["servegen_dir"]
    if directory_sha256(directory) != cfg["servegen_sha256"]:
        raise ValueError(f"ServeGen 数据指纹不符：{directory}")
    # 每条请求用独立随机 prompt：只测独立请求，前缀复用不在本实验范围。
    caps = {"input_cap": cfg.get("servegen_input_cap"), "output_cap": cfg.get("servegen_output_cap")}
    segments = cfg.get("servegen_rate_segments")
    if segments:
        # 段总时长由编排侧校验等于 warmup + measurement；这里再核一次，防止到达越出会话。
        if abs(sum(float(d) for d, _ in segments) - duration_s) > 1e-6:
            raise ValueError(f"servegen_rate_segments 总时长与会话时长 {duration_s} s 不一致")
        generated, stats = generate_segments(
            load_clients(directory), start_s=float(cfg["servegen_start_s"]),
            segments=[(float(d), float(s)) for d, s in segments], seed=seed, **caps)
        stats = {**stats, "generator": GEN_ALGORITHM}
    else:
        generated, stats = generate(
            load_clients(directory), start_s=float(cfg["servegen_start_s"]), duration_s=duration_s,
            rate_scale=float(cfg["servegen_rate_scale"]), seed=seed, **caps)
        stats = {**stats, "algorithm": GEN_ALGORITHM}
    planned = [
        PlannedRequest(
            request_id=index,
            planned_arrival_s=request.arrival_s,
            prompt=_make_prompts(seed, index, 1, request.input_tokens)[0],
            sampling_params=params_factory(request.output_tokens),
        )
        for index, request in enumerate(generated)
    ]
    return planned, stats


def _rollout_plan(cfg: Mapping[str, Any], *, arrival_s: float = 0.0, first_request_id: int = 0):
    """DAPO rollout 的计划请求表：全部序列在 `arrival_s` 一次性到达。

    natural 阶段按真实采样自然结束；replay 阶段按 natural 冻结的逐序列长度 ignore_eos 重放，
    保证各臂工作量相同。
    """
    raise OrchestratorError("rollout 压力档不在 README 复现链")
    from myvllm import SamplingParams
    from benchmark.serving_runner import PlannedRequest

    if file_sha256(cfg["rollout_file"]) != cfg["rollout_sha256"]:
        raise ValueError(f"rollout 负载指纹不符：{cfg['rollout_file']}")
    workload = json.loads(Path(cfg["rollout_file"]).read_text(encoding="utf-8"))
    expanded = sequences(workload)
    temperature = float(workload["temperature"])
    if cfg["rollout_stage"] == "natural":
        params = [SamplingParams(temperature=temperature, ignore_eos=False,
                                 max_tokens=int(workload["max_new_tokens"])) for _ in expanded]
    else:
        if file_sha256(cfg["rollout_lengths_file"]) != cfg["rollout_lengths_sha256"]:
            raise ValueError(f"rollout 冻结长度指纹不符：{cfg['rollout_lengths_file']}")
        frozen = json.loads(Path(cfg["rollout_lengths_file"]).read_text(encoding="utf-8"))
        if frozen["workload_sha256"] != cfg["rollout_sha256"] or len(frozen["lengths"]) != len(expanded):
            raise ValueError("冻结长度与 rollout 负载不匹配")
        params = [SamplingParams(temperature=temperature, ignore_eos=True, max_tokens=int(n))
                  for n in frozen["lengths"]]
    planned = [
        PlannedRequest(request_id=first_request_id + index, planned_arrival_s=arrival_s,
                       prompt=list(token_ids), sampling_params=params[index])
        for index, (_prompt_index, token_ids) in enumerate(expanded)
    ]
    stats = {"algorithm": workload["algorithm"], "stage": cfg["rollout_stage"],
             "sequences": len(planned), "prompts": len(workload["prompts"])}
    return planned, stats


def _burst_plan(cfg: Mapping[str, Any], seed: int, *, params_factory):
    """ServeGen 背景流量 + 在 `burst_at_s` 一次性注入的 rollout 突发。

    背景到达覆盖 [0, burst_at_s + 突发后背景时长)，突发请求排在同一时刻的背景请求之后。
    合并后按到达时刻稳定排序并重新编号，突发请求的 id 区间与注入时刻写进统计，
    供汇总把两类请求分开读。
    """
    from dataclasses import replace

    burst_at_s = float(cfg["burst_at_s"])
    background, background_stats = _servegen_plan(
        cfg, seed, duration_s=burst_at_s + float(cfg["measurement_duration_s"]),
        params_factory=params_factory)
    burst, burst_stats = _rollout_plan(cfg, arrival_s=burst_at_s)
    tagged = [(item, False) for item in background] + [(item, True) for item in burst]
    tagged.sort(key=lambda pair: pair[0].planned_arrival_s)  # 稳定排序：同刻的背景请求先入场
    planned = [replace(item, request_id=index) for index, (item, _) in enumerate(tagged)]
    burst_ids = [index for index, (_, is_burst) in enumerate(tagged) if is_burst]
    return planned, {"algorithm": "servegen-rollout-burst-v1", "burst_at_s": burst_at_s,
                     "burst_request_ids": burst_ids, "background": background_stats,
                     "burst": burst_stats}


def op_serving_cell(req) -> dict:
    """子进程：建一份 LLM，跑一次连续 warmup→measurement→drain 会话，返回单 cell。"""
    import torch

    from myvllm import LLM, SamplingParams
    from benchmark.kv_budget import budget_cell, probe_kv_budget
    from benchmark.serving_common import (
        _clear_prefix_cache_metadata,
        _make_prompts,
        _resolved_backend_fields,
        _ServingProbe,
        _utilization_fields,
        make_revisit_documents,
        make_revisit_prompt,
        REVISIT_RANDOM_ALGORITHM,
        revisit_doc_index,
        warmup_shapes,
    )
    from benchmark.serving_metrics import (
        bin_timeline,
        cell_metrics,
        hybrid_window_deltas,
        validate_record,
    )
    from benchmark.serving_runner import build_open_loop_plan, run_open_loop_session

    cfg = req.config
    rate = float(cfg["offered_rate_req_s"])
    seed = int(cfg["seed"])
    prompt_tokens = int(cfg["prompt_tokens"])
    output_tokens = int(cfg["output_tokens"])
    errors = (torch.cuda.OutOfMemoryError,) + _CELL_ERRORS

    engine_kwargs = dict(cfg.get("engine_kwargs", {}))
    # compile 模式由 worker 进程自己回报，并进 base：失败格同样要答得出它是在哪种
    # compile 环境下失败的。经 pytest 与经 benchmark 入口运行时取值并不相同。
    from benchmark.readme_fp8_worker import compile_mode, hybrid_state_allocation

    base = {
        "offered_rate_req_s": rate,
        "seed": seed,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "quantization": req.quantization,
        "kvcache_dtype": req.kvcache_dtype,
        "compile_mode": compile_mode(),
    }

    budget_probe = probe_kv_budget()
    try:
        llm = LLM(
            req.model_path,
            quantization=req.quantization,
            kvcache_dtype=req.kvcache_dtype,
            enforce_eager=bool(cfg.get("enforce_eager", True)),
            tensor_parallel_size=1,
            gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.9)),
            max_model_len=int(cfg["max_model_len"]),
            max_num_batched_tokens=int(cfg["max_num_batched_tokens"]),
            max_num_seqs=int(cfg["max_num_seqs"]),
            kvcache_block_size=int(cfg["kvcache_block_size"]),
            **engine_kwargs,
        )
    except errors as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    try:
        base.update(
            _resolved_backend_fields(
                llm.config,
                requested_attention_backend=engine_kwargs["attention_backend"],
                requested_operator_backend=engine_kwargs["operator_backend"],
            )
        )
    except RuntimeError as e:
        return {"cell": {**base, "status": f"engine_failed:{e!r}"[:300]}}

    kv_blocks = llm.config.num_kvcache_blocks
    capacity = {
        "kv_blocks": kv_blocks,
        "kv_tokens_capacity": kv_blocks * llm.config.kvcache_block_size,
        "max_num_batched_tokens": llm.config.max_num_batched_tokens,
        "max_num_seqs": llm.config.max_num_seqs,
        "max_model_len": llm.config.max_model_len,
        "hybrid_state_allocation": hybrid_state_allocation(llm),
        **budget_cell(llm, budget_probe),
    }

    def params_factory(n: int):
        return SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)

    try:
        warmup_shapes(llm, params_factory, prompt_tokens, min(llm.config.max_num_seqs, 16))
    except errors as e:
        return {"cell": {**base, **capacity, "status": f"warmup_failed:{e!r}"[:300]}}

    traffic_pattern = str(cfg.get("traffic_pattern", "unique"))
    revisit_pattern = str(cfg.get("revisit_pattern", "round_robin"))
    documents = None
    host_index = None
    gpu_index = None
    if traffic_pattern == "revisit":
        documents = make_revisit_documents(
            seed,
            docs=int(cfg["revisit_docs"]),
            prefix_tokens=int(cfg["revisit_prefix_tokens"]),
        )

    def request_factory(index: int):
        if documents is None:
            prompt = _make_prompts(seed, index, 1, prompt_tokens)[0]
        else:
            prompt = make_revisit_prompt(
                seed, index, documents=documents, prompt_tokens=prompt_tokens,
                pattern=revisit_pattern,
            )
        return prompt, params_factory(output_tokens)

    trace_stats = None
    oracle_reuse = None
    if traffic_pattern == "mooncake":
        from benchmark.mooncake_trace import (
            engine_oracle_tokens,
            load_trace,
            select_window,
            synthesize_prompt,
        )
        from benchmark.serving_runner import PlannedRequest

        # 到达表直接取自 trace（整体拉伸），不走泊松；warmup 段的请求同时是缓存预热，
        # 也计入 oracle 的历史，因此 oracle 覆盖全部 planned 而不只 measurement cohort。
        trace_requests, trace_stats = select_window(
            load_trace(cfg["trace_path"]),
            window_s=float(cfg["trace_window_s"]),
            input_cap=int(cfg["trace_input_cap"]),
            start_s=float(cfg.get("trace_window_offset_s", 0.0)),
        )
        if not trace_requests:
            raise ValueError("Mooncake 窗口内没有请求；trace_window_offset_s 越界")
        stretch = float(cfg["trace_time_stretch"])
        start_s = trace_requests[0].arrival_s
        planned = [
            PlannedRequest(
                request_id=index,
                planned_arrival_s=(request.arrival_s - start_s) * stretch,
                prompt=synthesize_prompt(request, seed),
                sampling_params=params_factory(request.output_length),
            )
            for index, request in enumerate(trace_requests)
        ]
        oracle_reuse = engine_oracle_tokens([item.prompt for item in planned], llm.config.kvcache_block_size)
    elif traffic_pattern == "servegen":
        planned, trace_stats = _servegen_plan(
            cfg, seed, duration_s=float(cfg["warmup_duration_s"]) + float(cfg["measurement_duration_s"]),
            params_factory=params_factory)
    elif traffic_pattern == "rollout":
        planned, trace_stats = _rollout_plan(cfg)
    elif traffic_pattern == "burst":
        planned, trace_stats = _burst_plan(cfg, seed, params_factory=params_factory)
    else:
        planned = build_open_loop_plan(
            rate,
            warmup_duration_s=float(cfg["warmup_duration_s"]),
            measurement_duration_s=float(cfg["measurement_duration_s"]),
            seed=seed,
            request_factory=request_factory,
        )
    # 到达时刻、请求顺序与 prompt 共同定义 serving trace。只给 seed 做指纹不够：
    # 生成算法或共享文档内容一变，同一个 seed 会喂出另一份 workload。
    from benchmark.protocol import fingerprint_dataset

    # 记录生成算法版本与实际文档选择序列：结果要能脱离 seed 独立审计「每条请求
    # 访问了哪篇文档」。request_id 即 request_factory 收到的 index。
    doc_sequence = (
        None if documents is None else
        [revisit_doc_index(seed, item.request_id, docs=len(documents), pattern=revisit_pattern)
         for item in planned]
    )
    dataset_fingerprint = fingerprint_dataset([
        {"kind": "revisit_pattern", "pattern": revisit_pattern,
         "algorithm": REVISIT_RANDOM_ALGORITHM if revisit_pattern == "random" else "round_robin",
         "doc_sequence": doc_sequence},
        *({"kind": "revisit_seed", "index": index, "tokens": prompt}
          for index, prompt in enumerate(documents or ())),
        *({"kind": "request", "request_id": item.request_id,
           "planned_arrival_s": item.planned_arrival_s, "tokens": item.prompt,
           "output_tokens": item.sampling_params.max_tokens}
          for item in planned),
    ])

    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _clear_prefix_cache_metadata(llm)
        seed_stats = None
        seed_gpu_stats = None
        host_traffic_before = None
        gpu_traffic_before = None
        if documents is not None:
            # 预热只建立共同的 KV/GDN prefix state，不进入 open-loop measurement cohort。
            # 先让 producer/copy completion drain，避免把 seed 的 in-flight capture 误算成
            # 首个 serving 请求的 H2D 等待。
            from dataclasses import asdict

            host_index = llm.scheduler.hybrid_host_index
            gpu_index = llm.scheduler.hybrid_state_index
            before = {} if host_index is None else asdict(host_index.stats)
            gpu_before = {} if gpu_index is None else asdict(gpu_index.stats)
            seed_params = params_factory(1)
            for document in documents:
                llm.add_request(document, seed_params)
            while not llm.is_finished():
                llm.step()
            after = {} if host_index is None else asdict(host_index.stats)
            gpu_after = {} if gpu_index is None else asdict(gpu_index.stats)
            seed_stats = {key: after[key] - before[key] for key in after}
            seed_gpu_stats = {key: gpu_after[key] - gpu_before[key] for key in gpu_after}
            host_traffic_before = after
            gpu_traffic_before = gpu_after
            torch.cuda.synchronize()
        elif traffic_pattern == "mooncake":
            # trace 回放没有独立 seed 相（缓存预热就是 warmup 段），但窗口拆分仍需会话前基线。
            from dataclasses import asdict

            host_index = llm.scheduler.hybrid_host_index
            gpu_index = llm.scheduler.hybrid_state_index
            host_traffic_before = None if host_index is None else asdict(host_index.stats)
            gpu_traffic_before = None if gpu_index is None else asdict(gpu_index.stats)
        with _ServingProbe(llm) as probe:
            trace = run_open_loop_session(
                llm,
                planned,
                warmup_duration_s=float(cfg["warmup_duration_s"]),
                measurement_duration_s=float(cfg["measurement_duration_s"]),
                drain_timeout_s=float(cfg["drain_timeout_s"]),
                progress_path=os.environ.get("NVO_PROGRESS_PATH"),
                progress_interval_s=float(cfg.get("progress_interval_s", 60.0)),
                # 在该格 workdir 放一个 STOP 文件即可随时收尾，已完成部分照常写结果。
                stop_path=(os.path.join(os.path.dirname(os.environ["NVO_PROGRESS_PATH"]), "STOP")
                           if os.environ.get("NVO_PROGRESS_PATH") else None),
                time_limit_s=(float(cfg["session_time_limit_s"])
                              if cfg.get("session_time_limit_s") is not None else None),
            )
        torch.cuda.synchronize()
        host_traffic_after = None if host_index is None else asdict(host_index.stats)
        gpu_traffic_after = None if gpu_index is None else asdict(gpu_index.stats)
        # 机制计数按窗口拆分：整段 delta 覆盖 warmup+measurement+drain，单独引用它会
        # 把 warmup 补种与 drain 收尾误算成 measurement 命中率。归属口径与 timeline
        # 一致（按 step 完成时刻归窗），三窗口之和恒等于整段 delta。
        seed_counters = {
            name: counters
            for name, counters in (("gpu", gpu_traffic_before), ("host", host_traffic_before))
            if counters is not None
        }
        window_deltas = (
            hybrid_window_deltas(trace.timeline, seed_counters) if seed_counters else {}
        )
    except errors as e:
        manager = llm.scheduler.block_manager
        return {
            "cell": {
                **base,
                **capacity,
                "status": (
                    f"run_failed:{e!r} "
                    f"(free_blocks={len(manager.free_block_ids)}, used_blocks={len(manager.used_block_ids)})"
                )[:300],
            }
        }

    for record in trace.records:
        validate_record(record)
    measurement_start_s = trace.warmup_duration_s
    measurement_end_s = measurement_start_s + trace.measurement_duration_s
    metrics = cell_metrics(
        trace.records,
        measurement_duration_s=trace.measurement_duration_s,
        ttft_ms=float(cfg["slo_ttft_ms"]),
        tpot_ms=float(cfg["slo_tpot_ms"]),
        measurement_start_s=measurement_start_s,
        measurement_end_s=measurement_end_s,
    )
    timeline_rows = bin_timeline(trace.timeline, bin_s=float(cfg.get("timeline_bin_s", 1.0)))
    probe_json = probe.to_json()
    return {
        "cell": {
            **base,
            **capacity,
            **metrics,
            **_utilization_fields(probe_json, kv_blocks=kv_blocks, max_num_batched_tokens=llm.config.max_num_batched_tokens),
            **probe_json,
            "status": "ok",
            "measurement_duration_s": trace.measurement_duration_s,
            "warmup_duration_s": trace.warmup_duration_s,
            "drain_timeout_s": trace.drain_timeout_s,
            "num_steps": trace.num_steps,
            "wall_s": trace.wall_s,
            # 记账证据：整段会话的 prefill 总量、被丢弃的失败步、以及与引擎自报
            # 总量的任何不一致。cohort 的逐请求归属在 metrics 里，这里是全局账。
            "session_prefill_tokens": trace.total_prefill_tokens,
            "prefill_accounting_mismatches": trace.prefill_accounting_mismatches,
            "discarded_prefill_steps": trace.discarded_prefill_steps,
            "num_planned_requests": trace.num_planned,
            "measurement_start_s": measurement_start_s,
            "measurement_end_s": measurement_end_s,
            "dataset_fingerprint": dataset_fingerprint,
            "records": trace.records,
            "timeline": timeline_rows,
            "revisit_seed": seed_stats,
            "revisit_seed_gpu": seed_gpu_stats,
            "revisit_pattern": revisit_pattern,
            "revisit_doc_algorithm": (
                None if doc_sequence is None else
                (REVISIT_RANDOM_ALGORITHM if revisit_pattern == "random" else "round_robin")
            ),
            "revisit_doc_sequence": doc_sequence,
            "revisit_traffic_host_delta": (
                None
                if host_traffic_before is None or host_traffic_after is None
                else {key: host_traffic_after[key] - host_traffic_before[key] for key in host_traffic_after}
            ),
            "revisit_traffic_gpu_delta": (
                None
                if gpu_traffic_before is None or gpu_traffic_after is None
                else {key: gpu_traffic_after[key] - gpu_traffic_before[key] for key in gpu_traffic_after}
            ),
            "revisit_window_gpu_delta": window_deltas.get("gpu"),
            "revisit_window_host_delta": window_deltas.get("host"),
            # 按 request_id 下标对齐 records；捕获率 = Σ(prompt − executed_prefill) / Σoracle。
            "trace_stats": trace_stats,
            "request_prompt_tokens": [len(item.prompt) for item in planned],
            "request_oracle_reuse_tokens": oracle_reuse,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        }
    }


# --- 父进程：编排与渲染 ------------------------------------------------------------


def _worker_failure_cell(rate: float, seed: int, error: Exception) -> dict[str, Any]:
    return {"offered_rate_req_s": rate, "seed": seed, "status": _worker_failure_status(error)}


def _pressure_summary(seed_cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """从保留的 measurement timeline 压缩出文档表需要的压力证据。"""
    from benchmark.serving_metrics import quantile

    measurement_rows = [
        row for cell in seed_cells for row in cell.get("timeline", []) if row.get("phase") == "measurement"
    ]
    queue = [row["waiting_requests_mean"] for row in measurement_rows]
    ends = [
        rows[-1]["waiting_requests_mean"]
        for cell in seed_cells
        if (rows := [row for row in cell.get("timeline", []) if row.get("phase") == "measurement"])
    ]
    kv = [row["kv_utilization_max"] for row in measurement_rows if row.get("kv_utilization_max") is not None]
    steps = [row["max_step_s"] for row in measurement_rows if row.get("max_step_s") is not None]
    return {
        "queue_p50": quantile(queue, 50),
        "queue_p95": quantile(queue, 95),
        "queue_end": sum(ends) / len(ends) if ends else None,
        "kv_utilization_peak": max(kv) if kv else None,
        "preemptions": sum(cell.get("preemptions", 0) for cell in seed_cells),
        "recomputed_prefill_tokens": sum(cell.get("recomputed_prefill_tokens", 0) for cell in seed_cells),
        "max_step_s": max(steps) if steps else None,
        # swap 档的读法：swap_preemptions 是实际走 checkpoint 的次数，
        # swap_overflow_recompute 是资源不足退回重算的次数。后者不为零时，
        # 该格的 recompute/swap 对照已被污染，不能当作纯 swap 结果引用。
        "swap_preemptions": sum(cell.get("swap_preemptions", 0) for cell in seed_cells),
        "swap_overflow_recompute": sum(cell.get("swap_overflow_recompute", 0) for cell in seed_cells),
        "swap_failures": sum(cell.get("swap_failures", 0) for cell in seed_cells),
        "swap_out_bytes": sum(cell.get("swap_out_bytes", 0) for cell in seed_cells),
        "swapped_requests_peak": max(
            (row["swapped_requests_max"] for row in measurement_rows if "swapped_requests_max" in row),
            default=0,
        ),
    }


def _run_stage(
    args: argparse.Namespace, stage: StageSpec, rates: Sequence[float], seeds: Sequence[int]
) -> list[dict[str, Any]]:
    """跑一个 stage 的全部 `(rate, seed)`，返回按 rate 分组的条目列表。"""
    from benchmark.subprocess_quant import WorkerRequest, run_worker

    quantization = None if stage.quantization == "none" else stage.quantization
    prefix = "" if stage.label == "default" else f"[{stage.label}] "
    rate_entries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as droot:
        for rate in rates:
            seed_cells: list[dict[str, Any]] = []
            for seed in seeds:
                cfg = _cell_config(args, stage, rate, seed)
                req = WorkerRequest("serving_cell", stage.model, quantization, cfg, kvcache_dtype=stage.kvcache_dtype)
                try:
                    cell = run_worker(req, os.path.join(droot, f"r{rate}_s{seed}"))["cell"]
                except RuntimeError as e:
                    cell = _worker_failure_cell(rate, seed, e)
                seed_cells.append(cell)
                print(
                    f"# {prefix}rate={rate} seed={seed}: {cell.get('status')} "
                    f"slo_attainment={cell.get('slo_attainment')} goodput={cell.get('request_goodput_req_s')}",
                    flush=True,
                )
            ok_cells = [cell for cell in seed_cells if cell.get("status") == "ok"]
            aggregate = None
            if ok_cells:
                aggregate = {
                    **aggregate_seed_cells(
                        [
                            {
                                "records": cell["records"],
                                "measurement_duration_s": cell["measurement_duration_s"],
                                "measurement_start_s": cell["measurement_start_s"],
                                "measurement_end_s": cell["measurement_end_s"],
                            }
                            for cell in ok_cells
                        ],
                        ttft_ms=args.slo_ttft_ms,
                        tpot_ms=args.slo_tpot_ms,
                        declared_profile=args.profile,
                    ),
                    **_pressure_summary(ok_cells),
                }
            rate_entries.append({"offered_rate_req_s": rate, "seeds": seed_cells, "aggregate": aggregate})
    return rate_entries


# --- 渲染 -----------------------------------------------------------------------


def format_rate_table(stage_label: str, rate_entries: Sequence[Mapping[str, Any]]) -> str:
    """渲染一个 stage 的到达率表：失败/未完成 seed 保留原始 status，不静默剔除。"""
    lines = [
        f"\n## Open-loop serving: stage {stage_label}",
        (
            "| rate req/s | seeds ok/total | profile | offered | admitted | completed | goodput | out tok/s | "
            "TTFT p50/p95/p99 ms | req TPOT p50/p95/p99 ms | E2E p50/p95/p99 ms | ITL p50/p95/p99 ms | "
            "SLO 达成率 [95% CI] | timeout |"
        ),
        "|---:|---|---|--:|--:|--:|--:|--:|---|---|---|---|---|--:|",
    ]
    for entry in rate_entries:
        rate = entry["offered_rate_req_s"]
        seeds = entry["seeds"]
        ok = sum(1 for cell in seeds if cell.get("status") == "ok")
        aggregate = entry.get("aggregate")
        if aggregate is None:
            lines.append(f"| {rate:g} | {ok}/{len(seeds)} | — " + "| — " * 12 + "|")
            continue
        lines.append(
            f"| {rate:g} | {ok}/{len(seeds)} | {aggregate['sample_profile']} "
            f"| {_cell(aggregate.get('offered_rate_req_s'), '{:.2f}')} "
            f"| {_cell(aggregate.get('admitted_rate_req_s'), '{:.2f}')} "
            f"| {_cell(aggregate.get('completed_rate_req_s'), '{:.2f}')} "
            f"| {_cell(aggregate.get('request_goodput_req_s'), '{:.2f}')} "
            f"| {_cell(aggregate.get('output_throughput_tok_s'), '{:.1f}')} "
            f"| {_cell(aggregate.get('ttft_p50_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('ttft_p95_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('ttft_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(aggregate.get('request_tpot_p50_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('request_tpot_p95_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('request_tpot_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(aggregate.get('e2e_p50_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('e2e_p95_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('e2e_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(aggregate.get('itl_p50_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('itl_p95_s'), '{:.1f}', 1000)}/"
            f"{_cell(aggregate.get('itl_p99_s'), '{:.1f}', 1000)} "
            f"| {_cell(aggregate.get('slo_attainment'), '{:.1%}')} "
            f"[{_cell(aggregate.get('slo_ci_low'), '{:.1%}')}, {_cell(aggregate.get('slo_ci_high'), '{:.1%}')}] "
            f"| {aggregate.get('num_timed_out', 0)} |"
        )
    lines.append(
        "\n`profile=exploratory` 表示未满足 §5.2 样本门槛（聚合 ≥1000 条且每 seed ≥100 条），"
        "只能用于定位边界，不得写入 README headline；`confirmation` 才是正式结果。"
    )
    lines.append(
        "顶层只报告「在该固定窗口、seed 和阈值下最高已测通过的到达率」，不外推未测到的右边界；"
        "本表的 SLO 是有限测量窗口 benchmark 结果，不是生产长期稳定性承诺。"
    )
    return "\n".join(lines)


def format_pressure_table(stage_label: str, rate_entries: Sequence[Mapping[str, Any]]) -> str:
    """渲染 queue/KV/preemption/recompute 的 measurement-window 摘要。"""
    lines = [
        f"\n### Pressure evidence: stage {stage_label}",
        (
            "| rate req/s | queue p50/p95/end | KV peak | preemptions | recomputed prefill tok "
            "| swap preempt | swap overflow | swapped peak | max step ms | failed |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in rate_entries:
        aggregate = entry.get("aggregate")
        if aggregate is None:
            lines.append(f"| {entry['offered_rate_req_s']:g} | — | — | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {entry['offered_rate_req_s']:g} | "
            f"{_cell(aggregate.get('queue_p50'), '{:.1f}')}/"
            f"{_cell(aggregate.get('queue_p95'), '{:.1f}')}/"
            f"{_cell(aggregate.get('queue_end'), '{:.1f}')} "
            f"| {_cell(aggregate.get('kv_utilization_peak'), '{:.1%}')} "
            f"| {aggregate.get('preemptions', 0)} | {aggregate.get('recomputed_prefill_tokens', 0)} "
            f"| {aggregate.get('swap_preemptions', 0)} | {aggregate.get('swap_overflow_recompute', 0)} "
            f"| {aggregate.get('swapped_requests_peak', 0)} "
            f"| {_cell(aggregate.get('max_step_s'), '{:.1f}', 1000)} | {aggregate.get('num_failed', 0)} |"
        )
    return "\n".join(lines)


def render_payload(payload: Mapping[str, Any]) -> str:
    """渲染新 schema 的结果 payload；旧 schema 显式拒绝，不猜测其结构。"""
    validate_schema(payload)
    parts = []
    for stage_entry in payload["stages"]:
        rates = stage_entry["rates"]
        parts.extend((format_rate_table(stage_entry["label"], rates), format_pressure_table(stage_entry["label"], rates)))
    return "\n".join(parts)


# --- CLI --------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    from benchmark.serving_common import (
        _ATTENTION_CHOICES,
        _KV_DTYPE_CHOICES,
        _OPERATOR_CHOICES,
        _QUANT_CHOICES,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="checkpoint 或 compressed-tensors 产物路径")
    parser.add_argument("--quantization", default="none", choices=_QUANT_CHOICES)
    parser.add_argument("--kvcache-dtype", default="fp16", choices=_KV_DTYPE_CHOICES)
    parser.add_argument("--attention-backend", default="triton", choices=_ATTENTION_CHOICES)
    parser.add_argument("--operator-backend", default="cutlass", choices=_OPERATOR_CHOICES)
    parser.add_argument(
        "--stage",
        action="append",
        default=None,
        metavar="标签:key=value,...",
        help="消融阶梯的一级，可重复；未写的键继承上面的同名参数。可用键："
        "model/quant/kv/attn/op/evict/evict_window/recovery/swap_*/host_*/prefix_policy",
    )
    parser.add_argument("--rates", default="4,8", help="offered 到达率阶梯（req/s），逗号分隔")
    parser.add_argument("--seeds", default="0", help="seed 阶梯，逗号分隔；confirmation 至少 3 个")
    parser.add_argument("--profile", choices=("scan", "confirmation"), default="scan")
    parser.add_argument("--workload", default=None, choices=tuple(_WORKLOADS))
    parser.add_argument("--prompt-tokens", type=int, default=None)
    parser.add_argument("--output-tokens", type=int, default=None)
    parser.add_argument(
        "--traffic-pattern", choices=("unique", "revisit"), default="unique",
        help="unique 为普通 serving 负载；revisit 在 measurement 前播种共享前缀",
    )
    parser.add_argument(
        "--revisit-pattern", choices=("round_robin", "random"), default="round_robin",
        help="revisit 选文档方式：严格轮转，或固定 seed 的独立随机流（random-v1）",
    )
    parser.add_argument("--num-kvcache-blocks", type=int, default=None,
                        help="显式钉死实际 KV 块数（跨臂一致对照用）；缺省 auto")
    parser.add_argument("--revisit-docs", type=int, default=6, help="revisit workload 的共享文档数")
    parser.add_argument(
        "--revisit-prefix-tokens", type=int, default=None,
        help="revisit workload 的共享且 block-aligned 前缀长度；省略时取 prompt-token 减一个 KV block",
    )
    parser.add_argument("--warmup-duration-s", type=float, default=10.0)
    parser.add_argument("--measurement-duration-s", type=float, default=120.0)
    parser.add_argument("--drain-timeout-s", type=float, default=120.0)
    parser.add_argument("--timeline-bin-s", type=float, default=1.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--kvcache-block-size", type=int, default=16)
    parser.add_argument("--enforce-eager", default="1", help="1=eager；0=允许 CUDA graph decode")
    parser.add_argument("--kv-eviction-min-retained-tokens", type=int, default=None)
    parser.add_argument("--kv-eviction-recent-window", type=int, default=32)
    parser.add_argument(
        "--preemption-recovery",
        default="recompute",
        choices=("recompute", "hybrid_swap"),
        help="Level 2 抢占后的恢复方式；对照两级请用 --stage 而不是改这个默认值",
    )
    parser.add_argument(
        "--prefix-cache-eviction-policy",
        default="lru",
        choices=("legacy", "lru", "arc"),
        help="prefix cache 块回收策略；策略对照两级请用 --stage 而不是改这个默认值",
    )
    parser.add_argument(
        "--gdn-decode-frontend-backend",
        default="unfused",
        choices=("unfused", "cuda"),
        help="Qwen3.5 GDN decode frontend 融合；融合对照两级请用 --stage",
    )
    parser.add_argument(
        "--w8a8-producer-fusion",
        default=None,
        help="1/0；只对 W8A8 路径有效，缺省不传（保持 Config 默认）",
    )
    parser.add_argument(
        "--w8a8-fp8-producer-backend", default=None, choices=("triton", "cuda"),
    )
    parser.add_argument(
        "--w8a8-fp8-gemm-backend", default=None,
        choices=("scaled_mm", "triton_epilogue", "cutlass", "cuda"),
    )
    parser.add_argument("--hybrid-swap-max-checkpoints", type=int, default=1)
    parser.add_argument(
        "--hybrid-swap-host-bytes",
        type=int,
        default=None,
        help="hybrid_swap 必填：KV/GDN 共用 pinned host 页池的总字节预算",
    )
    parser.add_argument("--hybrid-state-host-bytes", type=int, default=0)
    parser.add_argument("--hybrid-state-host-staging-slots", type=int, default=2)
    parser.add_argument("--hybrid-state-host-lookup", default="1", help="1=允许 host lookup；0=B 臂 capture-only")
    parser.add_argument("--hybrid-state-host-sync-restore", default="0", help="1=C 臂同步 H2D 对照")
    parser.add_argument("--hybrid-state-cache-slots", type=int, default=8)
    parser.add_argument("--hybrid-state-cache-interval", type=int, default=512)
    parser.add_argument(
        "--enable-prefix-cache",
        default="1",
        help="1=开启；0=关闭。跨级共享，不是消融轴——Qwen3.5 两档都要求关闭",
    )
    parser.add_argument(
        "--slo-ttft-ms", type=float, default=None, help="缺省按 workload 取 §4.3 阈值表（short=500ms，long=2000ms）"
    )
    parser.add_argument("--slo-tpot-ms", type=float, default=None, help="缺省按 workload 取 §4.3 阈值表")
    parser.add_argument("--json", default=None, help="结果 JSON 路径（同时写 manifest）")
    parser.add_argument("--from-json", default=None, help="只渲染已有 JSON，不跑实验；要求新 schema")
    return parser


def _stage_from_args(args: argparse.Namespace) -> StageSpec:
    return StageSpec(
        label="default",
        model=args.model,
        quantization=args.quantization,
        kvcache_dtype=args.kvcache_dtype,
        attention_backend=args.attention_backend,
        operator_backend=args.operator_backend,
        kv_eviction_min_retained_tokens=args.kv_eviction_min_retained_tokens,
        kv_eviction_recent_window=args.kv_eviction_recent_window,
        preemption_recovery=args.preemption_recovery,
        hybrid_swap_max_checkpoints=args.hybrid_swap_max_checkpoints,
        hybrid_swap_host_bytes=args.hybrid_swap_host_bytes,
        hybrid_state_host_bytes=args.hybrid_state_host_bytes,
        hybrid_state_host_staging_slots=args.hybrid_state_host_staging_slots,
        hybrid_state_host_lookup=args.hybrid_state_host_lookup == "1",
        hybrid_state_host_sync_restore=args.hybrid_state_host_sync_restore == "1",
        hybrid_state_cache_slots=args.hybrid_state_cache_slots,
        hybrid_state_cache_interval=args.hybrid_state_cache_interval,
        prefix_cache_eviction_policy=args.prefix_cache_eviction_policy,
        gdn_decode_frontend_backend=args.gdn_decode_frontend_backend,
        # None 表示"没设"，必须原样保留：原精度路径带上 W8A8 专属开关会被 Config 拒绝。
        w8a8_producer_fusion=(None if args.w8a8_producer_fusion is None
                              else args.w8a8_producer_fusion == "1"),
        w8a8_fp8_producer_backend=args.w8a8_fp8_producer_backend,
        w8a8_fp8_gemm_backend=args.w8a8_fp8_gemm_backend,
    )


def _config_for_manifest(args: argparse.Namespace, stages: Sequence[StageSpec], rates: Sequence[float], seeds: Sequence[int]) -> dict[str, Any]:
    from benchmark.protocol import artifact_lineage

    knobs = resolve_engine_knobs(args)
    return {
        "benchmark": "bench_serving",
        "schema_version": SCHEMA_VERSION,
        "stages": [{**stage.to_json(), "lineage": artifact_lineage(stage.model)} for stage in stages],
        "rates_req_s": list(rates),
        "seeds": list(seeds),
        "profile": args.profile,
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "model": args.model,
        "lineage": artifact_lineage(args.model),
        "quantization": None if args.quantization == "none" else args.quantization,
        "kvcache_dtype": args.kvcache_dtype,
        "attention_backend": args.attention_backend,
        "operator_backend": args.operator_backend,
        "workload": args.workload_label,
        "prompt_tokens": args.prompt_tokens,
        "output_tokens": args.output_tokens,
        "traffic_pattern": args.traffic_pattern,
        "revisit_pattern": args.revisit_pattern,
        "revisit_docs": args.revisit_docs,
        "revisit_prefix_tokens": args.revisit_prefix_tokens,
        "warmup_duration_s": args.warmup_duration_s,
        "measurement_duration_s": args.measurement_duration_s,
        "drain_timeout_s": args.drain_timeout_s,
        "timeline_bin_s": args.timeline_bin_s,
        "quantile_method": "nearest_rank",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "num_kvcache_blocks": args.num_kvcache_blocks,
        **knobs,
        "kvcache_block_size": args.kvcache_block_size,
        "enforce_eager": args.enforce_eager == "1",
        "kv_eviction_min_retained_tokens": args.kv_eviction_min_retained_tokens,
        "kv_eviction_recent_window": args.kv_eviction_recent_window,
    }


def _validate_hybrid_swap_budgets(stages: Sequence[StageSpec]) -> None:
    for stage in stages:
        if stage.preemption_recovery != "hybrid_swap":
            continue
        if type(stage.hybrid_swap_host_bytes) is not int or stage.hybrid_swap_host_bytes < 1:
            raise SystemExit(
                f"--stage {stage.label!r} 使用 hybrid_swap 时必须显式设置正数 swap_host_bytes"
            )


def _validate_hybrid_prefix_stages(stages: Sequence[StageSpec]) -> None:
    """拒绝标签看似 B/C/D、实际 host 层根本没有启动的伪对照。"""
    for stage in stages:
        if type(stage.hybrid_state_host_bytes) is not int or stage.hybrid_state_host_bytes < 0:
            raise SystemExit(f"--stage {stage.label!r} 的 host_bytes 必须是非负整数")
        if type(stage.hybrid_state_host_staging_slots) is not int or stage.hybrid_state_host_staging_slots < 1:
            raise SystemExit(f"--stage {stage.label!r} 的 host_staging_slots 必须 >= 1")
        if type(stage.hybrid_state_cache_slots) is not int or stage.hybrid_state_cache_slots < 1:
            raise SystemExit(f"--stage {stage.label!r} 的 cache_slots 必须 >= 1")
        if type(stage.hybrid_state_cache_interval) is not int or stage.hybrid_state_cache_interval < 1:
            raise SystemExit(f"--stage {stage.label!r} 的 cache_interval 必须为正整数")
        measurement_control = not stage.hybrid_state_host_lookup or stage.hybrid_state_host_sync_restore
        if measurement_control and stage.hybrid_state_host_bytes == 0:
            raise SystemExit(f"--stage {stage.label!r} 的 host lookup/sync 对照需要正数 host_bytes")


def main(argv: Sequence[str] | None = None) -> int:
    from benchmark.protocol import fingerprint_dataset, write_result_document

    args = _parser().parse_args(argv)
    if args.from_json:
        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        try:
            print(render_payload(payload))
        except SchemaError as e:
            raise SystemExit(str(e)) from e
        return 0
    if not args.model:
        raise SystemExit("真实运行必须提供 --model；--from-json 渲染模式不需要")

    args.workload_label, args.prompt_tokens, args.output_tokens = resolve_workload(args)
    if args.prompt_tokens <= 0 or args.output_tokens <= 0:
        raise SystemExit("--prompt-tokens 与 --output-tokens 必须为正整数")
    if args.hybrid_state_host_lookup not in ("0", "1") or args.hybrid_state_host_sync_restore not in ("0", "1"):
        raise SystemExit("--hybrid-state-host-lookup/--hybrid-state-host-sync-restore 必须为 0 或 1")
    if args.traffic_pattern == "revisit":
        if args.revisit_docs < 1:
            raise SystemExit("--revisit-docs 必须为正整数")
        if args.revisit_prefix_tokens is None:
            args.revisit_prefix_tokens = args.prompt_tokens - args.kvcache_block_size
        if not 0 < args.revisit_prefix_tokens < args.prompt_tokens:
            raise SystemExit("--revisit-prefix-tokens 必须在 (0, prompt_tokens) 内")
        if args.revisit_prefix_tokens % args.kvcache_block_size:
            raise SystemExit("--revisit-prefix-tokens 必须按 kvcache-block-size 对齐")
    else:
        args.revisit_prefix_tokens = None
    if args.warmup_duration_s < 0:
        raise SystemExit("--warmup-duration-s 不能为负")
    if args.measurement_duration_s <= 0 or args.drain_timeout_s <= 0 or args.timeline_bin_s <= 0:
        raise SystemExit("--measurement-duration-s/--drain-timeout-s/--timeline-bin-s 必须为正")
    if args.slo_ttft_ms is None or args.slo_tpot_ms is None:
        default_ttft, default_tpot = _WORKLOAD_SLO.get(args.workload_label, (_DEFAULT_SLO_TTFT_MS, _DEFAULT_SLO_TPOT_MS))
        args.slo_ttft_ms = args.slo_ttft_ms if args.slo_ttft_ms is not None else default_ttft
        args.slo_tpot_ms = args.slo_tpot_ms if args.slo_tpot_ms is not None else default_tpot
    if args.slo_ttft_ms <= 0 or args.slo_tpot_ms <= 0:
        raise SystemExit("--slo-ttft-ms 与 --slo-tpot-ms 必须为正数")

    rates = parse_float_list(args.rates, name="rates")
    seeds = parse_seed_list(args.seeds)
    if args.profile == "confirmation":
        if len(seeds) < 3:
            raise SystemExit("confirmation 至少需要 3 个 seed")
        if args.measurement_duration_s < 120:
            raise SystemExit("confirmation 的 --measurement-duration-s 至少为 120")
    resolve_engine_knobs(args)  # 提前校验旋钮冲突，避免跑了半小时才失败
    default_stage = _stage_from_args(args)
    stages = [parse_stage_spec(text, default_stage) for text in args.stage] if args.stage else [default_stage]
    labels = [stage.label for stage in stages]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"--stage 标签必须互不相同：{labels}")
    for stage in stages:
        if not stage.model:
            raise SystemExit(f"--stage {stage.label!r} 没有 model，且顶层 --model 也为空")
    _validate_hybrid_swap_budgets(stages)
    _validate_hybrid_prefix_stages(stages)
    expand_cells(stages, rates, seeds)  # 提前校验 (stage, rate, seed) 无重复

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stages": [
            {"label": stage.label, "spec": stage.to_json(), "rates": _run_stage(args, stage, rates, seeds)}
            for stage in stages
        ],
    }
    print(render_payload(payload))

    if args.json:
        config = _config_for_manifest(args, stages, rates, seeds)
        dataset_fingerprint = fingerprint_dataset(
            [
                {"kind": "synthetic_open_loop", "stage": stage.label, "rate": rate, "seed": seed}
                for stage in stages
                for rate in rates
                for seed in seeds
            ]
        )
        artifact_path = args.model if len(stages) == 1 and args.quantization == "w8a8" else None
        result, manifest = write_result_document(
            args.json,
            payload,
            config=config,
            artifact_path=artifact_path,
            dataset_fingerprint=dataset_fingerprint,
            warmup=0,
            repeats=len(seeds),
        )
        print(f"# 结果 {result}")
        print(f"# manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT))
    raise SystemExit(main())
