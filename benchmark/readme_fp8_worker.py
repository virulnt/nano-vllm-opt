"""README 最终 FP8 批次的测量 worker：稳态 decode 与 KV 容量。

编排与统计在 `benchmark/`；这里只做「建一次引擎、跑一格、回填真实配置」。
每格必须是刚启动的独立进程：同进程串行建两个引擎会带进 allocator 与 autotune 状态，
让后建的那格测到的不是它自己的配置。
"""

from __future__ import annotations

import os
from typing import Any

# 编排侧规定了哪些字段必须回填；两边共用同一份清单，避免各记一半。
from benchmark.config import (
    MTP_FIELDS,
    RESOLVED_CONFIG_FIELDS,
    engine_config_kwargs,
    fixed_backend_fields,
    synthetic_prompt_tokens,
)


def resolved_config(config) -> dict[str, Any]:
    """从真实 `Config` 取回执行路径。缺字段直接暴露，不用请求值补。"""
    out: dict[str, Any] = {}
    fields = RESOLVED_CONFIG_FIELDS
    if getattr(config, "speculative_method", None) == "mtp":
        fields += MTP_FIELDS
    for name in fields:
        if not hasattr(config, name):
            raise AttributeError(f"Config 没有字段 {name}，回填清单与引擎已经不同步")
        out[name] = getattr(config, name)
    return {**out, **fixed_backend_fields(config.quantization, config.kvcache_dtype)}


def hybrid_state_allocation(engine) -> dict[str, int]:
    """从已分配张量读取 GDN active/checkpoint/host/staging 的真实槽位与字节。"""
    runner = getattr(engine, "model_runner", None)
    if runner is None:  # CPU unit-test scorer 不构造真实 ModelRunner。
        return {name: 0 for name in (
            "active_slots", "active_bytes", "checkpoint_slots", "checkpoint_bytes",
            "host_checkpoint_slots", "host_bytes", "staging_slots", "staging_bytes",
        )}

    active = getattr(runner, "hybrid_state_pool", None)
    checkpoints = getattr(runner, "hybrid_state_checkpoints", None)
    # CPU 层只挂在 worker.resources 上，runner 只绑定 active/checkpoint 两个 GPU 池；
    # 从 runner 读会恒得 None，host/staging 静默报 0。
    resources = getattr(getattr(engine, "worker", None), "resources", None)
    offload = getattr(resources, "hybrid_prefix_offload", None)
    return {
        "active_slots": 0 if active is None else active.capacity,
        # 活动池字段随格式变（FP32 / FP8 负载 + 缩放因子），与检查点池一样按字段表计字节。
        "active_bytes": 0 if active is None else active.capacity * active.layout.bytes_per_slot(),
        "checkpoint_slots": 0 if checkpoints is None else checkpoints.capacity,
        # 检查点池字段随格式变（FP32 / FP8），按池自己的字段表计字节。
        "checkpoint_bytes": 0 if checkpoints is None else checkpoints.capacity * checkpoints.layout.bytes_per_slot(),
        "host_checkpoint_slots": 0 if offload is None else offload.capacity,
        "host_bytes": 0 if offload is None else offload.host_bytes,
        "staging_slots": 0 if offload is None else offload.staging_slots,
        "staging_bytes": 0 if offload is None else offload.staging_bytes,
    }


def compile_mode() -> dict[str, Any]:
    """记录本进程的 compile 环境。

    pytest 路径会把 `TORCH_COMPILE_DISABLE` 默认设为 `"1"`；本 worker 不经 pytest
    运行，所以这里记的是进程里真实生效的值，
    而不是某个默认约定。
    """
    return {
        "torch_compile_disable": os.environ.get("TORCH_COMPILE_DISABLE", ""),
        "enforce_eager_env": os.environ.get("NANO_VLLM_ENFORCE_EAGER", ""),
    }


def op_readme_fp8_cell(req) -> dict:
    """一格稳态 decode 观测（Table 1 / Table A TPOT 共用）。

    引擎参数**整份**来自编排层的 `engine_kwargs`，不在这里补默认值、也不按模型
    路径名推断任何开关：这一格声称测的配置，必须与真正传进 `LLM` 的一致。
    """
    import torch

    from myvllm import LLM, SamplingParams
    from benchmark.serving_common import warmup_shapes
    from benchmark.steploop import run_decode_diagnostic
    from benchmark.engine import close_engine

    cfg = req.config
    engine_kwargs = dict(cfg["engine_kwargs"])
    workload = dict(cfg["workload"])
    concurrency = int(cfg["concurrency"])
    prompt_len = int(workload["prompt_tokens"])
    output_len = int(workload["output_tokens"])
    mode = str(workload.get("mode", "decode"))

    # 派生值只在冻结配置没给的时候兜底：容量子协议要用自己的 utilization 与并发，
    # 让它显式压过这里的推导，而不是反过来。
    derived = {
        "max_model_len": prompt_len + output_len + 64,
        "max_num_batched_tokens": prompt_len + output_len + 64,
        "max_num_seqs": max(concurrency, 8),
    }
    engine_kwargs = {**derived, **engine_kwargs}

    base = {"status": "error", "observation": {}, "resolved_config": {},
            "stdout": "", "stderr": "", "error": ""}

    try:
        engine = LLM(cfg["model_path"], **engine_config_kwargs(engine_kwargs))
    except (RuntimeError, ValueError, AssertionError, torch.cuda.OutOfMemoryError) as exc:
        return {**base, "error": f"engine_failed: {exc!r}"}

    try:
        if mode == "capacity":
            # 容量档只建引擎、读实际分配，不做计时：权重字节数与 KV 槽位都与
            # decode 无关，跑一遍解码只会多占用一次 GPU 时间并引入无关抖动。
            weight_bytes = sum(
                p.numel() * p.element_size() for p in engine.model_runner.model.parameters()
            )
            observation = {
                "weight_bytes": weight_bytes,
                "weight_gib": weight_bytes / 2**30,
                "kv_blocks": engine.config.num_kvcache_blocks,
                "kv_tokens_capacity": (engine.config.num_kvcache_blocks
                                       * engine.config.kvcache_block_size),
                "kvcache_block_size": engine.config.kvcache_block_size,
                "hybrid_state_allocation": hybrid_state_allocation(engine),
            }
            if engine.config.speculative_method == "mtp":
                runner = engine.model_runner
                head = runner._draft_head
                observation["mtp_layer_parameter_bytes"] = sum(p.nbytes for p in runner.mtp.parameters())
                observation["mtp_fp8_draft_head_bytes"] = sum(
                    t.nbytes for t in (head.weight, head.weight_scale) if t is not None
                ) if head.weight_scale is not None else None
            return {
                "status": "ok", "observation": observation,
                "resolved_config": resolved_config(engine.config),
                "compile_mode": compile_mode(),
                "stdout": "", "stderr": "", "error": "",
            }

        def params(tokens):
            return SamplingParams(temperature=0.0, max_tokens=tokens, ignore_eos=True)

        # FP8 GEMM 与 producer 的 autotune、CUDA kernel 的 lazy 初始化都必须落在计时
        # 窗口之外：一次调优会整段掉进某个 token 间隔，测到的是调优而不是推理。
        warmup_shapes(engine, params, prompt_len, max_batch=concurrency)

        prompts = synthetic_prompt_tokens(concurrency, prompt_len)
        stats_before = (engine.scheduler.stats.preemptions,
                        engine.scheduler.stats.recomputed_prefill_tokens)
        summary = run_decode_diagnostic(engine, prompts, params(output_len)).summary()
        # 抢占计数随每格落盘：稳态 TPOT 的前提是这段窗口里没有发生抢占重算，
        # 靠"容量够大所以应该不会"推断不算证据，被抢占的那格 TPOT 是另一件事。
        stats_after = (engine.scheduler.stats.preemptions,
                       engine.scheduler.stats.recomputed_prefill_tokens)
        observation = {
            "tpot_s": summary["decode_interval_mean_s"],
            "itl_p99_s": summary["decode_interval_p99_s"],
            "output_tok_s": summary["output_tok_s"],
            "output_tokens": summary["output_tokens"],
            "kv_blocks": engine.config.num_kvcache_blocks,
            "kv_tokens_capacity": engine.config.num_kvcache_blocks * engine.config.kvcache_block_size,
            "preemptions": stats_after[0] - stats_before[0],
            "recomputed_prefill_tokens": stats_after[1] - stats_before[1],
            "hybrid_state_allocation": hybrid_state_allocation(engine),
            # 模型自报的实际融合接线；编排层据此核对臂定义，不能拿配置开关代替。
            "producer_fusion_capability": engine.model_runner.model.producer_fusion_capability(),
        }
        return {
            "status": "ok",
            "observation": observation,
            "resolved_config": resolved_config(engine.config),
            "compile_mode": compile_mode(),
            "stdout": "", "stderr": "", "error": "",
        }
    except (RuntimeError, ValueError, AssertionError, torch.cuda.OutOfMemoryError) as exc:
        return {**base, "resolved_config": resolved_config(engine.config),
                "error": f"measurement_failed: {exc!r}"}
    finally:
        close_engine(engine)
