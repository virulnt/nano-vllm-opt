"""记录 `GPUWorker` 资源分配的预算分子并推导 KV 池块数。"""

from myvllm.engine.kv.layout import kv_block_bytes


def probe_kv_budget():
    """挂钩 `GPUWorker` 调用的 planner，返回一个在分配瞬间被填充的 dict。

    必须在构造 LLM **之前**调用。`GPUWorker` 必须在分配时从
    `runtime_memory.plan_runtime_memory` 解析 planner；按名字直接导入会绕过此探针。
    挂钩只读不改，分配逻辑仍走原实现。
    """
    from myvllm.engine import runtime_memory

    probe: dict = {}
    original = runtime_memory.plan_runtime_memory

    def traced(config, before_gdn, after_gdn=None):
        plan = original(config, before_gdn, after_gdn)
        if after_gdn is not None:
            probe.update(
                total_bytes=after_gdn.total,
                used_bytes=after_gdn.total - after_gdn.free,
                peak_bytes=after_gdn.peak,
                current_bytes=after_gdn.current,
                utilization=config.gpu_memory_utilization,
                kv_block_bytes=plan.kv_block_bytes,
                budget_bytes=plan.kv_budget_bytes,
            )
            runtime_memory.plan_runtime_memory = original
        return plan

    runtime_memory.plan_runtime_memory = traced
    return probe


def budget_cell(llm, probe: dict) -> dict:
    """把探针记录组装成可入 JSON 的一行；探针为空（未挂上）时返回空 dict。"""
    if not probe:
        return {}
    config = llm.config
    block_bytes = probe.get("kv_block_bytes") or kv_block_bytes(
        config.hf_config,
        config.kvcache_block_size,
        config.kvcache_dtype,
        enable_eviction_score=config.kv_eviction_min_retained_tokens is not None,
    )
    budget = probe["budget_bytes"]
    # 环境占用 = 本进程 torch 已分配之外的一切：桌面、其他进程、本进程 CUDA context。
    env = probe["used_bytes"] - probe["current_bytes"]
    return {
        "kv_block_bytes": block_bytes,
        "budget_bytes": budget,
        "weights_bytes": probe["current_bytes"],
        "activation_peak_bytes": probe["peak_bytes"] - probe["current_bytes"],
        "env_occupied_bytes": env,
        "total_bytes": probe["total_bytes"],
        # 上界：环境占用全部退还（含不可释放的 CUDA context）时能拿到的块数。
        "blocks_at_zero_env": (budget + env) // block_bytes,
    }
