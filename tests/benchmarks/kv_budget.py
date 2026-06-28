"""KV 池预算取证：把 `allocate_kv_cache` 的预算分子逐项记录下来。

**为什么必须记这个。** `num_kvcache_blocks` 不是一个环境无关量：

    预算 = total × gpu_memory_utilization − used − peak + current
    块数 = 预算 // kv_block_bytes(dtype)

`used` 含桌面与其他进程占用的显存。在一张 12 GB 的卡上，桌面占掉约 1.9 GB 时
原精度权重跑完只剩三百多 MB 给 KV——此时块数的**个位数变化完全由桌面漂移决定**，
拿来做「INT8 KV 把池翻了几倍」这种跨配置对比会得到不可复现的结论。

本模块给两件东西：

1. `probe_kv_budget()` —— 建 LLM 期间挂钩 `allocate_kv_cache`，记录分子四项；
2. `drift_note()` —— 跨配置一致性判据。预算分子与 `kvcache_dtype` 无关，故同一
   权重下 FP16 与 INT8 两格的分子必须相等，块数比必须落在 block 字节比附近。
   偏离即判为环境漂移，该组数据不得用于跨配置结论。

另给 `blocks_at_zero_env`：把环境占用全部退还后的块数**上界**（连本进程的
CUDA context 也算作可释放，实际达不到）。它回答的是「这个 OOM 是权重造成的，
还是这台机器的桌面造成的」——上界仍不够才是前者。
"""

import torch

from myvllm.engine.kv_layout import kv_block_bytes

# 预算分子跨配置的容许相对偏差。
_BUDGET_TOLERANCE = 0.02


def probe_kv_budget():
    """挂钩 `ModelRunner.allocate_kv_cache`，返回一个在分配瞬间被填充的 dict。

    必须在构造 LLM **之前**调用。挂钩只读不改，分配逻辑仍走原实现。
    """
    import myvllm.engine.model_runner as model_runner

    probe: dict = {}
    original = model_runner.ModelRunner.allocate_kv_cache

    def traced(self):
        free, total = torch.cuda.mem_get_info()
        stats = torch.cuda.memory_stats()
        probe.update(
            total_bytes=total,
            used_bytes=total - free,
            peak_bytes=stats["allocated_bytes.all.peak"],
            current_bytes=stats["allocated_bytes.all.current"],
            utilization=self.config.gpu_memory_utilization,
        )
        model_runner.ModelRunner.allocate_kv_cache = original
        return original(self)

    model_runner.ModelRunner.allocate_kv_cache = traced
    return probe


def budget_cell(llm, probe: dict) -> dict:
    """把探针记录组装成可入 JSON 的一行；探针为空（未挂上）时返回空 dict。"""
    if not probe:
        return {}
    config = llm.config
    block_bytes = kv_block_bytes(
        config.hf_config,
        config.kvcache_block_size,
        config.kvcache_dtype,
        enable_eviction_score=(
            config.kv_eviction_budget_tokens is not None
            and config.kv_eviction_strategy == "score"
        ),
    )
    # 与 model_runner.allocate_kv_cache 的表达式逐字一致，避免两处各算各的。
    budget = int(
        probe["total_bytes"] * probe["utilization"]
        - probe["used_bytes"] - probe["peak_bytes"] + probe["current_bytes"]
    )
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


def blocks_needed(length: int, block_size: int) -> int:
    """装下 length 个 token 需要的块数（末块不满也要整块）。"""
    return -(-length // block_size)


def implied_budget_range(blocks: int, block_bytes: int) -> tuple[int, int]:
    """由实得块数反推预算区间 [blocks×块字节, (blocks+1)×块字节)。

    块数 = 预算 // 块字节，故一个块数对应一段左闭右开的预算区间。
    """
    return blocks * block_bytes, (blocks + 1) * block_bytes


def drift_note(cells: dict[str, dict]) -> str | None:
    """跨配置一致性判据：返回告警文本，一致时返回 None。

    Args:
        cells: {标签: 单格结果}，须含 `kv_blocks` 与 `kv_block_bytes`。
               调用方只应传入**同一权重、同一长度**的若干格（如 B0 与 B2）。

    两条判据，都不含拍脑袋的容差：

    1. **块数区间必须相交**。块数 = 预算 // 块字节，故每格的块数反推出一段预算
       区间；若各格区间的交集为空，就不存在任何一个预算能同时产生这些块数，
       两格必然跑在不同环境下。举例：块字节 36.0 与 18.5625 MiB 时，
       FP16 得 6 块要求预算 ∈ [216, 252) MiB、INT8 得 16 块要求 ∈ [297, 316) MiB，
       两段不相交——「INT8 把池翻了 2.67 倍」不是量化的性质而是环境漂移。
    2. **预算分子必须相等**（有记录时）。分子与 kvcache_dtype 无关，
       相差超过 2% 即为环境漂移的直接证据。
    """
    usable = {k: v for k, v in cells.items()
              if v.get("kv_blocks") and v.get("kv_block_bytes")}
    if len(usable) < 2:
        return None
    notes = []

    ranges = {k: implied_budget_range(v["kv_blocks"], v["kv_block_bytes"])
              for k, v in usable.items()}
    lower = max(lo for lo, _ in ranges.values())
    upper = min(hi for _, hi in ranges.values())
    if lower >= upper:
        detail = "，".join(
            f"{k} {v['kv_blocks']} 块⇒预算 ∈ [{lo / 2**20:.0f}, {hi / 2**20:.0f}) MiB"
            for (k, v), (lo, hi) in zip(usable.items(), ranges.values())
        )
        big, small = (max(usable.items(), key=lambda kv: kv[1]["kv_block_bytes"]),
                      min(usable.items(), key=lambda kv: kv[1]["kv_block_bytes"]))
        ratio = small[1]["kv_blocks"] / big[1]["kv_blocks"]
        notes.append(
            f"块数反推的预算区间无交集（{detail}）——不存在能同时产生这些块数的预算，"
            f"故 {small[0]}/{big[0]} = {ratio:.2f}× 不是量化的性质而是环境漂移"
        )

    budgets = {k: v["budget_bytes"] for k, v in usable.items() if v.get("budget_bytes")}
    if len(budgets) >= 2:
        lo, hi = min(budgets.values()), max(budgets.values())
        if hi - lo > _BUDGET_TOLERANCE * hi:
            detail = "，".join(f"{k} {v / 2**20:.0f} MiB" for k, v in budgets.items())
            notes.append(
                f"预算分子跨配置不一致（{detail}，相差 {(hi - lo) / 2**20:.0f} MiB）"
                f"——分子与 kvcache_dtype 无关，差异来自环境显存漂移"
            )
    return "；".join(notes) if notes else None
