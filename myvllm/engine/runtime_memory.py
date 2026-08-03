"""运行时显存容量规划与资源分配；规划保持纯函数，CUDA 分配集中在本模块。"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from myvllm.engine.hybrid.offload import HybridPrefixOffloadPool
from myvllm.engine.hybrid.prefix import is_hybrid_model
from myvllm.engine.hybrid.state import (
    HybridStateCheckpointPool,
    HybridStatePool,
    bind_hybrid_checkpoints_to_modules,
    bind_hybrid_state_to_modules,
    host_checkpoint_capacity,
    hybrid_checkpoint_bytes,
    hybrid_state_bytes,
)
from myvllm.engine.hybrid.swap import (
    HybridSwapManager,
    SwapHostGeometry,
    chunk_blocks_for_budget,
    kv_block_transfer_bytes,
    planned_swap_geometry,
)
from myvllm.engine.kv.backend import flash_prefill_workspace_tokens
from myvllm.engine.kv.layout import _kv_dims, bind_kv_cache_to_modules, build_kv_cache, kv_block_bytes


@dataclass(frozen=True)
class MemoryProfile:
    total: int
    free: int
    peak: int
    current: int


@dataclass(frozen=True)
class RuntimeMemoryPlan:
    gdn_active_slots: int
    gdn_checkpoint_slots: int
    gdn_staging_slots: int
    gdn_resident_bytes: int
    prefix_host_capacity: int
    swap_staging_reserve: int
    kv_block_bytes: int
    kv_transfer_block_bytes: int
    swap_chunk_blocks: int
    max_blocks_per_checkpoint: int
    num_kv_blocks: int
    kv_budget_bytes: int
    prefill_workspace_reserve: int = 0


@dataclass(frozen=True)
class RuntimeResources:
    kv_cache: torch.Tensor
    kv_scale_cache: torch.Tensor | None
    kv_score_sum: torch.Tensor | None
    hybrid_state_pool: HybridStatePool | None
    hybrid_state_checkpoints: HybridStateCheckpointPool | None
    hybrid_prefix_offload: HybridPrefixOffloadPool | None
    hybrid_swap_manager: HybridSwapManager | None


def sample_memory_profile() -> MemoryProfile:
    """采样当前 CUDA allocator 状态；调用方决定采样所在的资源分配边界。"""
    free, total = torch.cuda.mem_get_info()
    stats = torch.cuda.memory_stats()
    return MemoryProfile(
        total=total, free=free, peak=stats["allocated_bytes.all.peak"], current=stats["allocated_bytes.all.current"]
    )


def _spare_state_slots(config) -> int:
    """每条序列在已提交槽之外需要的验证槽数：MTP 投机为 k，否则为 0。"""
    return config.num_speculative_tokens if getattr(config, "speculative_method", None) == "mtp" else 0


def plan_runtime_memory(
    config, before_gdn: MemoryProfile, after_gdn: MemoryProfile | None = None
) -> RuntimeMemoryPlan:
    """计算 GDN/KV/swap 的固定资源几何。

    GDN active/checkpoint pool、host-prefix staging 和 swap staging 都与前向同时常驻，
    必须在推导 KV block 数之前扣除；等 KV 池吃满预算后才在首次 capture 分配会 OOM。
    """
    hf_config = config.hf_config
    # 检查点池与 staging 按检查点格式计字节，active pool 恒为 FP32 活动态；三者都是前向必须常驻的显存。
    checkpoint_slots = (
        config.hybrid_state_cache_slots if is_hybrid_model(hf_config) and config.enable_prefix_cache else 0
    )
    host_capacity = (
        host_checkpoint_capacity(
            hf_config, config.hybrid_state_host_bytes, config.hybrid_state_checkpoint_dtype
        )
        if is_hybrid_model(hf_config)
        else 0
    )
    staging_slots = config.hybrid_state_host_staging_slots if host_capacity else 0
    # MTP 投机时每条序列额外持有 k 个验证槽（见 HybridStatePool），活动池按 1+k 倍规划。
    active_slots = config.max_num_seqs * (1 + _spare_state_slots(config)) if is_hybrid_model(hf_config) else 0
    resident = (
        hybrid_state_bytes(hf_config, active_slots, config.hybrid_state_active_dtype)
        + hybrid_checkpoint_bytes(hf_config, checkpoint_slots + staging_slots, config.hybrid_state_checkpoint_dtype)
        if active_slots
        else 0
    )
    before_available = (
        int(before_gdn.total * config.gpu_memory_utilization)
        - (before_gdn.total - before_gdn.free)
        - max(0, before_gdn.peak - before_gdn.current)
    )
    if active_slots and resident >= before_available:
        raise MemoryError(
            f"GDN state pool 需要 {resident / 2**20:.1f} MiB（active {active_slots} + checkpoint {checkpoint_slots} 槽位），但当前 cache budget 仅剩 "
            f"{max(0, before_available) / 2**20:.1f} MiB；请降低 max_num_seqs={config.max_num_seqs}、"
            f"hybrid_state_cache_slots={config.hybrid_state_cache_slots} 或 hybrid_state_host_staging_slots={staging_slots}"
        )
    enable_score = config.kv_eviction_min_retained_tokens is not None
    block_bytes = kv_block_bytes(hf_config, config.kvcache_block_size, config.kvcache_dtype, enable_score)
    transfer_bytes = kv_block_transfer_bytes(hf_config, config.kvcache_block_size, config.kvcache_dtype)
    max_blocks = (config.max_model_len + config.kvcache_block_size - 1) // config.kvcache_block_size
    swap_reserve = 0
    if config.preemption_recovery == "hybrid_swap":
        # 一个 KV chunk、一份 GDN state 和 index 表会与前向同时常驻；chunk 至多一个
        # 满长度 checkpoint，按上界预留，避免 KV 池静默超出 gpu_memory_utilization。
        swap_reserve = (
            min(config.hybrid_swap_chunk_bytes, max_blocks * block_bytes)
            + hybrid_state_bytes(hf_config, 1, config.hybrid_state_active_dtype)
            + config.hybrid_swap_max_checkpoints * max_blocks * torch.int64.itemsize
        )
    # 量化 KV 走 flash-attn 分页 prefill 时，每次调用把本段 8-bit 页反量化成模型 dtype 的 K/V 临时页。
    # runner 按 flash_prefill_workspace_tokens 切段，所以峰值有界；预热只跑单行新鲜 prefill，采不到它，
    # 不预留的话 KV 池吃满预算后，重算长上下文的分块 prefill 会在运行中 OOM。materialize 只输出
    # fp16 / bf16，按 2 字节计。
    workspace_reserve = 0
    if config.quantized_prefill_backend == "flash_attn":
        _, kv_heads, head_dim = _kv_dims(hf_config)
        workspace_reserve = flash_prefill_workspace_tokens(config.max_model_len) * kv_heads * head_dim * 2 * 2
    profile = after_gdn or before_gdn
    budget = int(
        profile.total * config.gpu_memory_utilization - (profile.total - profile.free) - profile.peak + profile.current
    )
    auto_num_blocks = (budget - swap_reserve - workspace_reserve) // block_bytes
    if config.num_kvcache_blocks == -1:
        num_blocks = auto_num_blocks
    elif config.num_kvcache_blocks <= 0:
        raise ValueError("num_kvcache_blocks 必须为 -1（auto）或正数")
    elif config.num_kvcache_blocks > auto_num_blocks:
        raise MemoryError(
            f"请求的 KV blocks 超过当前安全显存上限：requested={config.num_kvcache_blocks}，auto={auto_num_blocks}"
        )
    else:
        num_blocks = config.num_kvcache_blocks
    assert num_blocks > 0
    return RuntimeMemoryPlan(
        active_slots,
        checkpoint_slots,
        staging_slots,
        resident,
        host_capacity,
        swap_reserve,
        block_bytes,
        transfer_bytes,
        min(config.hybrid_swap_chunk_bytes // transfer_bytes, max_blocks)
        if config.preemption_recovery == "hybrid_swap"
        else 0,
        max_blocks,
        num_blocks,
        budget,
        workspace_reserve,
    )


def allocate_hybrid_state_resources(
    plan: RuntimeMemoryPlan, config, model, device
) -> tuple[HybridStatePool | None, HybridStateCheckpointPool | None, HybridPrefixOffloadPool | None]:
    """按规划分配 GDN 资源；KV 块数必须在随后第二次采样后推导。"""
    if not plan.gdn_active_slots:
        return None, None, None
    state_pool = HybridStatePool(
        config.hf_config,
        plan.gdn_active_slots,
        device,
        config.hybrid_state_active_dtype,
        spare_slots_per_sequence=_spare_state_slots(config),
    )
    bind_hybrid_state_to_modules(model, state_pool)
    checkpoints = (
        HybridStateCheckpointPool(
            config.hf_config, plan.gdn_checkpoint_slots, device, config.hybrid_state_checkpoint_dtype
        )
        if plan.gdn_checkpoint_slots
        else None
    )
    if checkpoints is not None and config.hybrid_state_materialization == "in_kernel":
        bind_hybrid_checkpoints_to_modules(model, checkpoints)
    offload = (
        HybridPrefixOffloadPool(
            state_pool,
            config.hf_config,
            plan.prefix_host_capacity,
            plan.gdn_staging_slots,
            checkpoints,
            config.hybrid_state_checkpoint_dtype,
        )
        if plan.prefix_host_capacity
        else None
    )
    if offload is not None:
        print(
            "HYBRID_PREFIX_HOST_POOL "
            + json.dumps(
                {
                    "checkpoints": plan.prefix_host_capacity,
                    "host_bytes": offload.host_bytes,
                    "staging_slots": plan.gdn_staging_slots,
                    "staging_bytes": offload.staging_bytes,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return state_pool, checkpoints, offload


def allocate_runtime_resources(
    plan: RuntimeMemoryPlan,
    config,
    model,
    device,
    state_resources: tuple[HybridStatePool | None, HybridStateCheckpointPool | None, HybridPrefixOffloadPool | None]
    | None = None,
    extra_kv_modules: tuple = (),
) -> RuntimeResources:
    """分配 KV/swap 并将唯一 resolved block 数回写给 scheduler 和 benchmark。

    ``extra_kv_modules`` 是主模型之外、共用同一 block table 的注意力模块（MTP draft），按顺序接续层号。
    """
    if state_resources is None:
        state_resources = allocate_hybrid_state_resources(plan, config, model, device)
    state_pool, checkpoints, offload = state_resources
    config.num_kvcache_blocks = plan.num_kv_blocks
    enable_score = config.kv_eviction_min_retained_tokens is not None
    payload, scale_cache, score_sum = build_kv_cache(
        config.hf_config,
        plan.num_kv_blocks,
        config.kvcache_block_size,
        config.kvcache_dtype,
        device,
        enable_score,
    )
    bound_layers = bind_kv_cache_to_modules(model, payload, scale_cache, score_sum)
    for module in extra_kv_modules:
        bound_layers = bind_kv_cache_to_modules(module, payload, scale_cache, score_sum, start_layer=bound_layers)
    if bound_layers != payload.shape[1]:
        raise RuntimeError(f"KV cache 绑定层数应为 {payload.shape[1]}，实际 {bound_layers}")
    swap = None
    if config.preemption_recovery == "hybrid_swap":
        if state_pool is None:
            raise RuntimeError("hybrid_swap 需要 Qwen3.5 GDN state pool")
        if config.hybrid_swap_host_bytes is None:
            raise RuntimeError("hybrid_swap host 预算未通过 Config 校验")
        measured_chunk_blocks = chunk_blocks_for_budget(
            payload,
            scale_cache,
            config.hybrid_swap_chunk_bytes,
            plan.max_blocks_per_checkpoint,
            plan.kv_transfer_block_bytes,
        )
        if measured_chunk_blocks != plan.swap_chunk_blocks:
            raise RuntimeError(
                "hybrid swap chunk 规划与分配几何不一致："
                f"plan={plan.swap_chunk_blocks}，allocated={measured_chunk_blocks}"
            )
        swap = HybridSwapManager(
            payload,
            scale_cache,
            state_pool,
            config.hybrid_swap_max_checkpoints,
            plan.max_blocks_per_checkpoint,
            plan.swap_chunk_blocks,
            config.hybrid_swap_host_bytes,
        )
        # preflight 按 planned_swap_geometry 推导 auto 份数；这里用同一函数重算并与实际分配逐项
        # 核对，否则「lease 不先于页耗尽」的推导前提不成立。显式份数同样核对：几何是 manager 的输入。
        planned = planned_swap_geometry(
            config.hf_config,
            config.kvcache_block_size,
            config.kvcache_dtype,
            config.max_model_len,
            config.hybrid_swap_chunk_bytes,
            config.hybrid_state_active_dtype,
        )
        allocated = SwapHostGeometry(
            swap.host_page_bytes, swap.gdn_checkpoint_bytes, swap.max_blocks_per_checkpoint, swap.chunk_blocks
        )
        if allocated != planned:
            raise RuntimeError(f"hybrid swap host 页几何与 preflight 推导不一致：planned={planned}，allocated={allocated}")
        print("HYBRID_SWAP_HOST_POOL " + json.dumps(swap.host_pool_stats(), sort_keys=True), flush=True)
    return RuntimeResources(payload, scale_cache, score_sum, state_pool, checkpoints, offload, swap)
