---
type: 混合模型运行时
title: Qwen3.5 text-only 的 GDN 状态、前缀检查点与抢占恢复
description: 说明 Qwen3.5 混合 attention/Gated DeltaNet 模型的独立状态池、内容寻址前缀检查点、可选 CPU 层和请求级 hybrid swap 的所有权与限制。
tags: [engine, qwen35, gdn, prefix-cache, swap]
openwiki:
  roles: [architecture, workflow, testing]
  change_kinds: [lifecycle, prefix-cache, preemption, model]
  source_paths: [myvllm/models/qwen3_5.py, myvllm/engine/hybrid_state.py, myvllm/engine/hybrid_prefix.py, myvllm/engine/hybrid_prefix_offload.py, myvllm/engine/hybrid_swap.py, myvllm/config.py]
  symbols: [Qwen3_5ForCausalLM, HybridStatePool, HybridStateCheckpointPool, HybridStateIndex, HostCheckpointIndex, HybridSwapManager]
  test_paths: [tests/engine/kv_cache/test_hybrid_state_index.py, tests/engine/kv_cache/test_hybrid_prefix_two_tier.py, tests/engine/hybrid_prefix/test_offload_transfer.py, tests/engine/hybrid_swap/test_state_machine.py]
  invariants: [GDN state 的身份是完整前缀点而非 KV block 区间。, 恢复前 KV 与 GDN 状态必须在同一 token 边界完成。, host 前缀 checkpoint 与 request swap 使用不互借的存储池。, swap 恢复可复用仍驻留且内容一致的 prefix block，但 GDN 始终从请求快照精确恢复。]
  validation_commands: [uv run pytest tests/engine/kv_cache/test_hybrid_state_index.py tests/engine/kv_cache/test_hybrid_prefix_two_tier.py tests/engine/hybrid_swap/test_prefix_coexistence.py -q]
---

# Qwen3.5 text-only 的 GDN 状态、前缀检查点与抢占恢复

`Qwen3_5ForCausalLM` 是 `ModelRunner.MODEL_REGISTRY` 的第三个模型实现。它将官方 multimodal checkpoint 的 `language_model` 映射到 text-only 模型树，忽略 vision/MTP 权重；每层要么是 full attention，要么是 `Qwen3_5GatedDeltaNet`。后者调用 `flash-linear-attention` 的显式 GDN kernel；依赖缺失时抛 `ImportError`，不会回退 PyTorch recurrence。

这条路径改变了[引擎执行](../architecture/engine.md)的状态模型：full-attention 层使用普通分页 KV，而每个 active 请求还拥有 GDN 卷积与 recurrent state。两者共同决定前缀复用和抢占恢复，不能只依据 block table 判断可恢复性。

## 状态与缓存分层

| 资源 | 身份与布局 | 所有者 | 释放或替换语义 |
|---|---|---|---|
| attention KV | token 区间；`[2,L,B,S,Hkv,D]` payload 与可选 scale | `BlockManager` 与 KV backend | 复用、引用计数与块池，见[分页 KV Cache](../architecture/kv-cache.md) |
| active GDN state | 到某个 token 为止的完整请求历史；conv 为模型 dtype，recurrent 为 FP32 | `HybridStatePool`，按 `seq_id` 分配 slot | finish/abort/preempt 后释放，后续租用前清零 |
| GPU 前缀 checkpoint | 某完整前缀点的跨层 state 快照 | `HybridStateCheckpointPool` + `HybridStateIndex` | 以链式 KV block hash 寻址、LRU 替换；pending 不可命中 |
| host 前缀 checkpoint | 同一 GDN state 的 pinned-host 副本 | `HybridPrefixOffloadPool` + `HostCheckpointIndex` | 可选独立层，不与 request swap 共用预算 |
| request swap checkpoint | 一个冻结请求的 raw KV payload/scale 与 GDN state | `HybridSwapManager` | `(seq_id,generation)` 绑定的 lease，恢复后才重新运行 |

`HybridStateIndex` 的 checkpoint 间隔必须不小于 `kvcache_block_size` 且为其整数倍，使快照落在封闭 KV 块末尾并能复用链式 hash。它是**放置策略**而非查询限制：查询会从最长已命中 KV 前缀向后回扫至最近的 checkpoint。KV 命中更深而没有相应 GDN checkpoint 时必须夹紧到可恢复边界，不能使用不完整 state。

## 前缀 checkpoint 生命周期

```mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Pending: reserve
    Pending --> Published: 前向完成并 publish
    Pending --> Free: abort
    Published --> Pinned: acquire
    Pinned --> Published: release
    Published --> Free: LRU 淘汰
```

图示为 `HybridStateIndex` 槽位状态；pin 是对已发布或 pending 槽位的短期保护，防止同一步传输或恢复被替换。`lookup()` 无副作用，命中统计只在实际分配时写入，避免容量重试重复记账。

GPU checkpoint 的保存/载入由 `HybridStateCheckpointPool` 整层复制。可选 host 层不能直接从仍会被下一步前向覆写的 active state 异步 D2H：`HybridPrefixOffloadPool` 必须先在 compute stream D2D 复制到独立 staging，再由 copy stream D2H；恢复也经 staging 回到非连续的跨层 active slot。conv 保持模型 dtype、recurrent 保持 FP32，传输不做转换，否则 prefix hit 与完整重算不再等价。

`hybrid_state_host_bytes > 0` 仅限 Qwen3.5 text-only，并要求 `enforce_eager=True`、`enable_prefix_cache=True`；它可与 `preemption_recovery="hybrid_swap"` 共存，但仍使用独立的内容寻址 host 池。`hybrid_state_host_lookup=False` 是显式的测量对照：仍 capture 但不让查找命中，不能将它描述成自动降级。

## 请求级 hybrid swap

当 `preemption_recovery="hybrid_swap"` 时，scheduler 与 runner 通过窄 hook 协作。它不是前缀缓存层：被搬运的是某个冻结请求的全部可继续运行状态，包括 raw stored KV payload、量化 scale 页和 GDN conv/recurrent state；它们必须代表同一个 token 边界。`Sequence.begin_hybrid_swap()` 冻结 source block 数并递增 generation；`HybridSwapManager` 以 `(seq_id,generation)` 验证每次操作，避免旧 CUDA event 释放后来复用的资源。

```mermaid
stateDiagram-v2
    [*] --> RUNNING
    RUNNING --> SWAPPING_OUT: preempt_hybrid_swap
    SWAPPING_OUT --> SWAPPED: D2H event 完成且释放 source
    SWAPPED --> RESTORING: 计划块复用并开始 H2D
    RESTORING --> RUNNING: KV 和 GDN H2D 完成
    SWAPPING_OUT --> FINISHED: 已确认停止的传输失败或 abort 后完成
    RESTORING --> FINISHED: 已确认停止的传输失败或 abort 后完成
```

图示展示请求级 checkpoint 的状态机；箭头的完成点均由调度边界上的 event 轮询提交。

状态迁移由 `Scheduler` 提交，`ModelRunner`/`HybridSwapManager` 拥有 CUDA copy stream、event、pinned host 页和 lease。D2H 前 source KV block 与 GDN active slot 仍被占有；只有 `poll_swap_out()` 报完成后，scheduler 才 `release_for_swap()` 并释放 source state。H2D 时先规划 block table：内容哈希仍驻留且 token 内容一致的**封闭** prefix block 增加引用而不回传；被覆盖或开放尾块才分配目的块和 H2D。无论 KV 是否命中，GDN 总是从 request checkpoint 精确恢复；H2D 完成、`finish_hybrid_restore()` 排入 compute stream 依赖且 `publish_swap_restore()` 注册块 hash 后，序列才重新进入 waiting 或 running。

这使 swap 和 prefix cache 是正交的 **CURRENT** 路径，而不是互斥特性：换出时共享块仅减本请求引用并保留 hash；换回时可跳过仍驻留块的 host 传输。host prefix checkpoint 与 request swap 仍是预算和生命周期不同、不可借用的两个池：前者按内容 hash/LRU 可被任意请求命中，后者是 `(seq_id,generation)` lease，恢复或清理后释放。

`hybrid_swap_host_bytes` 生效时必须为正；预算或 staging 装不下一块时失败，而非向上取整或静默扩大。`hybrid_swap_overflow` 明确选择 `recompute` 或 `reject`：仅 `HybridSwapCapacityError` 可走前者，内部启动错误不得伪装成容量不足。abort 在 D2H/H2D in-flight 期间只标记该 generation，完成轮询后才暴露资源；已确认停止的传输错误会清理该 generation 并结束请求，无法确认 copy stream 停止会 quarantine scheduler，使后续 `schedule()` 显式失败而不复用可能仍被 DMA 访问的资源。

此模式仅支持 Qwen3.5 text-only、TP=1 和 `enforce_eager=True`。与 prefix cache 共存时，`schedule()` 在有 swap restore 等待时不会让尚无 block table 的新请求抢走恢复所需容量；这保持 FIFO restore 可达，但不阻塞已经持有 block table 的 chunked prefill。

## Qwen3.5 配置与模型边界

- FP16 KV：要求 `attention_backend="flash_attn"` 且 `kvcache_block_size` 是 256 的倍数。
- FP8 per-token-head KV：要求 `attention_backend="triton"`；INT8 KV 不在该模型的允许集合。
- 权重仅支持未量化或 compressed-tensors `w8a8_int8`/`w8a8_fp8`；不支持 active KV eviction 和 speculative decoding。active KV eviction 因而属于通用引擎的 **LEGACY / 对照** 路径，不能写成此模型的当前恢复策略。
- Qwen3.5 FP8 CUDA producer fusion 目前只覆盖 GDN gated RMSNorm → `out_proj` 与 attention gate → `o_proj`。`producer_fusion_capability()` 是实际接线事实源；QKV、MLP `gate_up/down` 不应被写成已融合。

模型层和 W8A8 loader 的完整消费面见[模型与层](../model/layers.md)与[正式 W8A8](../quantization/w8a8.md)。CUDA graph capture、PPL 或端到端性能不是上述状态管理实现自动提供的证据；性能主张仍须按[三层性能分析](../profiling/benchmarks.md)验证。

## 变更与验证

改动 GDN state geometry、checkpoint 身份或迁移时，必须同时检查：active pool 的 slot 生命周期、GPU/host checkpoint 的 reserve/publish/release、scheduler 的 prefix/swap 队列、失败 quarantine 与 `(seq_id,generation)` 保护。只通过张量拷贝对拍不足以证明恢复链可达。

```bash
# CPU：目录、对齐、双层前缀策略与 prefix/swap 共存
uv run pytest tests/engine/kv_cache/test_hybrid_state_index.py tests/engine/kv_cache/test_hybrid_prefix_two_tier.py tests/engine/kv_cache/test_hybrid_prefix_scheduling.py tests/engine/hybrid_swap/test_prefix_coexistence.py -q

# 条件性 GPU：异步传输、分块 staging 与 swap 生命周期
uv run pytest tests/engine/hybrid_prefix/test_offload_transfer.py tests/engine/hybrid_swap/test_state_machine.py tests/engine/hybrid_swap/test_chunked_staging.py tests/engine/hybrid_swap/test_gpu_transfer.py -q
```

普通 `Scheduler` 改动无需默认运行这组 GPU 检查；仅当修改 Qwen3.5 state、前缀恢复、host 预算/传输或 swap 状态机时才需要扩大验证。