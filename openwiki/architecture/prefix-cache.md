---
type: 前缀缓存策略
title: 空闲前缀块复用与 ARC 替换
description: 说明前缀缓存如何复用完整、已哈希且引用归零的 KV 物理块，以及默认 ARC 如何通过 T1/T2 和 B1/B2 ghost 在近期性与频率之间自适应。
tags: [prefix-cache, arc, kv-cache, eviction, scheduling]
openwiki:
  roles: [architecture, domain, testing]
  change_kinds: [prefix-cache, cache-policy, lifecycle]
  source_paths: [myvllm/config.py, myvllm/preflight.py, myvllm/engine/kv/prefix_cache.py, myvllm/engine/kv/block_manager.py]
  symbols: [prefix_cache_eviction_policy, FreeBlockQueue, ArcFreeBlockQueue, BlockManager.allocate, BlockManager.hash_blocks]
  test_paths: [tests/engine/kv_cache/test_prefix_arc.py, tests/engine/kv_cache/test_prefix_evictor.py, tests/engine/kv_cache/test_block_manager_prefix.py]
  invariants: [只有完整且已注册链式 hash 的块可跨请求复用，开放尾块不共享。, 空闲且无 hash 的物理块始终优先于可缓存前缀块被覆盖。, ARC 仅管理空闲前缀块；active blocks 不可作为 victim，但其待兑现分区归属参与容量与替换决策。]
  validation_commands: [uv run pytest tests/engine/kv_cache/test_prefix_arc.py tests/engine/kv_cache/test_prefix_evictor.py tests/engine/kv_cache/test_block_manager_prefix.py -q]
---

# 空闲前缀块复用与 ARC 替换

本页是 `prefix_cache_eviction_policy` 的 canonical home，适用于修改前缀命中、空闲 KV 池或替换策略。它描述的不是运行中序列的有损 active-KV 回收：后者由 `PagedEvictionRunner` 在压力状态下操作，见[分页 KV Cache](kv-cache.md)。这里的对象是**引用归零但仍保留完整内容 hash 的物理 KV 块**；它们可被后续请求按完整前缀复活，或在需要新容量时被覆盖。

这条机制还为[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)提供 attention KV 一侧的内容身份：GDN checkpoint 使用同一链式 block hash，但 KV 命中不能单独证明 hybrid 前缀可恢复，必须再夹紧到存在一致 GDN checkpoint 的 token 边界。

## 可复用块的身份与生命周期

```mermaid
stateDiagram-v2
    [*] --> UncachedFree
    UncachedFree --> Active: 分配
    Active --> Published: 完整块写入并 hash_blocks
    Published --> Shared: 其他请求完整前缀命中
    Shared --> Published: 引用减少但仍被使用
    Published --> CachedFree: ref_count 归零
    CachedFree --> Active: 前缀命中复活
    CachedFree --> UncachedFree: 被选为 victim 并覆盖
    Active --> UncachedFree: 未发布临时块释放
```

`BlockManager` 维护物理 block、`hash_to_block_id` 与引用计数；`FreeBlockQueue` 只管理可分配的空闲 block。`can_allocate()` 以链式 hash 查找请求的完整前缀，`allocate()` 对命中页增加 `ref_count` 并将空闲块从 queue 取回；尾页不共享。执行后 `hash_blocks()` 只注册刚刚写满的页，并在同批相同内容完成后合并临时副本，避免多个物理块携带相同 hash。引用归零时块进入 free queue，但其 hash/token 元数据仍保留，因此后续完整前缀可复活它。

若块被新内容覆盖，`_allocate_block()` 会先移除旧 hash，再 reset 为新的 `ref_count=1`。未发布的 decode 尾块没有内容身份，按 `content_hash=-1` 分配；不能为替换策略伪造 hash。发生 active KV 驱逐后 `eviction_dirty=True` 会阻止该序列再向前缀索引注册块，因为中间页已被删除，链式前缀已断裂。

## 三种空闲池策略

`Config.prefix_cache_eviction_policy` 默认是 `"arc"`，preflight 只接受 `"legacy"`、`"lru"`、`"arc"`，未知值显式报错。`Scheduler` 将该值传给 `BlockManager`，后者通过 `make_free_block_queue()` 构造策略；这不是在 cache miss 时自动 fallback 的选择。

| 策略 | 空闲缓存块的选择 | 用途和边界 |
|---|---|---|
| `legacy` | FIFO；它可能先取走已缓存块 | 历史基线，不具有“优先用纯空块”的现代策略语义 |
| `lru` | 优先纯空块；缓存块按 `last_accessed`，同时间先较深前缀、再 `block_id` | 最近性基线 |
| `arc` | 优先纯空块；缓存块在 T1/T2 中按自适应目标选择 | 默认生产策略，结合最近性和重复访问学习 |

对于 indexed 策略，`pop_victim()` 总是先从 `block.hash == -1` 的纯空块取容量；只有纯空块耗尽才牺牲可命中的 cached block。`ref_count>0` 的 active 或共享块不在 free queue，永远不能成为 prefix victim。这个不变式使 prefix cache 的容量竞争只发生在**空闲可复用内容**之间，不能直接释放正在运行请求的 KV。

## ARC 的状态、学习与 active 边界

```mermaid
flowchart LR
    Miss["新的完整内容 miss"] --> T1["T1：近期、低频"]
    Hit["空闲前缀命中复活"] --> T2A["T2 active：待回池"]
    T1 --> T1A["T1 active：分配中"]
    T1A --> T1
    T2A --> T2["T2：频繁"]
    T1 --> Replace["容量不足时 replace"]
    T2 --> Replace
    Replace --> B1["从 T1 淘汰：B1 ghost"]
    Replace --> B2["从 T2 淘汰：B2 ghost"]
    B1 --> AdaptUp["下次同 hash miss：增大 target_t1"]
    B2 --> AdaptDown["下次同 hash miss：减小 target_t1"]
    AdaptUp --> T2A
    AdaptDown --> T2A
```

`ArcFreeBlockQueue` 将可复用的空闲块分为 T1（recent/low-frequency）与 T2（frequent/high-frequency），并用 B1/B2 保存被淘汰内容的 ghost hash。`target_t1` 是近期分区目标；B1 ghost hit 以作者的整数学习率增加它，B2 ghost hit 降低它。两类 ghost 互斥，命中时先调整目标、再移出 ghost，并令新分配块进入 T2 的 active 登记。

关键的实现边界是 active block 不可替换，却不能从 ARC 容量模型中消失：块在从 free queue 分配时登记在 `_t1_active` 或 `_t2_active`，只有引用归零回到空闲池时才兑现为 T1/T2。前缀命中从空闲 T1/T2 取回块时会进入 T2 active，表示一次复用提升频率地位；同批重复前缀合并使用 `claim_for_merge()`，保留 canonical 的原分区而不把合并误记为一次 cache hit。块被覆盖成无 hash 时会清除其 active 登记，防止新内容继承旧内容的学习史。

ARC 的排序元数据来自 host-side `Block`：`last_accessed`、完整前缀深度 `num_hashed_tokens`、`block_id` 与 content hash；它不读写 GPU KV tensor。策略统计可观察空闲/已缓存块数、prefix evictions、revivals、T1/T2/ghost 大小、ghost hit 与 `target_t1`。这些是机制诊断，不是端到端收益证明。

## 与请求调度、GDN 和 active eviction 的关系

- `Scheduler` 的新请求 admission 最终依赖 `BlockManager.can_allocate()`；前缀命中减少 fresh prefill 的物理页需求，但只有完整已注册页可命中。请求运行中的 decode 追加页仍是 mutable、hashless 分配。
- Qwen3.5 在 KV 命中外还必须匹配 GDN checkpoint。`GDNCheckpointManager` 会从最长 KV 命中前缀回扫到最近可恢复 checkpoint；所以 ARC 保住 KV hash 并不等于直接跳过同长度 prefill，详见[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)。
- active-KV `PagedEvictionRunner` 只选择完整、非近期、`ref_count==1` 的 running 页以实际回收一页，并会令该序列 `eviction_dirty`；它是压力下的有损策略，与 ARC 对 free cached pages 的无损复用/替换分开统计和验证，详见[分页 KV Cache](kv-cache.md)。

## 变更配方与验证

修改策略时，先从 `FreeBlockQueue` protocol 与 `make_free_block_queue()` 开始，再检查 `BlockManager._allocate_block()` 是否为真正的新内容传入 content hash、`allocate()` 的 hit/revival、`_merge_duplicate_block()` 的同批合并、`deallocate()` 的回池，以及 `hash_blocks()` 的发布条件。新增策略也必须接入 `Config` 和 preflight 的显式合法值，不能仅新增一个类而让用户无法选用。

行为测试应覆盖：纯空块优先、前缀命中后的 T2 提升、T1/T2 victim 对应的 B1/B2 ghost、B1/B2 命中的双向 `target_t1` 调整、active block 从不成为 victim、同批重复前缀只保留一个 canonical 链、覆盖后不继承历史，以及配置到 scheduler 的真实接线。`tests/engine/kv_cache/test_prefix_arc.py` 的稳定测试名已按这些不变式组织；`test_prefix_evictor.py` 还钉住三种策略的空闲队列基线与默认值。

```bash
uv run pytest tests/engine/kv_cache/test_prefix_arc.py tests/engine/kv_cache/test_prefix_evictor.py tests/engine/kv_cache/test_block_manager_prefix.py -q
```

这是替换语义、block 生命周期和配置接线的最小验证。只有改变 prefix cache 的性能主张、请求到达负载或统计口径时，才应再遵循[性能基准协议](../profiling/benchmarks.md)运行条件性 serving/trace 实验；不要把单元测试中的 ARC 机制差异直接表述为吞吐或 TTFT 收益。
