---
type: 缓存架构
title: 分页 KV Cache、INT8 布局与驱逐生命周期
description: 说明 FP16 与 INT8 分页 KV Cache 的物理布局、读写 backend、前缀共享、引用计数及块级驱逐不变式。
tags: [kv-cache, int8, paging, eviction]
---

# 分页 KV Cache、INT8 布局与驱逐生命周期

`kv_layout.py` 是物理张量的唯一布局层；`BlockManager` 管理宿主块引用与前缀索引；`KVCacheBackend` 在一次 attention 调用中先写再读；`PagedEvictionRunner` 仅从 block table 移除完整物理页。四者不能互相替代。

## 物理布局与绑定

对 `L` 层、`B` 个物理块、块大小 `S`、每 rank 的 `Hkv` 个 KV head、head dim `D`：

```text
payload:   [2, L, B, S, Hkv, D]
qparams:   [2, L, B, S, Hkv, 2]
score_sum: [B]
```

首维 `2` 为 K/V。FP16 路径仅分配模型 dtype 的 `payload`；INT8 路径的 `payload.dtype=torch.uint8`，`qparams.dtype=hf_config.dtype`（FP16 或 BF16），尾维固定 `[scale, zero]`，`score_sum.dtype=torch.float32`。`bind_kv_cache_to_modules()` 将第 `layer_id` 层切片同时挂给每个 `Attention` 的 K、V、qparams；每层共享同一个 `score_sum[B]`。

因此 INT8 的量化单位是**在线、逐 token、逐 KV head 的 asymmetric uint8**：同一 `(layer, physical_block, block_offset, kv_head)` 同时索引 payload 向量和 `[scale,zero]`。反量化为 `(payload - zero) * scale`。payload、scale、zero 不得跨块或跨槽复用，其生命周期与物理块完全一致。

## 从 block table 到读写

```mermaid
flowchart TD
    Seq["Sequence block_table"] --> Slot["slot_mapping"]
    Slot --> Store["先写 K V"]
    Store --> Payload["payload 与 qparams 同索引"]
    Payload --> Read["paged prefill 或 decode 读取"]
    Seq --> Context["block_tables 与 context_lens"]
    Context --> Read
    Read --> Score["score_sum 可选累加"]
    Score --> Evict["整块候选和驱逐"]
```

图示对应单次 attention：`Attention.forward()` 从 `Context` 取 metadata，构造 `KVCacheStorage`，然后 backend 必须先 store 再做 attention read。

- `Fp16KVBackend`：先 `store_kvcache`。Triton 下 `block_tables is None` 用 raw K/V 的 `varlen_prefill_triton`，有 block table 用 `paged_prefill_triton`；FlashAttention 下同样按 metadata 传 raw K/V 或 cache 给 `flash_attn_varlen_func`。decode 一律用 paged cache：Triton `paged_decode_triton`，或 FlashAttention `flash_attn_with_kvcache`。
- `CudaInt8KVBackend`：`quantize_and_scatter_int8()` 融合量化写入。fresh prefill 直接读本轮 raw FP K/V；已有前缀或 chunked prefill 使用 `paged_prefill_int8_triton` 读分页 uint8；decode 使用 `paged_decode_int8`。
- `TorchReferenceKVBackend`：以 `scatter_int8_reference` 和 PyTorch attention 做正确性 oracle，非生产 kernel。它的普通 fresh prefill 也可读本轮高精度 K/V；一旦 `block_tables` 存在，paged prefill 和 decode 必须从量化 payload/qparams 页读取。

`Attention.forward()` 不自行挑 kernel：它只以当前进程全局 backend 调 `prefill(q,k,v,storage,Context,scale)` 或 `decode(...)`，传递层绑定 cache、当前 `Context` 和 attention scale。
- INT8 KV 禁止 `attention_backend="flash_attn"`，`build_kv_backend()` 会报错；FlashAttention 缺包也显式 `ImportError`。

backend 会验证 uint8 payload、qparams `payload.shape[:-1]+(2,)`、qparams FP dtype、device 与连续性。故不会把 signed `int8` 或不匹配的 scale 页悄悄解释成 INT8 KV。

## 分配、共享、释放与重用

`BlockManager` 保持 `free_block_ids` 与 `used_block_ids` 互斥。新分配 `_allocate_block()` 先从旧 hash 注册移除，再 `reset()` 为 `ref_count=1`；`Block` 的 hash/token 元数据在引用降为零后仍保留，所以未覆盖的空闲完整页可供 prefix cache 命中。

1. `can_allocate()` 计算链式 hash，只复用完整前缀页，尾页永不跨序列共享。
2. `allocate()` 对命中的已用页增加 `ref_count`，对命中的空闲页重新标为 used；其余页新分配。
3. `hash_blocks()` 只注册刚写满的块。任何驱逐使链式前缀断裂，`eviction_dirty=True` 后本序列停止注册 hash，避免污染 prefix cache。
4. `deallocate()` 对每个 block 减引用；仅 `ref_count==0` 时进入 free 队。它清空 sequence 的块表和缓存进度，但保留物理内容元数据，直到未来重新分配覆盖该页。

INT8 驱逐分数需随物理块重生：宿主进程看不到 GPU 分配事件，故 `ModelRunner.first_write_blocks()` 在 worker 中找出新块首写区间，`_reset_block_scores()` 在同 stream、写入核之前置零。前缀命中块不在此区间，保留其已有分数。

## 驱逐语义

仅 `kvcache_dtype="int8"` 可启用 `kv_eviction_budget_tokens`，且与投机互斥、仅支持 `tp=1`、预算须按 block size 整除。`PagedEvictionRunner` 在 prefill 收口或 decode 新块封闭且超预算时选择候选：可保护沉没块、最近的已封闭块和未封闭尾块；策略为最低 `score_sum` 或最旧块。

`BlockManager.evict()` 的“驱逐”是从**该序列**块表移除并减引用：

- 引用归零：物理页进入 free 队，是真实显存回收 `freed_blocks`。
- 仍被其他序列引用：仅削减本序列 attention 读取范围，是带宽削减 `evicted_blocks`，不是显存回收。

`BlockManager.evict()` 按降序 pop 被选 table index，所以剩余 `block_table` 立即紧凑；每删一页 `num_evicted_tokens += block_size`。`can_append()`/`may_append()` 以 `ceil(retained_tokens/block_size)-len(block_table)` 计算后续所需页，slot、块数和 context 使用 `retained_tokens`，但 RoPE 的位置仍按未删逻辑 token 增长。只要发生任何驱逐，`eviction_dirty=True`，以后 `hash_blocks()` 直接返回，绝不再注册可能断链的前缀 hash。

触发精确分两类：序列首次拥有 completion token 时为 prefill 收口，超预算则一次驱逐至预算；随后只有 `retained_tokens % block_size == 0`（新 decode 块闭合）且超预算才触发。候选先排除可选 sink 块、最近 `recent_window` 个已封闭块和未封闭尾块；候选少于 excess 时记录 `protection_shortfalls`，保护优先，最多驱逐现有候选，绝不为满足预算破坏保护规则。未超预算、仍在 chunked prefill 中、无块表、已结束或 decode 块尚未闭合均不触发。

## 验证

```bash
uv run pytest tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_kv_backend.py -q
uv run pytest tests/engine/kv_cache/test_block_manager_prefix.py tests/engine/kv_cache/test_block_manager_evict.py tests/engine/kv_cache/test_eviction_policy.py -q
uv run pytest tests/kernels/test_store_kvcache_int8.py tests/kernels/test_paged_prefill_int8.py tests/kernels/test_paged_decode_int8.py -q
```

这些测试分别覆盖布局/字节数、fresh/prefix/decode 写读顺序、引用和哈希、驱逐收益分列，以及 INT8 kernel 的形状、极值和 CUDA graph 边界。