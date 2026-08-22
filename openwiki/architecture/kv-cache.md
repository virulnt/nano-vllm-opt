---
type: 缓存架构
title: 分页 KV Cache、8-bit 布局与驱逐生命周期
description: 说明 FP16、scale-only 对称 INT8/FP8 分页 KV Cache 的物理布局、模式分派、融合读写、前缀共享、引用计数及块级驱逐不变式。
tags: [kv-cache, int8, fp8, paging, eviction]
openwiki:
  roles: [architecture, domain]
  change_kinds: [kv-contract, lifecycle, backend]
  source_paths: [myvllm/engine/kv_quant.py, myvllm/engine/kv_layout.py, myvllm/engine/kv_backend.py, myvllm/engine/block_manager.py, operators/kv_cache/triton/store_per_token_head.py]
  symbols: [KVQuantMode, normalize_kvcache_dtype, build_kv_cache, build_kv_backend, KVCacheBackend, QuantizedKVBackend, BlockManager, PagedEvictionRunner]
  test_paths: [tests/engine/kv_cache/test_kv_quant_mode.py, tests/engine/kv_cache/test_kv_layout.py, tests/engine/kv_cache/test_kv_backend.py, tests/engine/kv_cache/test_backend_capability_matrix.py, tests/kernels/test_paged_prefill_quantized_cuda.py, tests/kernels/test_paged_decode_quantized_cuda.py]
  invariants: [8-bit payload 与逐 token 逐 KV head 的 FP32 scale 使用同一物理槽并同生共死。, 正式 INT8 是 scale-only 对称 signed int8；旧非对称 uint8 仅为冻结误差对照。, kvcache_block_size 必须是不小于 16 的 2 的幂。]
  validation_commands: [uv run pytest tests/engine/kv_cache/test_kv_quant_mode.py tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_kv_backend.py -q]
---

# 分页 KV Cache、8-bit 布局与驱逐生命周期

`kv_quant.py` 是配置名与执行模式的唯一事实源，`kv_layout.py` 只管理物理张量，`BlockManager` 管理宿主块引用和前缀索引，[算子子系统](../operators/overview.md)实现实际写读，`PagedEvictionRunner` 只从序列块表移除完整物理页。这些职责不能互相替代。

> **当前契约说明：** 已确认的 feature spec、当前代码、测试和 `docs/optimization-report.md` 均表明，原来的 per-token-per-KV-head 非对称 `uint8 + [scale,zero]` 已被替换。当前正式 INT8 是 **scale-only 对称 signed `torch.int8` + FP32 scale**；旧非对称 `uint8` 不属于引擎执行路径。

## 模式与配置边界

| 配置输入 | 规范名 | `KVQuantMode` | payload | 辅助页 |
|---|---|---|---|---|
| `fp16` | `fp16` | `NONE` | 模型 dtype | 无 |
| `int8` 或 `int8_per_token_head` | `int8_per_token_head` | `INT8_PER_TOKEN_HEAD` | `torch.int8` | 逐 token、逐 KV head 的 `torch.float32` scale |
| `fp8_per_token_head` | `fp8_per_token_head` | `FP8_PER_TOKEN_HEAD` | `torch.float8_e4m3fn` | 逐 token、逐 KV head 的 `torch.float32` scale |

`Config.__post_init__()` 立即用 `normalize_kvcache_dtype()` 把历史输入别名 `int8` 规范化；此别名用于兼容既有调用方，并不切换执行路径，因此不是 silent fallback。未知名称会由 `normalize_kvcache_dtype()` 抛出 `ValueError`。下游必须经 `get_kv_quant_mode()` 分派，不应新增字符串散点判断。

## 物理布局与生命周期绑定

对 `L` 层、`B` 个物理块、块大小 `S`、每 rank 的 `Hkv` 个 KV head、head dim `D`：

```text
payload:     [2, L, B, S, Hkv, D]
scale_cache: [2, L, B, S, Hkv]
score_sum:   [B, S, Hkv]
```

首维 `2` 表示 K/V。FP16 只分配模型 dtype 的 `payload`；8-bit 模式分配一字节 payload 和 FP32 `scale_cache`。`score_sum` 仅在启用驱逐时分配，否则为 `None`，使写入核跳过逐物理槽、逐 KV head 的范数归约与写入。它与 payload dtype 独立，但共享物理块重用周期。

量化单位是**在线、逐 token、逐 KV head**。同一 `(K/V, layer, physical_block, block_offset, kv_head)` 同时定位 payload 向量和一个 scale，反量化为 `payload * scale`。二者共享物理槽、分配、前缀复用、驱逐、释放和覆盖周期；scale 不得脱离 payload 跨槽复用。`bind_kv_cache_to_modules()` 将同一层切片绑定到 `Attention`，所有层共享同一个物理块维度及可选 `score_sum[B,S,Hkv]`。

INT8 与 FP8 都是一字节 payload 加 FP32 scale；对当前 scale-only 两种模式而言逐字节足迹相同。更重要的是，INT8 从退役的非对称 `uint8` 契约改为 signed `int8` 加单个 FP32 scale 后，与旧 `uint8 + [scale,zero]` 的模型 dtype 元数据布局**逐字节等大，没有元数据显存收益**。容量和质量的实测边界见[质量门禁](../profiling/evaluation.md)，不得从布局公式直接外推性能收益。

## 单次 attention 的写读顺序

```mermaid
flowchart TD
    Seq["Sequence block_table"] --> Slot["slot_mapping"]
    Slot --> Store["先写本轮 K 和 V"]
    Store --> Storage["payload 与 scale_cache 同槽"]
    Seq --> Context["block_tables 与 context_lens"]
    Storage --> Select{"fresh prefill"}
    Select -->|是| Raw["读取本轮原精度 K 和 V"]
    Select -->|否| Paged["融合读取分页 8-bit KV"]
    Context --> Paged
    Store --> Score["可选累加 score_sum"]
    Score --> Evict["整块候选与驱逐"]
```

图示体现 `KVCacheBackend` 的硬顺序：先将本轮 K/V 写入 storage，再按 metadata 选择原精度 fresh prefill 或分页 consumer。

- `Fp16KVBackend`：以 `store_kvcache()` 写入。Triton 下 fresh prefill 调 `varlen_prefill_triton()`，有块表时调 `paged_prefill_triton()`，decode 调 `paged_decode_triton()`；`attention_backend="flash_attn"` 是显式对照选择。
- `QuantizedKVBackend(mode, attention_backend)` 是 INT8/FP8 共用调度骨架。`attention_backend="triton"` 以 `quantize_and_scatter_per_token_head()` 写入，并调用 `paged_prefill_quantized_triton()`、`paged_decode_quantized()`；指针 dtype 特化区分 signed INT8 与 FP8 E4M3FN。
- `attention_backend="cuda"` 以原生 `store_int8` 或 `store_fp8` 写入。prefix/chunked prefill 直接调用 `paged_prefill_quantized_cuda()` 读取 payload、FP32 scale 页和 `block_tables`；decode 按模式调用 `paged_decode_quantized_cuda_auto()` 或 `paged_decode_quantized_fp8_cuda_auto()`，长上下文可显式走 split-K 与 LSE 归并。它不物化 dense KV，也不回落 Triton。
- fresh prefill 是独立语义：K/V 本轮刚产生，量化 backend 统一读取原精度 K/V 并调用 `varlen_prefill_triton()`；即使显式选择 CUDA 量化消费端也如此。这是固定执行图，不是目标 kernel 失败后的 fallback。
- `TorchReferenceKVBackend` 是 INT8 PyTorch correctness oracle，不进入生产调度。当前 FP8 oracle 位于 `operators/kv_cache/pytorch/`，但引擎参考 backend 没有自动切成 FP8。

8-bit KV 支持显式 Triton 或 CUDA attention；与 `flash_attn` 组合时 `build_kv_backend()` 显式报错。storage 校验要求 payload dtype 与模式一致、scale shape 为 `payload.shape[:-1]`、scale 为 FP32 且设备匹配。FP8 写侧在转换前钳位到 E4M3FN 可表示范围，避免超界产生 NaN；目标 backend 不可用时不得切换实现。

CUDA 量化 KV 当前定位为 **correctness-first**：测试覆盖引擎能力矩阵、独立 PyTorch oracle 对拍、乱序块表、prefix/chunked paged prefill、单核与 split-K decode，以及 standalone kernel 的 CUDA graph capture/replay。仓库没有据此建立端到端 TTFT、TPOT、吞吐或峰值显存结论；任何性能声明仍须按[性能分析](../profiling/benchmarks.md)完成算子、引擎、端到端三层归因。

## 分配、共享、释放与重用

`BlockManager` 保持 `free_block_ids` 与 `used_block_ids` 互斥。新分配 `_allocate_block()` 先从旧 hash 注册移除，再 `reset()` 为 `ref_count=1`；引用归零后仍保留块 hash/token 元数据，因此未覆盖的完整空闲页可被前缀缓存命中。这些前缀哈希、引用计数和空闲队列机制继承自 nano-vLLM，不是本项目原创；本项目负责 8-bit sidecar 与驱逐生命周期的适配。

1. `can_allocate()` 计算链式 hash，只复用完整前缀页，尾页不跨序列共享。
2. `allocate()` 对已用命中页增加 `ref_count`，对空闲命中页重新标为 used，其余页新分配。
3. `hash_blocks()` 只注册刚写满的块；一旦驱逐令链断裂，`eviction_dirty=True` 后停止注册。
4. `deallocate()` 逐块减引用；仅 `ref_count==0` 才进入 free 队，并同时结束 payload/scale 的可达生命周期。

驱逐分数必须随物理块重生。`ModelRunner.first_write_blocks()` 找出新块首写区间，`_reset_block_scores()` 在同一 stream 且写入核之前清零；前缀命中块不在该区间，保留原分数。

## 驱逐语义

`kv_eviction_budget_tokens` 支持 INT8 与 FP8 两种 per-token-head 8-bit 模式；FP16 会被拒绝。它与投机解码互斥、仅支持 `tp=1`，预算须是 `kvcache_block_size` 的整数倍且至少为一块。`PagedEvictionRunner` 在 prefill 收口或 decode 新块封闭且超预算时，从可选沉没块保护、近期窗口保护和未封闭尾块之外选择最低 `score_sum` 或最旧块。

`BlockManager.evict()` 从**当前序列**块表移除并减引用：

- 引用归零：物理页进入 free 队，计入 `freed_blocks`，payload 与 scale 一起可重用。
- 仍被其他序列引用：只缩短当前序列读取范围，计入 `evicted_blocks`，不是物理显存回收。

它按降序弹出 table index，保持剩余块表紧凑；每删一页增加 `num_evicted_tokens`。slot、块数和 context 使用 `retained_tokens`，RoPE 位置仍按未删的逻辑 token 递增。候选不足时记录 `protection_shortfalls`，不会为了凑预算破坏保护规则。

## 变更入口与扩展配方

### 新增或修改 KV 量化模式

完整变更面不是只加一个 kernel：

1. 在 `myvllm/engine/kv_quant.py` 增加 `KVQuantMode`、规范名、payload dtype 和边界；别名只有兼容证据时才添加。
2. 更新 `kv_layout.py` 的字节账和张量布局，确保预算计算与真实分配使用相同 `enable_eviction_score`；混合模型只为 `full_attention` 层分配 paged KV，不能把 GDN recurrent state 计作 KV layer。
3. 在 `operators/kv_cache/` 增加独立 PyTorch oracle 及所需 Triton/CUDA 写入；在 `operators/mini_flash_attention/` 增加对应 consumer，并更新算子族 `__init__.py` 的能力说明与本地 `test.py` 直接对拍。当前没有集中式 `SPEC` 注册层；若某后端未实现，应显式拒绝而非回退。
4. 在 `kv_backend.py` 完成 `(KVQuantMode, attention_backend)` 构造、fresh/paged/decode 接线及 FlashAttention 拒绝语义；保持 fresh prefill 与分页 consumer 的既定分流。
5. 核对 `Config` 校验、`ModelRunner` 分配/绑定、驱逐支持集合，以及真实消费者使用的 `myvllm` 导入路径。
6. 先跑模式、布局和 backend CPU 测试，再跑写入、paged prefill/decode GPU 对拍；质量或性能声明还须走[质量门禁](../profiling/evaluation.md)和[性能分析](../profiling/benchmarks.md)。

内部正确性不等于交付面正确：oracle 通过只说明数学；必须验证 `Config -> build_kv_backend -> Attention -> operators` 的实际导入、配置派发和消费链。对 Qwen3.5，另须核对其受限 capability matrix 与独立 GDN state 生命周期，见[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)。

## 聚焦验证

```bash
# 纯配置、布局、生命周期与接线
uv run pytest tests/engine/kv_cache/test_kv_quant_mode.py tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_kv_backend.py -q
uv run pytest tests/engine/kv_cache/test_block_manager_prefix.py tests/engine/kv_cache/test_block_manager_evict.py tests/engine/kv_cache/test_eviction_policy.py -q

# 条件性 GPU：修改 CUDA 能力矩阵、payload 数学、写入或 consumer 时
uv run pytest tests/engine/kv_cache/test_backend_capability_matrix.py tests/kernels/test_store_kvcache_int8.py tests/kernels/test_store_kvcache_fp8.py -q
uv run pytest tests/kernels/test_paged_prefill_quantized_cuda.py tests/kernels/test_paged_decode_quantized_cuda.py -q

# 条件性质量入口已归档；当前工作树不提供对应的评测命令。
```

无需因普通块管理改动默认运行真实模型矩阵；只有跨越量化数学、consumer 或性能声明边界时，才执行对应 GPU、质量和端到端实验。