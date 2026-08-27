---
type: 运行时所有权
title: GPU Worker、传输适配与内存规划
description: 说明同步 LLMEngine 如何以 GPUWorker 隔离设备资源，以 RuntimeClient 承接调度器传输协议，并在分配分页 KV 前预留 GDN、host-prefix 与 swap 的常驻资源。
tags: [runtime, gpu, memory, lifecycle, hybrid-state]
openwiki:
  roles: [architecture, operations, workflow]
  change_kinds: [runtime, memory-planning, lifecycle, cpu-gpu-transfer]
  source_paths: [myvllm/engine/llm_engine.py, myvllm/engine/worker.py, myvllm/engine/runtime_client.py, myvllm/engine/runtime_memory.py]
  symbols: [LLMEngine, GPUWorker, RuntimeClient, RuntimeMemoryPlan, plan_runtime_memory, allocate_runtime_resources]
  test_paths: [tests/engine/test_runtime_client.py, tests/engine/test_runtime_memory.py]
  invariants: [Scheduler 保持 Sequence 和宿主 block 引用的唯一写入权，GPUWorker 不写 scheduler 状态。, GDN active/checkpoint、host-prefix staging 与 swap staging 必须在 KV block 数量规划前计入常驻显存。, Scheduler 只经 RuntimeClient 调用 GPUWorker 的公开传输接口。]
  validation_commands: [uv run pytest tests/engine/test_runtime_client.py tests/engine/test_runtime_memory.py -q]
---

# GPU Worker、传输适配与内存规划

本页适用于修改引擎与设备运行时的边界、CUDA 资源的分配顺序、或 scheduler 与异步混合状态传输之间的接口。它不是另一个调度算法页面：请求状态与物理块引用仍由[引擎执行](engine.md)中的 `Scheduler` 独占写入；KV 的页布局和前缀块复用属于[分页 KV Cache](kv-cache.md)。本页的重点是这些宿主决策如何安全地到达单卡 CUDA 运行时。

## 调用与所有权边界

```mermaid
sequenceDiagram
    participant E as LLMEngine
    participant S as Scheduler
    participant C as RuntimeClient
    participant W as GPUWorker
    participant R as RuntimeResources
    E->>W: 创建模型和 ModelRunner
    E->>S: 创建请求和块账本
    E->>C: 以 worker 和 scheduler stats 构造
    E->>S: 安装 swap 或 prefix hooks
    S->>C: 开始、轮询、收尾传输
    C->>W: 仅调用公开 typed 方法
    W->>R: 管理 KV、GDN、offload 和 swap 资源
    E->>S: schedule
    E->>W: execute 或 execute_speculative
    E->>S: postprocess
```

图中 `LLMEngine.__init__()` 创建 `GPUWorker` 后才创建 `Scheduler`，并用同一个 `worker` 和 `scheduler.stats` 构造 `RuntimeClient`。当解析出的配置启用 `hybrid_swap` 或 host GDN checkpoint 层时，引擎将这个 client 作为对应 hook 安装给 scheduler。`RuntimeClient` 只把 `Sequence` 的 `seq_id`、generation、block table 等宿主参数转换为 `GPUWorker` 的公开调用，并集中累加 `swap_out_bytes`、`swap_in_bytes`；它不持有 CUDA 张量，也不改变队列或块引用。

`GPUWorker` 是单卡进程内的设备、模型、`ModelRunner` 与 `RuntimeResources` 所有者。它安装后端、加载模型、执行 warmup、绑定运行时资源，并暴露 execute、prefix transfer 与 hybrid swap 方法。它明确不接管 scheduler 的 host-side 状态。`tests/engine/test_runtime_client.py` 检查 `RuntimeClient` 完整实现 `HybridSwapHooks`/`HybridPrefixHooks` 的方法签名，并且只调用 `GPUWorker` 已存在的非私有方法；修改任一 protocol 或 worker 的公开方法时必须先维持这条边界。

普通一次请求执行仍是 `Scheduler.schedule() -> GPUWorker.execute()/execute_speculative() -> Scheduler.postprocess*()`。`LLMEngine.step()` 在执行前后 drain `dead_seq_ids`，经 `GPUWorker.release_sequence_states()` 回收 worker 侧 GDN/EAGLE-3 等序列状态；该提交和释放次序由[引擎执行](engine.md)定义。host prefix 和 request swap 的 event 轮询、generation 安全性及失败隔离由[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)定义；本页只说明实际传输 owner 位于 worker/runtime resource 层。

## 先预算、后分配的内存路径

`GPUWorker._allocate_runtime_resources()` 使用两次 CUDA allocator 采样，避免把 KV pool 按表面空闲显存吃满后，才在首次 checkpoint capture 时因必须常驻的状态资源 OOM：

```mermaid
flowchart TD
    A["sample_memory_profile: before_gdn"] --> B["plan_runtime_memory: GDN 几何与预检查"]
    B --> C["allocate_hybrid_state_resources"]
    C --> D["active pool、GPU checkpoints、可选 host-prefix staging"]
    D --> E["sample_memory_profile: after_gdn"]
    E --> F["plan_runtime_memory: 扣除 GDN 与 swap reserve"]
    F --> G["allocate_runtime_resources"]
    G --> H["分配 KV payload、scale、可选 score_sum"]
    G --> I["可选 HybridSwapManager"]
    H --> J["bind_resources 到 ModelRunner"]
    I --> J
```

`plan_runtime_memory()` 的 `RuntimeMemoryPlan` 先计算以下同前向并存的资源，再推导 `num_kv_blocks`：

- 对混合模型，`max_num_seqs` 个 `HybridStatePool` active slot，以及启用前缀缓存时的 GPU checkpoint slot；它们的几何来自模型 GDN 层，而不是 attention KV 层。
- 若 host prefix checkpoint 有容量，则 `hybrid_state_host_staging_slots` 个 GPU staging slot 也属于常驻预算。host 本身是 pinned CPU 内存，但 staging 在 GPU 上。
- `hybrid_swap` 还预留一个上限为 `hybrid_swap_chunk_bytes` 的 KV chunk、一个 GDN state 与 checkpoint block index；这些会和前向重叠。
- KV block 的字节数由 `kv_block_bytes()` 以当前 KV dtype、block size、world size 及是否启用驱逐 score page 计算。随后以采样的 allocator 状态和 `gpu_memory_utilization` 计算可分配块数。

第二次规划将 `after_gdn` profile 传入，因此资源的真实分配已反映在 KV 预算中。`allocate_runtime_resources()` 将唯一解析出的 `num_kvcache_blocks` 回写到 `Config`，分配 KV payload、量化 scale 与可选 `score_sum`，并绑定模型层。若启用 swap，它还测量已分配 payload/scale 的 transfer geometry；实测 chunk block 数若与计划不一致会报错，而不是默默采用不同预算。`tests/engine/test_runtime_memory.py` 覆盖“GDN 在 KV 前扣除”、容量错误信息、非 swap 零 reserve 与按 transfer geometry 推导 chunk 的契约。

这解释了一个常见边界：增加 `max_num_seqs`、GDN checkpoint slot 或 host staging slot 不只是影响前缀命中率，也会减少可用 KV blocks；而增加 swap chunk 或 checkpoint 上限也会减少 KV budget。不要只改 `build_kv_cache()` 或只测 host 内存，因为真正的 OOM 风险来自这些 GPU 常驻资源与前向的重叠。

## 生命周期与关闭顺序

`GPUWorker` 在模型加载、backend binding 和 warmup 后分配资源；若 `enforce_eager=False`，它只在资源绑定后 capture CUDA graph。Qwen3.5 默认 eager 的原因及其受限路径在[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)中说明。引擎关闭时，`LLMEngine.exit()` 先调用 `worker.exit()`，再断开 scheduler 到 client 的反向引用并删除持有者，允许显式调用和 `atexit` 重复调用。

`GPUWorker.exit()` 若存在 host prefix offload，先 drain in-flight 传输，再销毁 CUDA graph、同步 CUDA 并销毁 NCCL process group。这个顺序防止 DMA 写入已销毁的 staging 或 pinned 存储；不可将它替换为单纯删除 Python 引用。worker 当前的 `rank/world_size` 仍用于 NCCL 初始化和几何函数，即使单 rank 路径也会初始化 process group，因为层构造读取 distributed rank/world size。

## 修改入口与最小验证

| 修改意图 | 先检查的符号 | 必须保持的约束 | 聚焦验证 |
|---|---|---|---|
| 增加 scheduler 所需的设备操作 | `Scheduler` protocol、`RuntimeClient`、`GPUWorker` 公开方法 | scheduler 不直接持有设备实现；client 的方法和 protocol 签名一致 | `uv run pytest tests/engine/test_runtime_client.py -q` |
| 改变 GDN、staging、swap 或 KV 预算 | `plan_runtime_memory`、`RuntimeMemoryPlan`、`allocate_runtime_resources` | 每种与前向重叠的 GPU 资源先于 KV 块数扣除；计划与实测 chunk geometry 一致 | `uv run pytest tests/engine/test_runtime_memory.py -q` |
| 修改传输生命周期或释放 | `GPUWorker` transfer 方法、`RuntimeClient`、scheduler poll hooks | 只能经公开 worker 方法；资源在 event 完成前不可归还 | 上述两项，再按[混合状态页](../engine/hybrid-qwen35.md)运行相关 GPU transfer 测试 |

```bash
uv run pytest tests/engine/test_runtime_client.py tests/engine/test_runtime_memory.py -q
```

这是 host-side 边界和纯规划的最小检查。只有改动 CUDA copy、实际资源布局、host offload 或 swap 时才需要条件性 GPU 测试；普通调度策略、KV 数学或模型层改动不应默认运行完整运行时分配路径。
