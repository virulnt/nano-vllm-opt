---
type: 引擎架构
title: 引擎执行、调度与块大小约束
description: 说明 LLMEngine、Scheduler、Sequence 与 ModelRunner 如何推进请求、管理分页块、执行张量并行和 CUDA graph。
tags: [engine, scheduler, batching, cuda-graph]
---

# 引擎执行、调度与块大小约束

同步入口 `myvllm.LLM` 只是 `LLMEngine` 的别名。`LLMEngine.__init__` 从 `Config` 构造单卡 `GPUWorker`（其内部拥有 `ModelRunner`），初始化 tokenizer 后创建唯一拥有请求状态的 `Scheduler`。当前 preflight 强制 `tensor_parallel_size=1`，多进程 worker 已移除；模型 worker 不写 scheduler 的宿主状态。设备资源、传输适配和容量规划见[运行时所有权](runtime-ownership.md)。

## 一步的提交顺序

```mermaid
sequenceDiagram
    participant Caller as 调用方
    participant Eng as LLMEngine
    participant Sch as Scheduler
    participant Run as ModelRunner
    participant BM as BlockManager
    Caller->>Eng: add_request
    Eng->>Sch: add Sequence
    Caller->>Eng: step
    Eng->>Sch: schedule
    Sch->>BM: allocate 或 may_append
    Sch-->>Eng: seqs 和 is_prefill
    Eng->>Run: run 或 run_speculative
    Run-->>Eng: token ids 或 accepted ids
    Eng->>Sch: postprocess
    Sch->>BM: hash 或 deallocate
```

图示的关键是**模型结果必须经 `postprocess` 提交**：普通路径更新 `num_cached_tokens`、追加采样 token，并在 EOS 或 `max_tokens` 命中时释放；投机路径先 `commit_verified`，只按真正接受 token 推进缓存。`LLMEngine.step()` 随后才调用可选 `PagedEvictionRunner`，因此驱逐看到的是已提交的 token、块表和分数，而非尚未确认的模型输出。

### `schedule → step → output` 的精确账本

`Scheduler.schedule()` 先从 `running` FIFO 取 decode：对每条成功序列设 `is_prefill=False`，提案后设 `num_scheduled_tokens=1+len(draft_tokens)`，并以 `may_append()` 补页；随后以剩余 budget 接纳 waiting prefill，设 `num_scheduled_tokens=min(尚未缓存 token,remaining)`。完整 prefill 转为 `RUNNING`，只有当批内已有 prefill 时才禁止第二条被切块。返回值 `is_prefill` 表示本批是否含 prefill。

`LLMEngine.step()` 必须在 postprocess 清零 `num_scheduled_tokens` 前记账：decode token 数是 `not seq.is_prefill` 的序列数；prefill token 数是所有 scheduled token 减 draft 数及 decode token 数。`schedule()` 若因 in-flight 的 GDN D2H/H2D 没有可安全执行的序列，会让 `step()` 返回空输出和零 token，**不**调用 `ModelRunner.run([])`；下一调度边界会先轮询 transfer event。普通批调用 `ModelRunner.run(seqs,is_prefill)` 后 `Scheduler.postprocess(...)`；投机批先无条件 `drain_dead_seq_ids()`，并以 `ModelRunner.release_sequence_states(dead_seq_ids)` 释放 worker 侧状态，之后调用 `run_speculative(seqs, None)` 与 `postprocess_speculative(...)`。提交后再 drain 一次并释放本步结束的序列。dead id 的 drain 即使当前不是 EAGLE-3 也不能省，否则 finish/abort/preempt 登记会无限累积；EAGLE-3 worker 通过这条显式 release 链回收 draft KV，详见[投机解码](../engine/speculative.md)。

输出基线取每条序列**暂存 draft 之前**的 completion 长度：`num_completion_tokens-len(draft_tokens)`。提交后以该基线切 `completion_token_ids`，故一次投机接受的变长 token 仍只输出真实增量。结束理由中 EOS 优先：`ignore_eos=False` 且最后 token 为 EOS 时是 `stop`，即使同时到达 `max_tokens`；否则已完成是 `length`。

`abort(seq_id)` 搜索 waiting 和 running，命中即移除、`deallocate()` 并设 `FINISHED` 后返回 `True`；两队列均无该请求时返回 `False`。

## 所有权与状态

`Sequence` 保存逻辑 token 序列、采样设置、`block_table`、缓存进度和驱逐计数：

- `WAITING → RUNNING → FINISHED` 是 `Scheduler` 唯一可写的状态迁移。`abort()` 可从 waiting 或 running 移除并 `deallocate()`。
- `num_tokens` 是真实绝对 token 长度；`num_cached_tokens` 是已写入的 token 数；`num_scheduled_tokens` 是本轮待跑长度。
- 驱逐不改绝对 token 位置，`retained_tokens = num_tokens - num_evicted_tokens` 才用于物理块数、slot 和 `context_lens`；RoPE 和停止条件仍用真实长度。
- scheduler 每轮先以 FIFO 推进 running decode；不足块时从 running 队尾抢占较新的序列，释放块并放回 waiting 重新 prefill。剩余 token budget 可让第一个 prefill 分块，之后的 prefill 必须完整放下，从而允许 decode 与 prefill 混批。

前缀哈希、`ref_count`、`free_block_ids` 的基本机制继承 nano-vLLM；本仓库在此机制上接入 INT8 KV 和驱逐，归属细节见[总览](overview.md)与[分页 KV Cache](kv-cache.md)。

## `ModelRunner`：宿主状态到 device metadata

`ModelRunner.prepare_prefill()` 和 `prepare_decode()` 将 sequence 映射为 CUDA 张量，写入进程级 `Context`，层仅从该不可变视图读取：

| 阶段 | 输入与位置 | 分页元数据 |
|---|---|---|
| prefill | 打包 `input_ids`、真实绝对 `positions`；`cu_seqlens_q/k` 为 `int32` | 有缓存前缀时构造 `block_tables` 和 `slot_mapping`；驱逐后写入位置按保留长度折算 |
| decode | 每序列 `last_token` 与 `len(seq)-1` | `slot_mapping`、`context_lens=retained_tokens`、补齐后的 `block_tables` |

`run_model()` 对 prefill、`enforce_eager=True` 或 batch 大于 512 直接 eager；其他 decode batch 重放预捕获 CUDA graph。图签名不能跨 W8A8 profile 复用。当前执行面是 `tp=1`：`GPUWorker` 仍初始化单 rank NCCL process group，因为层构造读取 distributed rank/world size，但不再有多 rank 广播执行。`MODEL_REGISTRY` 接受 Qwen3、Qwen3.5 text-only 与 Llama，未知 architecture 明确 `ValueError`。Qwen3.5 的持久 GDN state、前缀 checkpoint 与 request swap 另由[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)管理，不能当作普通 KV block。

## 块大小是全链路硬约束

`Config.kvcache_block_size` 默认 **16**。`__post_init__` 要求 `>=16` 且为 2 的幂；不满足直接 `assert`。它不是可随意变化的调度旋钮：

1. `LLMEngine` 在启动时写入 `Sequence.block_size`，避免 sequence、block table 和 slot 寻址分别采用不同粒度。
2. `kv_layout.kv_block_bytes()` 以此算单物理块容量；`ModelRunner.allocate_kv_cache()` 用显存余量除该值得到块数。
3. `BlockManager` 的哈希、分配、追加和 `Sequence.num_blocks/last_block_num_tokens` 都以它覆盖保留 token；`ModelRunner` 的 slot mapping 以同一大小定位物理槽。
4. 驱逐预算必须是它的整数倍且至少一块；仅在新块封闭时触发 decode 驱逐。
5. Triton paged attention 的 page-size 支持面受算子实现限制；当前可对拍集合含 16/32/64/256。2 的幂同时是 `BLOCK_N=min(64, block_size)` 推导和 warp 对齐前提。

变更块大小必须同时运行 KV layout、block manager、paged prefill/decode、驱逐测试；不要只改 `Config` 默认值。

## 扩展与验证

- 新模型：在 `MODEL_REGISTRY` 注册、实现模型契约，并同步量化工件校验的受支持 architecture；Qwen3.5 类混合模型还必须接入独立 state pool 和恢复生命周期。详见[模型层与加载](../model/layers.md)及[Qwen3.5 混合状态](../engine/hybrid-qwen35.md)。
- 新调度策略：保持 `Scheduler` 对 sequence 状态和 block 引用的单一写入权；不得由 runner 直接改变 host 元数据。
- 重点测试：`tests/engine/test_scheduler.py`、`test_mixed_prefill.py`、`test_engine_step_delta.py`、`test_sequence_spec.py`、`test_model_runner_spec.py`；块相关测试在 `tests/engine/kv_cache/`。

```bash
uv run pytest tests/engine/test_scheduler.py tests/engine/test_mixed_prefill.py tests/engine/test_engine_step_delta.py -q
uv run pytest tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_block_manager_spec.py -q
```