---
type: 快速开始
title: nano-vllm-opt 技术文档入口
description: 面向 Qwen3-4B 及受限 Qwen3.5 text-only 单卡推理的 W8A8、量化分页 KV、融合注意力、GDN 状态与缓存管理文档入口，包含执行链路、证据边界和变更路由。
tags: [overview, navigation, qwen3, qwen35]
openwiki:
  roles: [repository, architecture]
  change_kinds: [inference, quantization, kv-contract, performance]
  source_paths: [myvllm/config.py, myvllm/engine/llm_engine.py, myvllm/engine/kv_layout.py, myvllm/engine/eviction.py, benchmark/config.py, benchmark/experiments.py]
  symbols: [Config, LLMEngine, KVQuantMode, PagedEvictionRunner, FrozenBatch, RunManifest]
  validation_commands: [uv run pytest tests -q -m "not gpu"]
---

# nano-vllm-opt：单卡量化推理技术文档

本项目面向单张 RTX 4070 SUPER 12 GB 上的 Qwen3.5-4B text-only 推理，围绕 **compressed-tensors FP8 W8A8 权重**、运行时 FP8 KV、CUDA 融合、前缀复用与混合状态管理降低解码、重复预填充和抢占恢复开销；通用引擎仍包含 Qwen3 与 Llama 支持。本文档解释实现、契约、验证和证据边界。`README.md` 已发布冻结批次 `20260910-fp8-readme-v2` 的四张结果表；它们只适用于其明确列出的模型、硬件、eager 模式、量化栈、负载和重复次数。仓库现有 `benchmark/results/` 作为 README FP8 批次交付位置，但当前可读批次目录未提供完整 frozen 配置、confirmation cell、manifest 与证据索引，不能重新核验旧数字；新性能或质量主张仍必须保留可复核的结构化产物和运行身份。

## 问题

BF16 权重压缩 KV 预算；长上下文让历史 KV 页持续占用固定池；若量化 KV 在 attention 前整体反量化，会引入临时张量与额外带宽。项目分别从权重、分页 KV 存储、consumer 融合读取和页级生命周期处理这些约束。容量扩大、单 kernel 延迟和端到端吞吐是不同层级，不能互相替代。

## 方案

- **W8A8：** 正式引擎只加载 compressed-tensors 的 INT8/FP8 工件；`config_groups` 决定执行语义。在线 `int8`、`rtn.py`、`smoothquant.py` 仅为对照或数学 oracle，不能替代生产血缘。详见[正式 W8A8](quantization/w8a8.md)。
- **量化分页 KV：** INT8 为 signed `torch.int8` payload，FP8 为 `torch.float8_e4m3fn` payload；每个 token、每个 KV head 绑定一个 FP32 scale，没有零点。payload、scale 和物理 block 同生共死。详见[分页 KV Cache](architecture/kv-cache.md)。
- **融合算子：** [算子子系统](operators/overview.md)将 PyTorch、Triton、CUDA/CUTLASS 实现分开；生产路径由 Config 显式选定，目标实现不可用必须报错，不允许 silent fallback。
- **前缀缓存与 PagedEviction：** 引用归零但保留完整链式 hash 的物理页进入空闲前缀缓存；默认 ARC 以 T1/T2 与 ghost 历史在近期性和频率间调整，只管理空闲可复用页。与之独立地，`Scheduler` 在 running decode 追加页失败、且压力状态已进入 CRITICAL 时，委托 `PagedEvictionRunner` 以 sidecar 分数从 active 序列回收一个合格的完整独占物理页；引用归零才真正回收池容量。两者的边界见[ARC 前缀缓存](architecture/prefix-cache.md)和[分页 KV Cache](architecture/kv-cache.md)。

## 执行链路

```mermaid
flowchart LR
    Request["请求"] --> Scheduler["Scheduler 与 BlockManager"]
    Scheduler --> Runner["ModelRunner"]
    Runner --> Layers["Qwen3 模型层与 W8A8 Linear"]
    Layers --> Store["KV 写入：payload 与 FP32 scale"]
    Store --> Attention["分页 attention consumer"]
    Attention --> Commit["postprocess 提交 token"]
    Commit --> Evict["PagedEviction：可选整页驱逐"]
```

`LLMEngine.step()` 先让 `Scheduler.schedule()` 分配 prefill/decode 与物理块，再由 `ModelRunner` 构造 device metadata 并执行模型；`postprocess` 提交真实 token、缓存进度与资源释放，之后才可驱逐。量化分页 prefill/decode 直接读取 payload、FP32 scale 页与 block table，不物化 dense KV；fresh prefill 读取本轮原精度 K/V。这条职责链由[引擎执行](architecture/engine.md)、[KV 生命周期](architecture/kv-cache.md)和[算子接线](operators/overview.md)共同定义。

## 状态与证据边界

| 状态 | 已确认范围 | 不应外推为 |
|---|---|---|
| **CURRENT** | Qwen3.5 text-only 的 eager 默认路径、FP8 W8A8/FP8 KV、GPU/host 两层 GDN 前缀 checkpoint、与 prefix cache 共存的 `hybrid_swap`，以及 CUDA 融合；启动时由 `Config`/`run_preflight()` 明确解析 | 任意模型、TP、CUDA graph 或未列出的量化组合 |
| **CURRENT（正确性优先）** | CUDA 量化分页 KV 的配置接线、oracle 对拍和 standalone CUDA graph capture/replay | 端到端 TTFT、TPOT、吞吐或峰值显存收益 |
| **LEGACY / 对照** | active KV eviction、在线 INT8、RTN、SmoothQuant、FlashAttention 对照及阻塞式 host restore 测量臂 | 当前 Qwen3.5 默认 serving 核心策略 |
| **EXPERIMENTAL** | EAGLE-3 已有接线与生命周期正确性证据 | 已验证的端到端性能收益 |

README 的冻结批次提供带配置边界的性能/质量结果，详见[性能基准协议](profiling/benchmarks.md)；仓库已有批次交付目录，但当前可读内容不足以重新核验其完整原始证据，不能替代今后改动的 confirmation 结果。现有代码和测试还可证明配置分派、张量契约、生命周期及算子/引擎正确性。任何新增主张仍必须按[冻结实验与性能证据链](profiling/benchmarks.md)完成“冻结配置 → 实际 cell → 机制门禁 → 可审计汇总”，并为同一候选配置补齐[质量门禁](profiling/evaluation.md)；微基准、容量公式或正确性测试不得外推收益。

## 正确性与硬约束

1. `kvcache_block_size` 默认 16，且必须为不小于 16 的 2 的幂；这是 Triton tile、slot 寻址和布局的硬约束，不是自由调度参数。
2. 当前 INT8 scale-only 布局与退役的 `uint8 + [scale,zero]` 契约逐字节等大；FP32 scale 是硬要求，不能将这次契约替换表述为 metadata 显存收益。
3. `attention_backend="cuda"` 的 INT8/FP8 写入、prefix/chunked paged prefill 与 decode 已接线并具备正确性、CUDA graph capture/replay 证据；它们是 correctness-first 路径，不构成端到端性能结论。
4. **W4A16 的边界。** 当前 W4A16 只有项目内 Triton 实现：`operators/w4a16/triton/`；`myvllm/layers/linear.py` 硬导入该实现并断言 `tp=1`。Marlin 已整体删除，`pyproject.toml` 没有 `marlin` extra，`Config` 也不存在 `w4a16_backend`，因此不得杜撰 Marlin 或可配置 W4A16 backend。实现、导入面与验证边界见[算子子系统](operators/overview.md)。
5. `speculative_method` 支持 `"ngram"` 与 `"eagle3"`。EAGLE-3 已由 `Eagle3Proposer` 和 `ModelRunner.run_speculative()` 接入；它要求 TP=1，finish/abort/preempt 必须经 `dead_seq_ids` 显式释放 draft 状态，前缀命中序列禁用投机，且 `temperature==0` 必须逐 token 等价。其生命周期与正确性见[投机解码](engine/speculative.md)，端到端性能未覆盖。

## 章节地图

- [架构总览](architecture/overview.md)：能力边界、主线关系与系统归属。
- [引擎执行](architecture/engine.md)、[运行时所有权](architecture/runtime-ownership.md)、[分页 KV Cache](architecture/kv-cache.md)与[ARC 前缀缓存](architecture/prefix-cache.md)：调度提交、GPUWorker/传输边界、内存预算、块表、量化布局、前缀复用和两类回收。
- [正式 W8A8](quantization/w8a8.md)与[其他量化路径](quantization/other-paths.md)：生产工件、后端与 oracle 边界。
- [模型与层](model/layers.md)：模型注册、Linear、attention 和 sampler。
- [算子](operators/overview.md)：契约、后端和具体 kernel 的分层。
- [投机解码](engine/speculative.md)与[Qwen3.5 混合状态](engine/hybrid-qwen35.md)：额外运行模型及持久状态的所有权；后者是前缀 checkpoint 与请求级 swap 共存的正本。
- [性能基准协议](profiling/benchmarks.md)与[质量门禁](profiling/evaluation.md)：README FP8 冻结批次、证据交付、质量路径与发布边界。

## 任务路由

| 变更领域或意图 | 相关页面 | 精确入口 | 重要符号或类型 | 聚焦测试 | 最小验证 |
|---|---|---|---|---|---|
| 调度、混合批或抢占 | [引擎执行](architecture/engine.md) | `myvllm/engine/scheduler.py` | `Scheduler.schedule`、`postprocess` | `tests/engine/test_scheduler.py`、`test_mixed_prefill.py` | `uv run pytest tests/engine/test_scheduler.py tests/engine/test_mixed_prefill.py -q` |
| KV layout、写读或 active 驱逐 | [分页 KV Cache](architecture/kv-cache.md) | `myvllm/engine/kv/layout.py`、`eviction.py` | `KVQuantMode`、`build_kv_cache`、`PagedEvictionRunner` | `test_kv_layout.py`、`test_kv_backend.py`、`test_eviction_policy.py` | `uv run pytest tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_kv_backend.py tests/engine/kv_cache/test_eviction_policy.py -q` |
| 前缀命中、空闲块复用或 ARC 替换 | [ARC 前缀缓存](architecture/prefix-cache.md) | `myvllm/engine/kv/prefix_cache.py`、`block_manager.py` | `ArcFreeBlockQueue`、`make_free_block_queue`、`BlockManager.hash_blocks` | `test_prefix_arc.py`、`test_prefix_evictor.py`、`test_block_manager_prefix.py` | `uv run pytest tests/engine/kv_cache/test_prefix_arc.py tests/engine/kv_cache/test_prefix_evictor.py tests/engine/kv_cache/test_block_manager_prefix.py -q` |
| GPUWorker、传输 hook 或 KV 容量规划 | [运行时所有权](architecture/runtime-ownership.md) | `myvllm/engine/worker.py`、`runtime_client.py`、`runtime_memory.py` | `GPUWorker`、`RuntimeClient`、`plan_runtime_memory` | `test_runtime_client.py`、`test_runtime_memory.py` | `uv run pytest tests/engine/test_runtime_client.py tests/engine/test_runtime_memory.py -q` |
| compressed-tensors W8A8 或 Linear | [正式 W8A8](quantization/w8a8.md) | `myvllm/quant/compressed_tensors.py`、`layers/linear.py` | `inspect_quant_artifact`、`resolve_linear_backend`、`LinearBase` | `test_w8a8_loader.py`、`test_compressed_tensors_fp8.py` | `uv run pytest tests/quantization/test_w8a8_loader.py tests/quantization/test_compressed_tensors_fp8.py tests/quantization/test_quant_scheme.py -q` |
| attention、融合量化、GEMM 或 W4A16 | [算子](operators/overview.md) | `operators/`、`myvllm/config.py`、`myvllm/layers/linear.py` | `Config._resolve_operator_backend`、`paged_prefill_quantized_cuda`、W4A16 的 Triton hard import | 各族 `operators/*/test.py`；W4A16 聚焦测试未由当前可读树证实 | `uv run python operators/mini_flash_attention/test.py --backends pytorch,triton`；W4A16 改动按其实际测试入口运行 |
| 模型层或新 architecture | [模型与层](model/layers.md) | `myvllm/engine/model_runner.py`、`myvllm/models/`、`myvllm/layers/` | `MODEL_REGISTRY`、`get_model_class`、`packed_modules_mapping` | `tests/engine/test_model_runner_spec.py` | `uv run pytest tests/engine/test_model_runner_spec.py -q` |
| Qwen3.5 GDN、前缀 checkpoint 或抢占恢复 | [Qwen3.5 混合状态](engine/hybrid-qwen35.md) | `myvllm/engine/hybrid_state.py`、`hybrid_prefix.py`、`hybrid_swap.py` | `HybridStatePool`、`HybridStateIndex`、`HybridSwapManager` | `test_hybrid_state_index.py`、`test_hybrid_prefix_two_tier.py`、`test_prefix_coexistence.py` | `uv run pytest tests/engine/kv_cache/test_hybrid_state_index.py tests/engine/kv_cache/test_hybrid_prefix_two_tier.py tests/engine/hybrid_swap/test_prefix_coexistence.py -q` |
| N-gram 或 EAGLE-3 投机解码 | [投机解码](engine/speculative.md) | `myvllm/engine/speculative.py` | `Eagle3Proposer`、`rejection_verify`、`ModelRunner.run_speculative` | `test_rejection_verify.py`、`test_eagle3_proposer.py`、`test_scheduler_spec.py` | `uv run pytest tests/speculative/test_rejection_verify.py tests/speculative/test_eagle3_proposer.py tests/engine/test_scheduler_spec.py -q` |
| README FP8 性能、冻结实验或质量结论 | [性能基准协议](profiling/benchmarks.md)、[质量门禁](profiling/evaluation.md) | `benchmark/config.py`、`experiments.py`、`orchestrator.py`、`correctness.py` | `FrozenBatch`、`run_cell`、`validate_confirmation_frozen`、`RunManifest` | `test_readme_experiments.py`、`test_readme_correctness.py`、`test_readme_evidence.py`、`test_readme_summary.py`、`test_ppl_eval.py` | `uv run pytest tests/benchmarks/test_readme_experiments.py tests/benchmarks/test_readme_correctness.py tests/benchmarks/test_readme_evidence.py tests/benchmarks/test_readme_summary.py tests/benchmarks/test_ppl_eval.py -q`；发布主张再按页面运行条件性 confirmation |
| 终端 CLI、流式输出或会话 SLI | [快速开始](quickstart.md) | `main.py` | `parse_args`、`stream_response`、`SessionMetrics` | `tests/test_main.py` | `uv run pytest tests/test_main.py -q` |

## 常用验证

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

前者是 CPU 快回归；后者在无 CUDA 时会跳过 GPU marker。先按任务路由运行聚焦测试；只有修改 GPU kernel、模型消费面、质量或性能结论时，才扩大到对应的条件性检查。

## Backlog

- 逐 logits fidelity 与 lm-eval adapter 没有独立执行器；`tests/benchmarks/quality_eval.py` 只覆盖 GSM8K/C-Eval 生成式任务质量，不能替代这些门禁。PPL 已由 `tests/benchmarks/ppl_eval.py` 的 fresh/cache-aware 执行器覆盖，但任何新结论仍须与同一候选的 confirmation 证据绑定；详见[质量门禁](profiling/evaluation.md)。
- EAGLE-3 已完成接线和生命周期验证，但接受长度、TTFT/TPOT、吞吐及其与 W8A8/INT8 KV 组合的端到端测量未覆盖；详见[投机解码](engine/speculative.md)。
- 当前可读的 `benchmark/results/readme-fp8/20260910-fp8-readme-v2/` 不含完整 frozen 配置、confirmation cell、manifest 或 evidence index，无法据此重新核验 README 冻结数字；未来性能/质量改动需要交付完整结构化结果和 manifest。源锚点：`benchmark/results/readme-fp8/20260910-fp8-readme-v2/`、[性能基准协议](profiling/benchmarks.md)。

