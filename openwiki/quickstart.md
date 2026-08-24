---
type: 快速开始
title: nano-vllm-opt 技术文档入口
description: 面向 Qwen3-4B 及受限 Qwen3.5 text-only 单卡推理的 W8A8、量化分页 KV、融合注意力、GDN 状态与缓存管理文档入口，包含执行链路、证据边界和变更路由。
tags: [overview, navigation, qwen3, qwen35]
openwiki:
  roles: [repository, architecture]
  change_kinds: [inference, quantization, kv-contract, performance]
  source_paths: [myvllm/config.py, myvllm/engine/llm_engine.py, myvllm/engine/kv_layout.py, myvllm/engine/eviction.py, tests/benchmarks/protocol.py]
  symbols: [Config, LLMEngine, KVQuantMode, PagedEvictionRunner, RunManifest]
  validation_commands: [uv run pytest tests -q -m "not gpu"]
---

# nano-vllm-opt：单卡量化推理技术文档

本项目以 Qwen3-4B 在单张 RTX 4070 SUPER 12 GB 上的推理优化为主要目标，围绕 **W8A8 权重**、**scale-only 量化分页 KV Cache**、融合 attention、缓存管理和评测建立完整链路；当前还接入受限的 Qwen3.5 text-only 混合 attention/GDN 路径。本文档解释实现、契约、验证和证据边界。当前工作树没有 `results/` 目录；因此没有可归档、可用于发布性能或质量结论的实测证据。`docs/optimization-report.md` 只能作为历史工程材料和实验条件参考，不能替代 `results/`。

## 问题

BF16 权重压缩 KV 预算；长上下文让历史 KV 页持续占用固定池；若量化 KV 在 attention 前整体反量化，会引入临时张量与额外带宽。项目分别从权重、分页 KV 存储、consumer 融合读取和页级生命周期处理这些约束。容量扩大、单 kernel 延迟和端到端吞吐是不同层级，不能互相替代。

## 方案

- **W8A8：** 正式引擎只加载 compressed-tensors 的 INT8/FP8 工件；`config_groups` 决定执行语义。在线 `int8`、`rtn.py`、`smoothquant.py` 仅为对照或数学 oracle，不能替代生产血缘。详见[正式 W8A8](quantization/w8a8.md)。
- **量化分页 KV：** INT8 为 signed `torch.int8` payload，FP8 为 `torch.float8_e4m3fn` payload；每个 token、每个 KV head 绑定一个 FP32 scale，没有零点。payload、scale 和物理 block 同生共死。详见[分页 KV Cache](architecture/kv-cache.md)。
- **融合算子：** [算子子系统](operators/overview.md)将 PyTorch、Triton、CUDA/CUTLASS 实现分开；生产路径由 Config 显式选定，目标实现不可用必须报错，不允许 silent fallback。
- **PagedEviction：** `PagedEvictionRunner` 在预填充收口和 decode 页封闭时，仅以 sidecar 分数选择完整物理页；引用归零才真正回收池容量。它建立在 nano-vLLM 已有的前缀哈希、引用计数和空闲队列之上，并非对这些基础机制的原创。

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

## 证据与结果边界

当前可读工作树没有 `results/`，所以 W8A8、量化 KV、融合 attention、驱逐和投机解码均**未覆盖**可发布的性能或精度结果。现有代码和测试可证明配置分派、张量契约、生命周期及部分算子/引擎正确性；例如 CUDA 量化分页 KV 还具备 standalone kernel 的 CUDA graph capture/replay 证据。但这些都不是 TTFT、TPOT、吞吐、峰值显存或任务质量的端到端结论。

`docs/optimization-report.md` 可用于追溯历史实验的命令、环境和假设，不能作为当前 `results/` 证据的替身。若要提出性能主张，必须按[三层性能分析](profiling/benchmarks.md)完成“算子测量 → 引擎归因 → 端到端确认”，并为同一候选配置补齐[质量门禁](profiling/evaluation.md)和 `results/` 中的可复核产物；微基准、容量公式或正确性测试不得外推收益。

## 正确性与硬约束

1. `kvcache_block_size` 默认 16，且必须为不小于 16 的 2 的幂；这是 Triton tile、slot 寻址和布局的硬约束，不是自由调度参数。
2. 当前 INT8 scale-only 布局与退役的 `uint8 + [scale,zero]` 契约逐字节等大；FP32 scale 是硬要求，不能将这次契约替换表述为 metadata 显存收益。
3. `attention_backend="cuda"` 的 INT8/FP8 写入、prefix/chunked paged prefill 与 decode 已接线并具备正确性、CUDA graph capture/replay 证据；它们是 correctness-first 路径，不构成端到端性能结论。
4. **W4A16 的边界。** 当前 W4A16 只有项目内 Triton 实现：`operators/w4a16/triton/`；`myvllm/layers/linear.py` 硬导入该实现并断言 `tp=1`。Marlin 已整体删除，`pyproject.toml` 没有 `marlin` extra，`Config` 也不存在 `w4a16_backend`，因此不得杜撰 Marlin 或可配置 W4A16 backend。实现、导入面与验证边界见[算子子系统](operators/overview.md)。
5. `speculative_method` 支持 `"ngram"` 与 `"eagle3"`。EAGLE-3 已由 `Eagle3Proposer` 和 `ModelRunner.run_speculative()` 接入；它要求 TP=1，finish/abort/preempt 必须经 `dead_seq_ids` 显式释放 draft 状态，前缀命中序列禁用投机，且 `temperature==0` 必须逐 token 等价。其生命周期与正确性见[投机解码](engine/speculative.md)，端到端性能未覆盖。

## 章节地图

- [架构总览](architecture/overview.md)：能力边界、主线关系与系统归属。
- [引擎执行](architecture/engine.md)与[分页 KV Cache](architecture/kv-cache.md)：调度、块表、布局、前缀复用和驱逐。
- [正式 W8A8](quantization/w8a8.md)与[其他量化路径](quantization/other-paths.md)：生产工件、后端与 oracle 边界。
- [模型与层](model/layers.md)：模型注册、Linear、attention 和 sampler。
- [算子](operators/overview.md)：契约、后端和具体 kernel 的分层。
- [异步引擎](engine/async.md)、[投机解码](engine/speculative.md)、[PD 原型](engine/pd.md)与[Qwen3.5 混合状态](engine/hybrid-qwen35.md)：额外运行模型及持久状态的所有权。
- [性能分析](profiling/benchmarks.md)与[质量门禁](profiling/evaluation.md)：测量层级与性能结论的质量边界。
- [HTTP 服务](interfaces/server.md)：OpenAI 风格接口、流式传输与错误契约。

## 任务路由

| 变更领域或意图 | 相关页面 | 精确入口 | 重要符号或类型 | 聚焦测试 | 最小验证 |
|---|---|---|---|---|---|
| 调度、混合批或抢占 | [引擎执行](architecture/engine.md) | `myvllm/engine/scheduler.py` | `Scheduler.schedule`、`postprocess` | `tests/engine/test_scheduler.py`、`test_mixed_prefill.py` | `uv run pytest tests/engine/test_scheduler.py tests/engine/test_mixed_prefill.py -q` |
| KV layout、写读或驱逐 | [分页 KV Cache](architecture/kv-cache.md) | `myvllm/engine/kv_layout.py`、`eviction.py` | `KVQuantMode`、`build_kv_cache`、`PagedEvictionRunner` | `test_kv_layout.py`、`test_kv_backend.py`、`test_eviction_policy.py` | `uv run pytest tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_kv_backend.py tests/engine/kv_cache/test_eviction_policy.py -q` |
| compressed-tensors W8A8 或 Linear | [正式 W8A8](quantization/w8a8.md) | `myvllm/quant/compressed_tensors.py`、`layers/linear.py` | `inspect_quant_artifact`、`resolve_linear_backend`、`LinearBase` | `test_w8a8_loader.py`、`test_compressed_tensors_fp8.py` | `uv run pytest tests/quantization/test_w8a8_loader.py tests/quantization/test_compressed_tensors_fp8.py tests/quantization/test_quant_scheme.py -q` |
| attention、融合量化、GEMM 或 W4A16 | [算子](operators/overview.md) | `operators/`、`myvllm/config.py`、`myvllm/layers/linear.py` | `Config._resolve_operator_backend`、`paged_prefill_quantized_cuda`、W4A16 的 Triton hard import | 各族 `operators/*/test.py`；W4A16 聚焦测试未由当前可读树证实 | `uv run python operators/mini_flash_attention/test.py --backends pytorch,triton`；W4A16 改动按其实际测试入口运行 |
| 模型层或新 architecture | [模型与层](model/layers.md) | `myvllm/engine/model_runner.py`、`myvllm/models/`、`myvllm/layers/` | `MODEL_REGISTRY`、`get_model_class`、`packed_modules_mapping` | `tests/engine/test_model_runner_spec.py` | `uv run pytest tests/engine/test_model_runner_spec.py -q` |
| Qwen3.5 GDN、前缀 checkpoint 或抢占恢复 | [Qwen3.5 混合状态](engine/hybrid-qwen35.md) | `myvllm/engine/hybrid_state.py`、`hybrid_prefix.py`、`hybrid_swap.py` | `HybridStatePool`、`HybridStateIndex`、`HybridSwapManager` | `test_hybrid_state_index.py`、`test_hybrid_prefix_two_tier.py` | `uv run pytest tests/engine/kv_cache/test_hybrid_state_index.py tests/engine/kv_cache/test_hybrid_prefix_two_tier.py -q` |
| N-gram、EAGLE-3 或 PD | [投机解码](engine/speculative.md)、[PD 原型](engine/pd.md) | `myvllm/engine/speculative.py` | `Eagle3Proposer`、`rejection_verify`、`ModelRunner.run_speculative` | `test_rejection_verify.py`、`test_eagle3_proposer.py`、`test_scheduler_spec.py` | `uv run pytest tests/speculative/test_rejection_verify.py tests/speculative/test_eagle3_proposer.py tests/engine/test_scheduler_spec.py -q` |
| 性能或质量结论 | [性能分析](profiling/benchmarks.md)、[质量门禁](profiling/evaluation.md) | `tests/benchmarks/bench_serving.py`、`protocol.py`、`quality_eval.py` | `run_with_latency`、`write_result_document`、`RunManifest` | `test_bench_serving.py`、`test_quality_eval.py` | `uv run pytest tests/benchmarks/test_bench_serving.py tests/benchmarks/test_quality_eval.py -q`；发布主张再按页面运行条件性实验并归档 `results/` |

## 常用验证

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

前者是 CPU 快回归；后者在无 CUDA 时会跳过 GPU marker。先按任务路由运行聚焦测试；只有修改 GPU kernel、模型消费面、质量或性能结论时，才扩大到对应的条件性检查。

## Backlog

- PPL、逐 logits fidelity 与 lm-eval adapter 没有独立执行器；`tests/benchmarks/quality_eval.py` 只覆盖 GSM8K/C-Eval 生成式任务质量，不能替代这些门禁。当前也没有 `results/` 产物可支撑质量结论；详见[质量门禁](profiling/evaluation.md)。
- EAGLE-3 已完成接线和生命周期验证，但接受长度、TTFT/TPOT、吞吐及其与 W8A8/INT8 KV 组合的端到端测量未覆盖；详见[投机解码](engine/speculative.md)。
- `AsyncLLMEngine` 的当前测试树没有可定位的专用测试文件；取消、线程故障、关闭和块回收应补充聚焦回归后再把该页的验证命令写入路由。源锚点：`myvllm/engine/` 与[异步引擎](engine/async.md)。
