---
type: 快速开始
title: nano-vllm-opt Wiki 导航与安全变更入口
description: 面向 Qwen3-4B compressed-tensors W8A8 INT8/FP8、scale-only 分页 KV 与显式 Triton/CUDA 推理链路的源码导航、关键约束和最小验证索引。
tags: [overview, navigation, qwen3]
---

# nano-vllm-opt Wiki 导航与安全变更入口

本仓库在 RTX 4070 SUPER 12GB 目标上实现 Qwen3 推理优化链路：compressed-tensors W8A8 INT8/FP8、scale-only INT8/FP8 分页 KV、Triton 与显式 CUDA 注意力、缓存管理及评测。入口是 `myvllm.LLM`（同步离线生成）、`AsyncLLMEngine`（异步流）和 `python -m myvllm.server`（HTTP）。从[架构总览](architecture/overview.md)开始可获得能力归属和跨系统不变式。

本 wiki 只说明代码结构、执行路径与约束。W8A8 INT8/FP8 与量化 KV 的实测数字（PPL、Recovery、容量、吞吐和 serving）在仓库根 `README.md` 和 `results/`，不在本 wiki 内重复；两者对数值结论不一致时以 `results/` 为准。

## 章节地图

- [引擎执行](architecture/engine.md)：`LLMEngine`、调度、混合批、TP、CUDA graph、block size。
- [分页 KV Cache](architecture/kv-cache.md)：INT8 layout、生命周期、前缀共享、驱逐和后端。
- [正式 W8A8](quantization/w8a8.md)：compressed-tensors INT8/FP8 工件、方案匹配、Linear、融合与 GEMM 后端。
- [其他量化路径](quantization/other-paths.md)：在线 INT8、W4A16 与 RTN/SmoothQuant oracle 边界。
- [模型与层](model/layers.md)：Qwen3/Llama registry、TP Linear、attention、模型扩展。
- [算子](operators/overview.md)：后端注册、Triton/CUDA attention、融合量化、INT8/FP8 GEMM、KV 与固定 W4A16 边界。
- [异步引擎](engine/async.md)、[投机解码](engine/speculative.md)、[PD 原型](engine/pd.md)：三种独立状态所有权和支持面；投机页覆盖 N-gram 与已接入 worker 的 EAGLE-3。
- [HTTP 服务](interfaces/server.md)：OpenAI 风格 endpoint、SSE、错误契约。
- [质量门禁](profiling/evaluation.md) 与 [三层性能分析](profiling/benchmarks.md)：PPL/logits/Recovery 门禁，以及算子→引擎→端到端的归因方法。

## 任务路由

| 想改什么 | 首读页面 | owning 文件/符号 | 聚焦测试 | 最小验证 |
|---|---|---|---|---|
| 调度或 mixed batch | [引擎执行](architecture/engine.md) | `Scheduler.schedule`、`postprocess` | `tests/engine/test_scheduler.py`、`test_mixed_prefill.py` | `uv run pytest tests/engine/test_scheduler.py tests/engine/test_mixed_prefill.py -q` |
| KV layout、INT8/FP8 写读、CUDA/Triton 消费端或驱逐 | [分页 KV Cache](architecture/kv-cache.md) | `KVQuantMode`、`build_kv_cache`、`QuantizedKVBackend`、`BlockManager.evict` | `test_backend_capability_matrix.py`、`test_paged_prefill_quantized_cuda.py`、`test_paged_decode_quantized_cuda.py` | `uv run pytest tests/engine/kv_cache/test_backend_capability_matrix.py -q` |
| compressed-tensors W8A8 INT8/FP8 工件、方案或 Linear | [正式 W8A8](quantization/w8a8.md) | `inspect_quant_artifact`、`match_execution_plan`、`resolve_linear_backend`、`LinearBase` | `test_w8a8_loader.py`、`test_compressed_tensors_fp8.py`、`test_fp8_backend_resolution.py` | `uv run pytest tests/quantization/test_w8a8_loader.py tests/quantization/test_compressed_tensors_fp8.py tests/quantization/test_quant_scheme.py -q` |
| attention、融合量化或 GEMM backend | [算子](operators/overview.md) | `Config._resolve_operator_backend`、`resolve_linear_backend`、各算子族 `__init__.py`、`paged_prefill_quantized_cuda` | `operators/*/test.py`、`test_paged_prefill_quantized_cuda.py`、`test_fp8_gemm.py` | `uv run python operators/mini_flash_attention/test.py --backends pytorch,triton` |
| 模型结构或新增 architecture | [模型与层](model/layers.md) | `MODEL_REGISTRY`、模型类、`packed_modules_mapping` | `test_model_runner_spec.py` | `uv run pytest tests/engine/test_model_runner_spec.py -q` |
| HTTP/流式取消 | [HTTP 服务](interfaces/server.md)、[异步引擎](engine/async.md) | `create_app`、`AsyncLLMEngine.generate` | `test_server_protocol.py`、`test_async_engine.py` | `uv run pytest tests/entrypoints/test_server_protocol.py -q` |
| N-gram/EAGLE-3 投机或 PD | [投机解码](engine/speculative.md)、[PD 原型](engine/pd.md) | `NgramProposer`、`Eagle3Proposer`、`ModelRunner.run_speculative`、`rejection_verify`、`PDEngine` | `test_rejection_verify.py`、`test_eagle3_proposer.py`、`test_scheduler_spec.py`、`tests/distributed/pd/` | `uv run pytest tests/speculative/test_rejection_verify.py tests/speculative/test_eagle3_proposer.py tests/engine/test_scheduler_spec.py -q` |
| W4A16 权重布局或 GEMM | [其他量化路径](quantization/other-paths.md)、[算子](operators/overview.md) | `LinearBase`、`myvllm.layers.w4a16_triton.w4a16_gemm` | `test_w4a16_linear.py`、`test_w4a16.py` | `uv run pytest tests/quantization/test_w4a16_linear.py tests/kernels/test_w4a16.py -q` |
| 性能测量、TTFT/TPOT、容量或归因 | [三层性能分析](profiling/benchmarks.md) | `run_with_latency`、`op_serving_cell`、`op_kv_tier_scan`、`op_eviction_matrix`、`write_result_document` | benchmark 已精简为运行入口，无独立 `test_*.py` | `uv run pytest tests -q`；性能结论再条件性运行相应旗舰入口 |
| PPL、logits fidelity、Recovery 或 adapter | [质量门禁](profiling/evaluation.md) | `LLMEngine.forward_logits`、`LLMEngine.forward_logits_chunked` | 旧质量执行器与独立测试已移除 | `uv run pytest tests -q`；当前工作树未覆盖可复现质量门禁执行器 |

## 先检查的硬约束

1. 正式 W8A8 只加载 compressed-tensors 产物：`int-quantized` 匹配 `w8a8_int8`，`float-quantized` 匹配 `w8a8_fp8`；`config_groups` 才是量化语义事实源。`rtn.py`、`smoothquant.py` 和在线 `int8` 都不是生产血缘。
2. 当前 8-bit KV 是在线、逐 token、逐 KV head 的 scale-only 对称量化：INT8 payload 为 signed `torch.int8`，FP8 payload 为 `torch.float8_e4m3fn`，两者都以同槽 FP32 scale 与物理 block 同生共死；旧 asymmetric `uint8 + [scale,zero]` 只保留作冻结对照。
3. `kvcache_block_size` 默认 16，必须为不小于 16 的 2 的幂；这是 Triton tile/寻址硬约束。
4. 不可用的格式、内核或方法必须错误或由 Config 显式选择；不能加 silent fallback。`operator_backend` 的默认取向在配置期解析成具体 attention、producer 和 GEMM 子后端并写日志，不是运行期回退；显式子字段优先。
5. 前缀哈希、引用计数、空闲队列是 nano-vLLM 基础机制的继承/适配，不应归功为本项目原创。
6. W4A16 只调用项目内 `myvllm/layers/w4a16_triton.py`，packed 权重当前断言 TP=1；Marlin、`w4a16_backend` 和 `marlin` extra 均不存在。
7. `attention_backend="cuda"` 是显式完整接线：FP16/BF16 以及 scale-only INT8/FP8 的写入、分页 prefill 和 decode 均走 CUDA；量化路径只有正确性与独立 kernel CUDA graph 证据，不能写成端到端性能收益。
8. 投机请求允许 `temperature=0`；N-gram/EAGLE-3 的贪心验证必须与非投机逐 token 一致。EAGLE-3 的 finish、abort、preempt 仍必须通过 `dead_seq_ids` 显式释放 worker 侧 draft 状态。

## 常用验证

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

前者是 CPU 快回归；后者的 GPU marker 在无 CUDA 时会跳过相应用例，因此 CI 绿不等于真实 kernel、CUDA graph、模型端到端已验证。针对变更先按上表跑聚焦测试，再按需要运行 GPU/真实模型评测。

## Backlog

- `tests/benchmarks/` 中旧 PPL、logits fidelity、Recovery 与 lm-eval adapter 执行器已移除；当前只有[质量门禁](profiling/evaluation.md)的方法论与历史结果判读口径，缺少可复现的现行质量测量入口，因此这类结论在当前工作树中未覆盖。
- EAGLE-3 已接入 scheduler 槽位预留与 worker 侧提案，但接受长度、W8A8/INT8 KV 组合和端到端性能仍无当前 `results/` 证据；这是明确的验证边界而非未记录系统，详见[投机解码](engine/speculative.md)。