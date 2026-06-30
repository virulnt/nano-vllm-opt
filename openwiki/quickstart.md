---
type: 快速开始
title: nano-vllm-opt Wiki 导航与安全变更入口
description: 面向 Qwen3-4B W8A8、INT8 分页 KV 和 Triton 推理链路的源码导航、关键约束与最小验证索引。
tags: [overview, navigation, qwen3]
---

# nano-vllm-opt Wiki 导航与安全变更入口

本仓库在 RTX 4070 SUPER 12GB 目标上实现 Qwen3 推理优化链路：正式 W8A8、INT8 分页 KV、Triton attention、缓存管理与评测。入口是 `myvllm.LLM`（同步离线生成）、`AsyncLLMEngine`（异步流）和 `python -m myvllm.server`（HTTP）。从[架构总览](architecture/overview.md)开始可获得能力归属和跨系统不变式。

本 wiki 只说明代码结构、执行路径与约束。W8A8 与 INT8 KV 的实测数字（PPL 对比、下游 Recovery、KV 容量与吞吐矩阵）在仓库根 `README.md` 和 `results/`，不在本 wiki 内重复；两者对数值结论不一致时以 `results/` 为准。

## 章节地图

- [引擎执行](architecture/engine.md)：`LLMEngine`、调度、混合批、TP、CUDA graph、block size。
- [分页 KV Cache](architecture/kv-cache.md)：INT8 layout、生命周期、前缀共享、驱逐和后端。
- [正式 W8A8](quantization/w8a8.md)：唯一 compressed-tensors 工件、loader、Linear、fusion/profile。
- [其他量化路径](quantization/other-paths.md)：在线 INT8、W4A16 与 RTN/SmoothQuant oracle 边界。
- [模型与层](model/layers.md)：Qwen3/Llama registry、TP Linear、attention、模型扩展。
- [算子](operators/overview.md)：Triton attention/fused quant、KV、INT8 GEMM 与 W4A16。
- [异步引擎](engine/async.md)、[投机解码](engine/speculative.md)、[PD 原型](engine/pd.md)：三种独立状态所有权和支持面。
- [HTTP 服务](interfaces/server.md)：OpenAI 风格 endpoint、SSE、错误契约。
- [质量评测](profiling/evaluation.md) 与 [性能实验](profiling/benchmarks.md)：口径、复现和结果解释。

## 任务路由

| 想改什么 | 首读页面 | owning 文件/符号 | 聚焦测试 | 最小验证 |
|---|---|---|---|---|
| 调度或 mixed batch | [引擎执行](architecture/engine.md) | `Scheduler.schedule`、`postprocess` | `tests/engine/test_scheduler.py`、`test_mixed_prefill.py` | `uv run pytest tests/engine/test_scheduler.py tests/engine/test_mixed_prefill.py -q` |
| KV layout、INT8/FP8 写读或驱逐 | [分页 KV Cache](architecture/kv-cache.md) | `KVQuantMode`、`build_kv_cache`、`CudaQuantizedKVBackend`、`BlockManager.evict` | `tests/engine/kv_cache/`、`test_store_kvcache_int8.py`、`test_store_kvcache_fp8.py` | `uv run pytest tests/engine/kv_cache/test_kv_quant_mode.py tests/engine/kv_cache/test_kv_layout.py tests/engine/kv_cache/test_kv_backend.py -q` |
| W8A8 loader/fusion | [正式 W8A8](quantization/w8a8.md) | `inspect_quant_artifact`、`load_model`、`LinearBase` | `test_w8a8_loader.py`、`test_quant_dispatch.py` | `uv run pytest tests/quantization/test_w8a8_loader.py tests/quantization/test_quant_dispatch.py -q` |
| attention 或 fused quant kernel | [算子](operators/overview.md) | `operators.mini_flash_attention.triton`、`operators.fused_quant.triton` | `tests/kernels/test_paged_prefill_int8.py`、`test_fused_activation_quant.py` | `uv run python operators/mini_flash_attention/test.py --backends pytorch,triton` |
| 模型结构或新增 architecture | [模型与层](model/layers.md) | `MODEL_REGISTRY`、模型类、`packed_modules_mapping` | `test_model_runner_spec.py` | `uv run pytest tests/engine/test_model_runner_spec.py -q` |
| HTTP/流式取消 | [HTTP 服务](interfaces/server.md)、[异步引擎](engine/async.md) | `create_app`、`AsyncLLMEngine.generate` | `test_server_protocol.py`、`test_async_engine.py` | `uv run pytest tests/entrypoints/test_server_protocol.py -q` |
| 投机或 PD | [投机解码](engine/speculative.md)、[PD 原型](engine/pd.md) | `NgramProposer`、`rejection_verify`、`PDEngine` | `tests/speculative/`、`tests/distributed/pd/` | `uv run pytest tests/speculative/test_ngram_proposer.py tests/speculative/test_rejection_verify.py -q` |
| W4A16 权重布局或 GEMM | [其他量化路径](quantization/other-paths.md)、[算子](operators/overview.md) | `LinearBase`、`w4a16_gemm` | `test_w4a16_linear.py`、`test_w4a16.py` | `uv run pytest tests/quantization/test_w4a16_linear.py tests/kernels/test_w4a16.py -q` |
| serving 并发、容量与用户指标 | [性能实验](profiling/benchmarks.md) | `op_serving_cell`、`_ServingProbe`、`format_report` | `tests/benchmarks/test_bench_serving.py` | `uv run pytest tests/benchmarks/test_bench_serving.py -q` |
| 数值/性能结论 | [质量评测](profiling/evaluation.md)、[性能实验](profiling/benchmarks.md) | `benchmarks/protocol.py`、`scripts/eval_*` | `tests/evals/`、`tests/benchmarks/` | `uv run pytest tests/evals tests/benchmarks/test_protocol.py -q` |

## 先检查的硬约束

1. 正式 W8A8 只加载 compressed-tensors `int-quantized` 产物；`rtn.py`、`smoothquant.py` 和在线 `int8` 都不是生产血缘。
2. 当前 8-bit KV 是在线、逐 token、逐 KV head 的 scale-only 对称量化：INT8 payload 为 signed `torch.int8`，FP8 payload 为 `torch.float8_e4m3fn`，两者都以同槽 FP32 scale 与物理 block 同生共死；旧 asymmetric `uint8 + [scale,zero]` 只保留作冻结对照。
3. `kvcache_block_size` 默认 16，必须为不小于 16 的 2 的幂；这是 Triton tile/寻址硬约束。
4. 不可用的格式、内核或方法必须错误、结构化 warning 或显式 Config 选择；不能加 silent fallback。
5. 前缀哈希、引用计数、空闲队列是 nano-vLLM 基础机制的继承/适配，不应归功为本项目原创。
6. W4A16 只调用项目内 `operators/w4a16/triton/`，packed 权重当前断言 TP=1；Marlin、`w4a16_backend` 和 `marlin` extra 均不存在。

## 常用验证

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

前者是 CPU 快回归；后者的 GPU marker 在无 CUDA 时会跳过相应用例，因此 CI 绿不等于真实 kernel、CUDA graph、模型端到端已验证。针对变更先按上表跑聚焦测试，再按需要运行 GPU/真实模型评测。

## Backlog

无已知因证据不足而延后的重大系统。EAGLE-3 被源码明确限定为 Stage A，尚未接入 `Scheduler`；这不是文档缺口，详见[投机解码](engine/speculative.md)。