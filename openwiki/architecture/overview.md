---
type: 架构总览
title: nano-vllm-opt 架构与能力边界
description: 说明 Qwen3、Qwen3.5 text-only 与 Llama 的推理引擎如何组合 compressed-tensors W8A8、分页 KV、混合状态和显式算子后端，并界定当前证据范围。
tags: [architecture, inference, w8a8, kv-cache, qwen35]
openwiki:
  roles: [architecture, repository]
  change_kinds: [inference, quantization, lifecycle, backend]
  source_paths: [myvllm/config.py, myvllm/engine/llm_engine.py, myvllm/engine/scheduler.py, myvllm/engine/model_runner.py]
  symbols: [Config, LLMEngine, Scheduler, ModelRunner]
  test_paths: [tests/engine/test_scheduler.py, tests/engine/test_model_runner_spec.py]
  invariants: [目标算子与量化路径由配置显式选择且不可用时失败。, 正式 W8A8 只接受 compressed-tensors 工件。]
  validation_commands: [uv run pytest tests/engine/test_scheduler.py tests/engine/test_model_runner_spec.py -q]
---

# 架构与能力边界

本仓库以 `myvllm/` 的同步 `LLMEngine` 为核心，面向单卡 Qwen3.5-4B text-only 推理，同时保留 Qwen3 与 Llama 的注册支持。相较 nano-vLLM 的分页请求/块管理基础，本项目将 compressed-tensors W8A8、FP8 KV、显式 CUDA/CUTLASS 后端、GDN 持久状态、两层前缀 checkpoint 与请求级 swap 接入同一执行链。`Config` 在构造期将模型、量化工件、KV 格式、算子后端和生命周期特性校验为自洽组合；`Scheduler` 是请求状态和物理块引用的唯一宿主写入者，`ModelRunner` 只执行 rank-local 模型与设备侧缓存。

发生冲突时遵循：当前实现与测试 > 基准协议与配置 > README 的冻结结果 > 历史工程材料和 wiki。`README.md` 的 `20260910-fp8-readme-v2` 结果有明确硬件与负载边界；原始结果及完整报告未随仓库发布，不能替代变更后的复测证据。`docs/optimization-report.md` 只作历史材料；`data/`、`logs/`、`.codegraph/` 不作为架构证据。项目范围和导航由本页与[快速开始](../quickstart.md)承担。

## 系统归属

| 系统 | 拥有者与职责 | 关键边界 |
|---|---|---|
| 请求与分页调度 | `LLMEngine`、`Scheduler`、`BlockManager`、`Sequence` | 前缀哈希、引用计数和空闲块队列是 nano-vLLM 的既有基础；本项目在其上接入量化、替换策略和状态恢复。`Scheduler` 经 `RuntimeClient` 调用 `GPUWorker`，设备与内存所有权见[运行时所有权与内存规划](runtime-ownership.md) |
| KV 存储与 consumer | `kv_quant.py`、`kv_layout.py`、`kv_backend.py` 和 `operators/` | payload、FP32 scale、block table 的契约见[分页 KV Cache](kv-cache.md)；引用归零后的完整前缀块由[ARC 前缀缓存](prefix-cache.md)管理，而非由 active-KV 驱逐管理 |
| 模型与量化 Linear | `myvllm/models/`、`myvllm/layers/`、`myvllm/quant/` | 正式 W8A8 的唯一输入是 compressed-tensors；RTN/SmoothQuant 仅是数学参考，见[正式 W8A8](../quantization/w8a8.md) |
| 算子实现 | `operators/` | PyTorch、Triton、CUDA/CUTLASS 是显式后端，不自动择优或失败回退，见[算子子系统](../operators/overview.md) |
| Qwen3.5 持久状态 | `hybrid_state.py`、`hybrid_prefix*.py`、`hybrid_swap.py` | GDN state 不属于 paged KV；其前缀检查点、host 层和 swap 由独立池管理。当前 `hybrid_swap` 可与 prefix cache 共存，但两类 host 池不互借，见[Qwen3.5 混合状态](../engine/hybrid-qwen35.md) |
| 投机解码 | `speculative.py`、`scheduler.py`、`model_runner.py` | N-gram 在调度器侧提案；EAGLE-3 的 worker 侧 draft state 必须在 finish、abort 和 preempt 后显式释放。两者的正确性/生命周期证据见[投机解码](../engine/speculative.md)，尚无端到端性能结论 |

## 主运行链路

```mermaid
flowchart TD
    Client["LLM 调用"] --> Engine["LLMEngine"]
    Engine --> Scheduler["Scheduler 与 BlockManager"]
    Scheduler --> Runner["ModelRunner"]
    Runner --> Model["Qwen3 Qwen3.5 或 Llama"]
    Model --> Store["KV backend 写入"]
    Store --> Cache["分页 payload 与可选 FP32 scale"]
    Cache --> Attention["显式 attention consumer"]
    Attention --> Commit["Scheduler postprocess"]
    Commit --> Prefix["前缀复用或替换"]
```

图示为同步主引擎的所有权顺序。`LLMEngine.step()` 先调用 `Scheduler.schedule()` 分配 prefill/decode 工作和块，再由 runner 形成 device metadata 并运行模型；结果必须经 `postprocess` 提交 token、缓存进度和释放，之后才可能进行驱逐或前缀策略操作。调度账本与 CUDA graph 条件见[引擎执行](engine.md)。

## 不可弱化的契约

1. **生产 W8A8 工件血缘。** 只有 `quant_method="compressed-tensors"` 且经 `inspect_quant_artifact()`、`QuantScheme` 验证的工件能进入 `w8a8_int8`/`w8a8_fp8`。在线 `int8`、`rtn.py`、`smoothquant.py` 不构成生产路径。
2. **INT8 KV 的布局。** 当前 INT8 是在线、对称、逐 token、逐 KV head 的 signed `torch.int8` payload，加一个同槽 `torch.float32` scale；没有零点。FP8 同样有同槽 FP32 scale。scale 与物理块同生共死，且 INT8 新布局相对于退役的 `uint8 + [scale,zero]` 契约逐字节等大，不能称为 metadata 显存收益。
3. **块大小。** `kvcache_block_size` 默认 16，必须是大于等于 16 的 2 的幂。这是 layout、slot、Triton tile 和完整块生命周期的共同约束，不是普通调度调参。Qwen3.5 的原精度 FlashAttention 路径另要求它是 256 的倍数。
4. **显式失败。** 未知格式、无效 shape/dtype、缺失目标扩展或不支持的组合必须报错。`operator_backend`、`attention_backend` 与量化子后端在配置期解析；`auto`/`auto_probe` 仅在 Config 明确选择的静态能力矩阵或受限探测范围内路由，均不是运行期失败 fallback。
5. **量化 CUDA attention 的证据范围。** `attention_backend="cuda"` 的 INT8/FP8 写入、prefix/chunked paged prefill 与 decode 已接线；量化 paged prefill 直接读取 payload、FP32 scale 页和 block table，不物化 dense KV，也不回落 Triton。现有证据是正确性与 standalone kernel CUDA graph capture/replay，不是端到端性能结论。
6. **Qwen3.5 是受限新路径。** 仅 text-only、TP=1；FP16 KV 必须配 `flash_attn` 和 256 对齐块，FP8 KV 必须配 Triton。GDN 的 recurrent state 是每请求历史状态，不能伪装为 attention KV 页。

## 导航与变更

- [引擎执行](engine.md)：调度、混合批、提交顺序、块大小与 CUDA graph。
- [运行时所有权与内存规划](runtime-ownership.md)：`LLMEngine -> RuntimeClient -> GPUWorker` 的设备边界、传输接口及先预算后分配的 KV 容量计算。
- [分页 KV Cache](kv-cache.md)：量化布局、后端、驱逐与物理块生命周期；[ARC 前缀缓存](prefix-cache.md)是空闲完整前缀块的复用与替换正本。
- [Qwen3.5 混合状态](../engine/hybrid-qwen35.md)：GDN state、前缀检查点、CPU offload 与 request swap。
- [模型与层](../model/layers.md)：三类已注册模型及层级消费面。
- [算子子系统](../operators/overview.md)：抽象、后端与具体 kernel。
- [正式 W8A8](../quantization/w8a8.md)：工件预检和 Linear/GEMM 接线。
- [投机解码](../engine/speculative.md)：N-gram/EAGLE-3 状态契约；[性能分析](../profiling/benchmarks.md)定义性能主张所需证据链。

```bash
uv run pytest tests/engine/test_scheduler.py tests/engine/test_model_runner_spec.py -q
```

这是普通引擎改动的窄回归。改动 KV consumer、CUDA kernel、Qwen3.5 状态传输或性能结论时，应从对应页面的条件性 GPU/模型检查开始，而不默认把全仓模型实验当作快速验证。