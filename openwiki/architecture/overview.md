---
type: 架构总览
title: nano-vllm-opt 架构与能力边界
description: 面向 Qwen3-4B 的 compressed-tensors W8A8 INT8/FP8、scale-only 分页 KV Cache 与显式 Triton/CUDA 推理链路总览，说明实现归属、对照来源和能力边界。
tags: [architecture, inference, w8a8, kv-cache]
---

# 架构与能力边界

本仓库在 nano-vLLM 的小型推理引擎基础上，面向单张 RTX 4070 SUPER 12GB 的 Qwen3-4B 推理实验，连接三条核心优化：**compressed-tensors W8A8 INT8/FP8 权重与动态 A8 激活**、**在线 scale-only INT8/FP8 分页 KV Cache**、以及从 `operators/` 接线的 Triton 与显式 CUDA 注意力、producer 融合量化和 GEMM 算子。请求的调度、分页块表和模型计算由 `myvllm/` 管理；历史性能与质量数字及其适用边界由 `docs/optimization-report.md` 集中说明，不应被当前代码的可运行性替代。

## 事实裁决与能力归属

发生冲突时，本文档采用如下顺序：当前任务要求 > `.superpowers/specs/` 中已确认的 feature spec（本地保留、未随仓库公开）> `docs/optimization-report.md` 的历史实测与边界 > 当前代码、测试和配置 > README 与本 wiki。`data/`、`logs/`、`.codegraph/` 是生成物或索引，不作为事实源；`.superpowers/plans/` 是历史计划。项目范围与架构导航原先由 `docs/project-design-report.md` 和 `docs/architecture.md` 承担，两者已从仓库移除，改由本页和 [导航与任务路由](../quickstart.md) 承担。未实测的数字不构成已验证结论。

| 类别 | 本仓库实际接线/实现 | 不能据此声称的能力 |
|---|---|---|
| 调度和前缀复用 | `Scheduler`、`BlockManager`、`Sequence` 负责本仓库的接线、INT8 适配和驱逐协同 | 前缀链式哈希、引用计数、空闲队列来自 nano-vLLM 的既有设计；不是本项目原创 |
| W8A8 | compressed-tensors `int-quantized` 与 `float-quantized` 分别匹配正式 `w8a8_int8`、`w8a8_fp8`；`config_groups` 语义与存储格式必须一致，见 [W8A8 工件与执行](../quantization/w8a8.md) | `rtn.py`、`smoothquant.py` 和在线 `int8` 不能替代该生产血缘；FP8_BLOCK 被明确拒绝 |
| 注意力/融合量化 | `Config.operator_backend` 默认 `"cutlass"`，在配置期将 attention 与 producer 子后端解析为 CUDA；`"triton"` 明确保留 Triton 路径，`attention_backend="cuda"` 也可直接指定原生 CUDA | 算子包不自动择优；PyTorch 多数入口是 oracle。已解析目标 backend 不可用必须报错，不能在运行期退回 |
| 8-bit KV | INT8 使用 signed `torch.int8`、FP8 使用 `torch.float8_e4m3fn`；两者都将逐 token、逐 KV head 的 FP32 scale 与 payload 分页同槽绑定；Triton 与显式 CUDA consumer 都直接融合读取 | 旧 asymmetric `uint8 + [scale,zero]` 仅是冻结对照；8-bit KV 不支持 FlashAttention；CUDA 正确性证据不能外推性能 |
| W4A16 | `myvllm.layers.linear` 直接调用项目内 `myvllm.layers.w4a16_triton.w4a16_gemm`，GPTQ packed 权重当前仅支持 TP=1 | Marlin 已删除；不存在 `w4a16_backend` 配置、`marlin` extra 或 `operators/w4a16/` 多后端族 |
| PD 与投机 | N-gram 在 scheduler 侧提案；EAGLE-3 由 scheduler 预留槽位并在 worker 侧维护 draft KV、生成提案；PD 是双 worker 原型 | EAGLE-3 尚无接受长度、W8A8/INT8 KV 组合或端到端性能结论；PD 不共享主引擎的 prefix cache/BlockManager |
| 外部组件 | FlashAttention 仅对照后端；llm-compressor 生产量化工件 | 不应把外部库、上游 vLLM/nano-vLLM、EAGLE/SGLang 的能力归功本仓库 |

## 主运行链路

```mermaid
flowchart TD
    Client["LLM 或 AsyncLLMEngine"] --> Engine["LLMEngine"]
    Engine --> Sched["Scheduler 与 BlockManager"]
    Sched --> Runner["ModelRunner"]
    Runner --> Model["Qwen3 或 Llama 模型层"]
    Runner --> Layout["KV layout 和 block table"]
    Model --> KVBackend["KVCacheBackend"]
    KVBackend --> Ops["operators 显式 Triton 或 CUDA attention"]
    Model --> Gemm["INT8 或 FP8 GEMM 或 W4A16"]
    Layout --> KVBackend
    Sched --> Evict["PagedEvictionRunner 可选"]
```

图示为同步主引擎：`LLMEngine.step()` 先由 `Scheduler.schedule()` 分配 prefill/decode 批和物理块，随后 `ModelRunner.run()` 生成 device metadata 并执行模型，最后由 `postprocess` 提交 token、缓存进度和释放。驱逐仅在已配置时位于模型步之后。详见[引擎执行与调度](engine.md)、[分页 KV Cache](kv-cache.md)。

## 不可弱化的不变式

1. **真实 W8A8 只接受 compressed-tensors。** `Config.__post_init__` 识别 `quant_method="compressed-tensors"` 后，以顶层 `format` 预判 `w8a8_int8` 或 `w8a8_fp8`，再由 `inspect_quant_artifact()` 按 `config_groups` 匹配 `QuantScheme` 并核对存储格式；检查、加载和 Linear 的严格契约见[W8A8 工件与执行](../quantization/w8a8.md)。
2. **8-bit KV 是在线 scale-only 对称量化。** INT8 payload 是 signed `torch.int8`，FP8 payload 是 `torch.float8_e4m3fn`；每个 token、每个 KV head 都有同位置 FP32 scale，生命周期与物理 block 一致，绝不能脱离 payload 跨槽复用。模式名与执行分派集中在 `KVQuantMode`；详见[分页 KV Cache](kv-cache.md)。
3. **`kvcache_block_size` 不是普通调参。** 默认 16，且必须为不小于 16 的 2 的幂；这是 Triton tile/warp 对齐以及布局、slot 映射、驱逐闭块判定共同依赖的硬约束。详见[引擎执行与调度](engine.md)。
4. **禁止 silent fallback。** 未注册模型、未知量化/KV/注意力后端、缺失 FlashAttention、非法工件和 EAGLE-3 draft KV 超限均显式报错；EAGLE-3 前缀命中时会可观测地禁用该序列投机，而不是用残缺历史。W8A8 INT8 profile 非严格不兼容可观测地禁用 producer fusion 并发 `W8A8_DISPATCH` warning；FP8 `auto_probe` 是 Config 明确选择的实测路由，损坏的跨进程性能缓存只会触发重测，不会改变候选执行语义。算子注册表不自动选择后端。
5. **评测口径必须指明路径。** fresh PPL 不读取 8-bit KV；只有 chunked 路径会消费分页量化 KV。性能、精度、抽样与环境口径见[质量评测协议](../profiling/evaluation.md)和[性能实验](../profiling/benchmarks.md)。

## 页面导航

- [引擎执行与调度](engine.md)：请求状态、混合批、CUDA graph、TP 和 block size 传播。
- [分页 KV Cache](kv-cache.md)：布局、backend、前缀复用、驱逐、物理生命周期。
- [W8A8 工件与执行](../quantization/w8a8.md)：compressed-tensors INT8/FP8 生产血缘、方案与后端。
- [模型层与加载](../model/layers.md)：Qwen3/Llama、TP Linear、attention 与采样。
- [算子](../operators/overview.md)：Triton 接线、oracle、GEMM、KV 写入和 W4A16。
- [异步引擎](../engine/async.md)、[N-gram/EAGLE-3 投机](../engine/speculative.md)与 [PD 原型](../engine/pd.md)：附加运行模型的状态所有权和能力边界。

## 验证

```bash
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```

第一条是 CPU 快回归；第二条在无 CUDA 时会按 `tests/conftest.py` 的 marker 跳过 GPU 用例，不能等同于 GPU kernel、CUDA graph 或真实模型验证。 graph 或真实模型验证。