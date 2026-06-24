# nano-vllm-opt 总体架构

本文是面向求职评审和新贡献者的架构入口，用五到十分钟说明项目解决的问题、三条核心
数据流和代码边界。完整需求、风险、实测摘要与交付状态以
[项目设计报告](project-design-report.md)为准；单项设计契约见 [RFC 索引](rfcs/README.md)。

## 1. 问题与约束

目标是在 RTX 4070 SUPER 12 GB 上运行 Qwen3-4B，并同时处理三类瓶颈：

1. BF16 权重挤占显存，限制可用 KV cache；
2. 长上下文 KV cache 同时消耗容量与 decode 带宽；
3. 只缩短逻辑 attention window 不会归还物理页，无法提高固定显存池并发。

本项目基于 nano-vLLM 增量实现，不重写其 continuous batching、prefix hash、引用计数和
free list。核心贡献是 W8A8/INT8 KV 表示与融合执行、INT8 页的 prefix 生命周期适配，
以及按固定预算回收真实物理页。

## 2. 系统数据流

```mermaid
flowchart LR
    A[compressed-tensors<br>W8A8 artifact] --> B[inspect + strict load]
    B --> C[per-token A8]
    C --> D[INT8 GEMM / producer fusion]

    E[ModelRunner K/V] --> F[asymmetric uint8 store]
    F --> G[payload + qparams + score]
    G --> H[paged decode]
    G --> I[prefix/chunked prefill]
    G --> J[prefix sharing]
    G --> K[page eviction]

    D --> L[LLMEngine]
    H --> L
    I --> L
    J --> L
    K --> L
```

### 权重与激活

正式 W8A8 路径只接受 llm-compressor 导出的 compressed-tensors
`int-quantized` artifact。权重保持 INT8，激活运行时执行 per-token 动态 A8；
producer fusion 允许 RMSNorm/SwiGLU 直接产生 A8，避免中间 FP 激活写回后再次读取。

### 分页 KV cache

KV 在线量化为 per-token-per-KV-head asymmetric uint8。每个物理 block 的 K/V payload
与 `[scale, zero]` qparams 共享层号和 block id，分配、共享、复用与回收同生命周期。
fresh prefill 有意使用原精度 K/V；decode、prefix hit 和 chunked prefill 才回读 INT8 页。

### 缓存生命周期

prefix cache 继续使用 nano-vLLM 的哈希链、引用计数和空闲队列。PagedEviction 在完整
256-token 页上决策：共享页先解引用，引用归零才物理回收。驱逐后 RoPE 使用真实 token
位置，block table、slot mapping 和 context length 使用 retained length。

## 3. 控制流

```mermaid
sequenceDiagram
    participant API as LLM / API
    participant E as LLMEngine
    participant S as Scheduler
    participant R as ModelRunner
    participant K as KV Backend

    API->>E: add request
    E->>S: schedule
    S-->>E: sequences + token budget
    E->>R: run prefill/decode
    R->>K: store K/V + attention
    K-->>R: hidden states
    R-->>E: sampled/verified tokens
    E->>S: postprocess
    S-->>E: state + block lifecycle
```

Scheduler 是 `Sequence` 状态和主机侧 block 引用关系的唯一写入者。ModelRunner 把调度
结果转换为 device metadata；Attention layer 只读取当前 step 的 `Context`，并由显式
配置的 KV backend 选择 FP16、PyTorch oracle 或融合 INT8 路径。

## 4. 模块地图

| 模块 | 主要职责 |
| --- | --- |
| `myvllm/config.py` | 执行路径选择与 fail-fast 组合校验 |
| `myvllm/quant/`、`utils/loader.py` | artifact inspect、严格加载与量化 oracle |
| `myvllm/layers/` | TP linear、attention、RMSNorm、激活和采样 |
| `myvllm/kernels/` | INT8 GEMM、KV 写入/反量化、W4A16、Marlin |
| `operators/attention/` | attention 算子的实现事实源：PyTorch oracle、Triton、native CUDA/CuTe |
| `operators/fused_quant/` | producer-fused RMSNorm/SiLU + A8：PyTorch oracle、Triton、native CUDA |
| `myvllm/engine/model_runner.py` | rank-local 模型、KV cache、CUDA graph 与批次 metadata |
| `myvllm/engine/scheduler.py` | decode/prefill 调度、抢占和序列状态提交 |
| `myvllm/engine/block_manager.py` | prefix sharing、引用计数与物理 block 生命周期 |
| `myvllm/engine/eviction.py` | 页级候选、触发和回收统计 |
| `benchmarks/`、`results/` | 测量实现与真实实验事实 |

## 5. 核心不变式

- 正式 W8A8 与 nano-native RTN/SmoothQuant oracle 的产物血缘不得混淆；
- INT8 KV payload 与 qparams 必须同分配、同共享、同回收；
- `kvcache_block_size=256` 是当前融合核与驱逐语义的硬约束；
- 不支持的 artifact、backend 或配置组合必须显式失败，不允许 silent fallback；
- 性能结论必须绑定硬件、模型、shape、batch、路径、warmup 和复现命令；
- 没有实测的路径标为“未覆盖”，不得从 kernel 加速外推端到端收益。

## 6. 设计与证据导航

| 问题 | 设计 | 证据 |
| --- | --- | --- |
| W8A8 + INT8 KV 与融合执行 | [RFC-0001](rfcs/0001-w8a8-int8-kv.md) | `results/stage1-baseline.md`、`stage2-fused-attention.md` |
| INT8 KV prefix cache 适配 | [RFC-0002](rfcs/0002-prefix-cache.md) | `results/stage3-prefix-reuse.md` |
| 页级 KV cache 驱逐 | [RFC-0003](rfcs/0003-page-eviction.md) | `results/stage4-paged-eviction.md` |
| Benchmark 方法 | [Baseline methodology](benchmarks/baseline.md) | `results/` |
| 长期技术决策 | [ADR 索引](decisions/README.md) | 对应 RFC、代码与 results |

PD 解耦、OpenAI-compatible API、N-gram 投机解码、W4A16/Marlin 和 mixed-batch 是补充
能力，不计入三项核心优化；边界与理由见项目设计报告。
