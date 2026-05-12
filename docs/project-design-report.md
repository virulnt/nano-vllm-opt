---
title: nano-vllm-opt 项目设计报告
authors:
  - wangjinxi
creation-date: 2026-07-21
last-updated: 2026-07-26
status: 已实现
---

# nano-vllm-opt 项目设计报告

| 元数据 | 值 |
| --- | --- |
| 状态 | Implemented；部分扩展实验待补齐 |
| 更新日期 | 2026-07-26 |
| 目标硬件 | NVIDIA RTX 4070 SUPER 12 GB |
| 目标模型 | Qwen3-4B |
| 上游基础 | nano-vLLM |
| 核心优化 | W8A8 + INT8 KV 与融合 kernel；prefix cache 适配；page 级 KV cache 驱逐 |
| 事实源 | 本报告 → feature specs → `results/` → 代码与测试 |

> 文档结构组合参考 Alibaba OpenSandbox
> [OSEP template](https://github.com/opensandbox-group/OpenSandbox/blob/main/oseps/osep-template.md.template)
> 与 ByteDance
> [UI-TARS-desktop RFC template](https://github.com/bytedance/UI-TARS-desktop/blob/main/rfcs/template.md)，
> 使用 OSEP 的需求、总体方案、风险缓解、测试计划、基础设施与迁移策略，
> 保留 UI-TARS 的最小示例、项目讲解和待解决问题；针对 AI-infra 项目增加不变式、
> 执行路径、实测证据与 benchmark 边界。

## 文档地图

这是一份“可独立阅读的总设计”，负责说明项目范围、架构、关键决策和证据闭环。仓库内
其他文档按职责分工，不重复维护同一事实：

| 文档层 | 当前落点 | 职责 |
| --- | --- | --- |
| 项目展示与运行入口 | `README.md` | 一分钟理解项目、安装与最小运行 |
| 架构入口 | [`docs/architecture.md`](architecture.md) | 面向外部读者的总体架构、核心数据流与阅读导航 |
| 总体设计 | `docs/project-design-report.md` | 项目范围、三项核心优化、约束、风险和交付状态 |
| 核心 RFC | [`docs/rfcs/`](rfcs/README.md) | 三项核心优化的稳定设计契约与验收边界 |
| 执行 spec | `docs/superpowers/specs/` | 实施过程、设计推导与历史任务约束 |
| Benchmark 方法 | [`docs/benchmarks/baseline.md`](benchmarks/baseline.md) | baseline、矩阵、环境与测量纪律 |
| Benchmark 事实源 | `results/` | 真实命令、环境、失败格、数据摘要和结论 |
| 决策记录 | [`docs/decisions/`](decisions/README.md) | 长期、高代价技术选择的简短 ADR |

三项核心优化已经拆为
[RFC-0001 W8A8 + INT8 KV](rfcs/0001-w8a8-int8-kv.md)、
[RFC-0002 前缀缓存](rfcs/0002-prefix-cache.md) 和
[RFC-0003 页级驱逐](rfcs/0003-page-eviction.md)。W4A16、PD 等仍放补充能力，
不改变项目主线。

## 项目概要

nano-vllm-opt 是一个面向单张 12 GB 消费级 GPU 的推理优化 demo。项目在 nano-vLLM
基础上完成三项核心优化：

1. **W8A8 + INT8 KV 与融合 kernel**：正式权重路径使用 llm-compressor 导出的
   compressed-tensors `int-quantized` 产物；激活运行期动态 A8；KV 在线量化为
   per-token-per-KV-head asymmetric uint8；Triton kernel 覆盖 INT8 GEMM、KV 写入、
   分页解码与分页预填充回读。
2. **INT8 KV 对 prefix cache 的适配**：不重写 nano-vLLM 原有前缀缓存，只保证
   payload、qparams 与命中回读路径在共享、复用、回收时保持一致，并量化冷/热 TTFT。
3. **Page 级 KV cache 驱逐**：在 256-token 物理页上旁挂跨层分数，按固定 token
   预算执行整页驱逐，贯通 retained length、block table、引用计数和前缀缓存语义。

PD 解耦、OpenAI API、N-gram 投机解码、W4A16/Marlin 与 mixed-batch 作为补充能力保留，
但不计入三项核心优化。

## 最小运行示例

正式组合路径由 `Config` 显式选择，不允许静默 fallback：

```python
from myvllm import LLM, SamplingParams

llm = LLM(
    "/path/to/Qwen3-4B-W8A8",
    quantization="w8a8",
    kvcache_dtype="int8",
    attention_backend="triton",
    max_model_len=16384,
)

outputs = llm.generate(
    ["Explain paged KV cache in one paragraph."],
    SamplingParams(temperature=0, max_tokens=128),
)
```

启用 page 级驱逐时增加绝对保留预算：

```python
llm = LLM(
    "/path/to/Qwen3-4B-W8A8",
    quantization="w8a8",
    kvcache_dtype="int8",
    attention_backend="triton",
    kv_eviction_budget_tokens=2048,
    kv_eviction_strategy="score",
)
```

驱逐只支持 INT8 KV、`tensor_parallel_size=1`、非投机解码；非法组合在 `Config`
构造阶段直接失败。

## 背景与动机

Qwen3-4B 的 BF16 权重和长上下文 KV cache 会共同挤压 12 GB 显存。只量化权重会留下
KV 容量与长上下文带宽问题；只量化 KV 又无法释放足够的权重预算；只做逻辑裁剪则不会
真实归还物理页。

项目要回答三个可证伪的问题：

- W8A8 与 INT8 KV 能否在真实引擎路径中组合，而不是只做 fake-quant 或离线反量化？
- INT8 页进入 prefix cache 后，量化元数据与原有块生命周期能否保持一致？
- 固定 KV 预算下，能否按信息分数回收真实物理页，并把容量收益转化成并发吞吐？

## 目标与非目标

### 项目目标

- 在 RTX 4070 SUPER 12 GB 上跑通 Qwen3-4B 的 W8A8 + INT8 KV 组合路径；
- 用严格 artifact inspect/load 阻止格式误判、半加载和运行期权重反量化；
- 为 INT8 KV 提供 fused store、paged decode 和 prefix/chunked paged prefill；
- 验证 prefix hit 的共享生命周期、数值一致性和 TTFT；
- 在固定预算下驱逐完整物理页，保持 block table、slot mapping 与 retained length 一致；
- 用独立 oracle、三档 kernel 对照和端到端矩阵限定性能与质量结论。

### 非目标

- 不把 nano-vLLM 原有哈希链、引用计数、空闲队列或 continuous batching 认领为本项目原创；
- 不支持 INT8 KV 的新鲜 prefill 回读；新鲜 prefill 有意使用原精度 K/V；
- 不支持 page eviction 的 TP>1 或投机解码组合；
- 不宣称 32K 已在 12 GB 卡上跑通；
- 不把 sampled GSM8K/passkey 结果外推成完整社区质量结论；
- 补充能力不计入三项核心优化。

## 需求与验收标准

OSEP 要求把“想做什么”写成可验收约束。本项目的核心要求如下；“已满足”只表示现有
代码和对应证据达到本轮范围，不代表未来硬件、模型和长度组合自动成立。

| 编号 | 需求 | 优先级 | 验收标准与证据 | 状态 |
| --- | --- | --- | --- | --- |
| R1 | 正式 W8A8 路径只加载受支持的 compressed-tensors `int-quantized` 产物 | Must | inspect 在分配模型/GPU 前校验 config、tensor、dtype/shape；loader 无半加载 | 已满足 |
| R2 | 正式路径不得运行期反量化权重或静默回退 FP 权重 | Must | fused/unfused dispatch 只改变激活生产方式；不维护 dual-weight | 已满足 |
| R3 | INT8 KV 使用 uint8 payload 与独立 K/V qparams，同物理页同生命周期 | Must | store、decode、paged prefill oracle 与生命周期测试 | 已满足 |
| R4 | prefix hit/chunked prefill 必须读取 INT8 页，fresh prefill 保持原精度 K/V | Must | cold/hot logits、命中块数与 TTFT 矩阵 | 已满足 |
| R5 | 驱逐必须回收真实物理页，而非只缩短逻辑 attention window | Must | block table、free-list、ref count 与稳定页数实测 | 已满足 |
| R6 | 驱逐后 RoPE 使用真实位置，寻址和 context length 使用 retained length | Must | retained-token 单测与端到端预算上限测试 | 已满足 |
| R7 | kernel 性能必须同时报告 FP16、独立反量化、融合 INT8 三档 | Must | `results/stage2-fused-attention.md` | 已满足 |
| R8 | 所有性能结论必须绑定 GPU、模型、长度、batch、warmup/repeat 和命令 | Must | run manifest 与 results 复现段 | 已满足 |
| R9 | 不受支持组合必须 fail-fast，不得隐式降级 | Must | Config/backend 校验测试 | 已满足 |
| R10 | B2 质量/吞吐及多预算驱逐实验形成完整矩阵 | Should | B2 GSM8K/吞吐、budget 4096/8192 | 待补 |

## 总体方案

不新建一套脱离 nano-vLLM 的推理框架，而是在原有模型执行、分页缓存和调度边界上做三层
增量改造：

1. **表示层**：权重、激活和 KV 分别使用可独立审计的量化契约；
2. **执行层**：融合写入、分页解码和分页预填充 kernel 消除完整反量化中间张量；
3. **生命周期层**：复用原 prefix/ref-count/free-list 机制，增加 qparams 同生命周期和
   page score/retained-length 语义。

这三层按依赖顺序组合：表示层不正确，kernel 没有可信输入；kernel 只快不省页，
无法提高固定显存池并发；生命周期只删逻辑 token 而不释放页，也无法兑现容量收益。

### 约束与注意事项

- 目标硬件和正式数字绑定 RTX 4070 SUPER 12 GB；跨 GPU 只能复用方法，不能复用结论；
- 正式模型为 Qwen3-4B，PD 补充能力的一致性回归使用本地 Qwen3-0.6B；
- W8A8 与 page eviction 当前限定 TP=1；page eviction 与 speculative decoding 互斥；
- page size 继承 nano-vLLM 的 256 token，不等价于论文中的细粒度 token/window 驱逐；
- `results/` 是性能事实源，设计文档只摘要，不手工创造新数字；
- PyTorch reference、独立反量化和 FP16 对照是 oracle，不是需要删除的重复产品路径。

## 详细设计

### 1. 总体架构

```mermaid
flowchart LR
    A[llm-compressor<br>compressed-tensors W8A8] --> B[严格 inspect/load]
    B --> C[动态 per-token A8]
    C --> D[INT8 GEMM / producer fusion]

    E[ModelRunner K/V] --> F[融合 asymmetric uint8 写入<br>payload + qparams + score]
    F --> G[分页 KV cache<br>block size = 256]
    G --> H[paged decode INT8]
    G --> I[prefix/chunked paged prefill INT8]
    G --> J[prefix cache 生命周期适配]
    G --> K[page 级驱逐]

    D --> L[LLMEngine]
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M[correctness / benchmark / quality]
```

| 层 | 主要文件 | 职责 |
| --- | --- | --- |
| 配置与加载 | `myvllm/config.py`、`quant/compressed_tensors.py`、`utils/loader.py` | 格式判定、断言、严格加载 |
| W8A8 计算 | `layers/linear.py`、`layers/{layernorm,activation}.py`、`kernels/triton_{int8_gemm,quant}.py`、`operators/fused_quant/triton/kernel.py` | A8、INT8 GEMM、producer fusion |
| KV 存储 | `engine/kv_layout.py`、`engine/kv_backend.py`、`kernels/store_kvcache_int8.py` | payload/qparams/score 布局与写入 |
| KV 回读 | `operators/attention/triton/{paged_decode_int8,prefill}.py` | fused decode、prefix/chunked prefill |
| 缓存管理 | `engine/{block_manager,sequence,scheduler,eviction}.py` | 前缀共享、引用计数、保留长度、整页驱逐 |
| 评测 | `benchmarks/`、`scripts/eval_recovery.py`、`results/` | 三档 kernel、容量/延迟/质量与复现 |

### 2. 项目核心不变式

1. **W8A8 artifact 血缘**
   - 正式引擎只加载 compressed-tensors `int-quantized`；
   - `quantization="int8"`、RTN 和本地 SmoothQuant 纯函数是对照/oracle，不是正式格式；
   - `lm_head` 不量化。
2. **INT8 KV 布局**
   - 在线 per-token-per-KV-head asymmetric uint8；
   - K/V payload 与 `[scale, zero]` qparams 按同一层、同一物理块索引绑定；
   - page 分配、共享、复用、回收必须同生命周期。
3. **执行路径**
   - fresh prefill 读原精度 K/V；
   - decode、prefix hit 与 chunked prefill 回读 INT8 KV；
   - backend/kernel 不可用时显式报错。
4. **分页语义**
   - `kvcache_block_size` 必须是 256 的整数倍，项目实际口径为 256；
   - 驱逐后 RoPE 位置按真实 token 序号，物理寻址和上下文长度按 retained tokens；
   - 被驱逐序列不再注册为可复用的完整前缀。

### 3. 核心优化一：W8A8 + INT8 KV 与融合 Kernel

详细的 artifact 契约、量化数据流、kernel 边界、三档 benchmark、风险与迁移策略见
[RFC-0001](rfcs/0001-w8a8-int8-kv.md)。总报告只保留项目级结论：

- W8A8 + INT8 KV 的每 token 字节与权重预算算术口径为 **7.6×**；
- INT8 KV 相对同权重的 FP16 KV，池容量实测 **1.95×**；
- CUDA graph 下 B0/B1/B3 吞吐为 326.1 / 328.2 / 330.4 tok/s；
- 解码丙对乙 **1.69×–2.87×**，16K 引擎级逐 token 延迟 59.4 → 46.0 ms；
- 乙档完整临时张量 1024 MiB，丙档约 0.1 MiB；
- GSM8K `limit=200` 的 B3 Recovery 为 100.0%，16K passkey 为 1.00。

证据见 `results/stage1-baseline.md`、`results/stage2-fused-attention.md`。

### 4. 核心优化二：INT8 KV 前缀缓存适配

详细的共享页生命周期、fresh/prefix 分流、paged prefill 与验收方法见
[RFC-0002](rfcs/0002-prefix-cache.md)。该优化复用 nano-vLLM 原有 prefix hash、
ref count 与 free list，只适配 INT8 payload/qparams 生命周期和热命中回读。关键结果：

- fresh vs prefix/chunked logits argmax 一致率 0.99902；
- KL 中位数 1.46e-8；
- 热答案与冷答案 16/16 token 全等；
- B3 4K–16K 热身比 6.1×–22.9×，TTFT 降低 84%–95.6%；
- INT8 热命中仍慢于 FP16 热命中，这是换取约 2× KV 池容量的明确代价。

证据见 `results/stage3-prefix-reuse.md`。

### 5. 核心优化三：页级 KV Cache 驱逐

详细的 score 旁挂、两阶段触发、real-position/retained-addressing 双口径、
共享页回收规则和质量基线见 [RFC-0003](rfcs/0003-page-eviction.md)。关键结果：

- fused score 相对反量化回扫 **177×–801×**，额外显存读 16–112 B vs 78–545 MB；
- 4K 输入/1536 输出下，full 块表涨到 22 页，驱逐方案稳定在 9 页；
- 单序列 TPOT 降 3%–16%，吞吐升 13%–16%；
- 固定显存池总吞吐 29.1 → 75.1 tok/s，提升 **2.6×**；
- 4K、budget=2048 的 needle 恢复率：paged 0.67，位置基线 0.33。

证据见 `results/stage4-paged-eviction.md`。质量数字只覆盖 budget=2048，不外推到其他预算。

### 6. 补充能力

以下能力作为补充保留，不计入三项核心优化：

| 能力 | 代码落点 | 与核心主线的关系 |
| --- | --- | --- |
| PD 解耦串行原型 | `engine/pd_engine.py` | 独立支线；复用分页 KV 布局 |
| OpenAI 兼容流式 API | `engine/async_llm_engine.py`、`server/` | 复用同步引擎 step/abort |
| N-gram 投机解码 | `engine/{ngram,speculative}.py` | 与 page eviction 配置互斥 |
| W4A16/Marlin | `kernels/{w4a16,marlin_gemm,triton_w4a16}.py`、`quant/rtn.py` | 量化对照与格式 oracle |
| mixed-batch | `engine/scheduler.py` | 调度底座；不是三项优化之一 |

这些支线保留各自的 spec、测试和依赖。报告不把“保留”写成“核心贡献”。

## 风险与缓解措施

| 风险 | 触发信号 | 缓解与验收 |
| --- | --- | --- |
| 量化产物被误判，加载到错误 scale/layout | config 语义不符、缺/多 tensor、dtype/shape 异常 | GPU 分配前 strict inspect；失败即终止，不允许半加载 |
| fused kernel 数值“看似接近”但路径错误 | 只和同源实现对比，或完整反量化中间量不透明 | 独立 PyTorch oracle；甲/乙/丙三档；bit/atol/KL/top1 分层门禁 |
| prefix 共享页 payload 与 qparams 生命周期脱节 | 热命中随机漂移、回收后复用旧 scale | 统一物理 block id 绑定；ref count/free-list 生命周期测试 |
| 驱逐破坏位置或 slot mapping | 长度越大越漂移、越界、页数不降 | real position / retained addressing 双口径；页闭合触发；端到端页数上限 |
| 共享页被错误物理释放 | 另一序列仍引用时内容损坏 | 驱逐只先减引用；ref count 归零才进入 free list |
| 性能收益来自不公平基线 | batch、长度、graph、warmup 或临时张量口径不同 | 同形状同配置三档矩阵；manifest 固化环境与命令 |
| 补充能力侵入主线导致组合爆炸 | Config/scheduler/model runner 修改牵连无关路径 | 主线/补充能力显式分层；不支持组合 fail-fast；全 GPU 回归 |
| 全量测试间 CUDA 缓存残留导致伪 OOM | 单测通过、全量后半程分配失败 | 模块 teardown 销毁进程组、GC、`torch.cuda.empty_cache()` |

## 局限与代价

1. **融合 INT8 attention 的带宽利用率未吃满**：丙档仅 25%–40%，瓶颈从 DRAM 转到
   tile 内反量化与占用率。
2. **fresh prefill 不享受 INT8 回读收益**：该裁决优先保证质量，也意味着 INT8 KV
   无法降低 prompt 的瞬时 prefill 计算量。
3. **page 粒度较粗**：256 token 对论文 16-token 单元粗 16 倍，信息选择精度受限。
4. **驱逐不能降低 prefill 峰值**：收口发生在首 token 后，8K 输入 OOM 不会被驱逐救回。
5. **配置组合受限**：正式 W8A8 与 page eviction 当前均为 TP=1；驱逐与投机解码互斥。
6. **维护面较宽**：补充能力共享 `Config`、scheduler 和 model runner，改动核心状态机时
   必须跑跨支线回归。

## 备选方案

| 方案 | 结论 | 原因 |
| --- | --- | --- |
| 只做 W8A8，不量化 KV | 不采用 | 权重预算释放后，长上下文仍由 KV 容量与带宽主导 |
| INT8 KV 独立反量化后调用 FP16 attention | 仅作乙档基线 | 物化完整临时张量，增加两遍显存往返 |
| fresh prefill 也强制回读 INT8 KV | 不采用 | 新 K/V 已在寄存器/原精度张量中，回读会增加量化误差与访存 |
| 为 prefix cache 重写独立缓存系统 | 不采用 | nano-vLLM 已有正确的哈希/引用计数机制，只需适配元数据生命周期 |
| token 级逻辑裁剪 | 不采用 | 不归还物理页，不能提升固定显存池并发 |
| 位置驱逐（sliding/sink-recent） | 保留为对照 | 实现简单，但 2048 预算 needle 恢复率低于 score 策略 |
| 删除所有补充能力以缩小仓库 | 不采用 | 用户要求保留；它们有独立价值和测试，只需在叙事中降级 |

## 测试计划

### 验证矩阵

| 层级 | 证明什么 | 代表性方法 | 通过标准 |
| --- | --- | --- | --- |
| Artifact/load | 量化格式与权重血缘正确 | config/tensor/header/shape/TP 失败注入 | 所有非法产物 fail-fast；合法产物严格加载一次 |
| Kernel correctness | 量化、写入、decode、prefill、score 正确 | PyTorch oracle、bit exact、atol/rtol、CUDA graph replay | 达到各测试固定门限，无非法 dtype/layout |
| Cache lifecycle | prefix、共享、回收、驱逐状态机正确 | ref count、free list、retained length、slot mapping 单测 | 不双重释放、不陈旧命中、不越界 |
| Engine integration | 三项优化进入真实推理路径 | prefix cold/hot、固定预算页数、PD/API/混合批回归 | 输出/页数/状态满足契约 |
| Performance | 收益来自融合与物理页回收 | 甲/乙/丙 kernel、TTFT/TPOT、固定池并发 | 报告绝对值、相对值及完整环境 |
| Quality | 误差与驱逐损失在已声明范围内 | PPL、sampled GSM8K、passkey/needle | 不越过 feature spec 门禁，不跨样本外推 |

### 仓库回归测试

当前仓库有 69 个 `test_*.py` 文件，pytest 收集 707 项。2026-07-26 在真实 GPU 环境执行：

```bash
TORCH_COMPILE_DISABLE=1 .venv/bin/python -m pytest tests -q
# 706 passed, 1 skipped, 20 warnings in 93.22s
```

唯一 skip 为环境条件用例；无 failure、无 error。另执行：

```bash
.venv/bin/python -m compileall -q myvllm benchmarks scripts
.venv/bin/python -m pytest --collect-only -q
git diff --check
```

性能与质量必须使用各 `results/*.md` 的复现命令。没有真实运行不得新增或修改数值。

## 基础设施与运行环境

| 资源 | 用途 | 必需性 |
| --- | --- | --- |
| NVIDIA GPU，正式口径为 RTX 4070 SUPER 12 GB | CUDA/Triton kernel、容量与端到端性能 | 正式结果必需 |
| 本地 Qwen3-4B 与 W8A8 artifact | 三项核心优化组合验收 | 正式路径必需 |
| Qwen3-0.6B | PD 补充能力的低成本一致性回归 | 补充测试 |
| PyTorch、Triton、Transformers、compressed-tensors/llm-compressor | 运行、kernel 与 artifact 生成/读取 | 依赖 |
| 固定 benchmark config、run manifest、results 文档 | 环境指纹、命令和结果审计 | 正式结论必需 |

项目不需要服务集群、外部数据库或在线控制面。单卡、本地 checkpoint 即可完成
correctness 与主要性能复现；数据集首次获取可能需要网络，正式运行应记录指纹。

## 升级与迁移策略

### 交付状态

| 核心优化 | 实现 | correctness | 端到端证据 | 状态 |
| --- | --- | --- | --- | --- |
| W8A8 + INT8 KV 与 kernel | 完成 | 完成 | B0/B1/B3 完整；B2 部分 | 已实现 |
| prefix cache 适配 | 完成 | 完成 | 12 格冷/热 TTFT | 已实现 |
| page 级 KV 驱逐 | T1–T4 完成 | 完成 | budget=2048 完成 | 已实现；扩展矩阵待补 |

本轮是向后兼容的 opt-in 增量：默认 FP 权重、FP16 KV、无驱逐的行为不变。升级顺序为：

1. 先生成并 inspect W8A8 artifact；
2. 单独启用 `quantization="w8a8"` 验证权重/激活；
3. 增加 `kvcache_dtype="int8"`，完成 decode 与 prefix/chunked 回读；
4. 最后配置 `kv_eviction_budget_tokens`，按预算验证页数和质量。

### 回滚策略

- W8A8：切回 FP checkpoint / `quantization=None`；
- INT8 KV：切回 `kvcache_dtype="fp16"`；
- producer fusion：显式关闭 `w8a8_producer_fusion`，保留同一 INT8 权重路径；
- page eviction：`kv_eviction_budget_tokens=None`；
- 所有对照均使用独立配置，不覆盖原 checkpoint、artifact 或结果文件。

没有持久化 KV 格式迁移：cache 只在进程生命周期内存在，配置变化后重启并重建即可。

## 项目讲解方式

推荐按“一个资源问题、三项优化、三层证据”讲解：

1. **资源问题**：12 GB 卡上权重与 KV 同时争抢显存；
2. **三项优化**：组合量化与 kernel → prefix cache 适配 → 真实物理页驱逐；
3. **三层证据**：
   - kernel：独立 oracle 与甲/乙/丙三档；
   - engine：容量、TTFT、TPOT、吞吐与物理页数；
   - quality：GSM8K、passkey/needle，并明确样本与预算边界。

对外表述时必须区分：

- 本项目新增：W8A8/INT8 KV 路径、融合 kernel、qparams 生命周期适配、score 旁挂与整页驱逐；
- nano-vLLM 原有：prefix hash、ref count、free list、continuous batching；
- 补充能力：PD/API/投机/W4A16/mixed-batch，不并入三项核心成果。

## 待解决问题

1. B2（BF16 权重 + INT8 KV）仍缺端到端吞吐与 GSM8K 两格；
2. page eviction 的 `{4096, 8192}` 两档预算未测；
3. 需要更难的多针检索或 LongBench 子集验证 per-token K 量化和粗粒度驱逐；
4. fused INT8 attention 的 occupancy/反量化算术仍有优化空间；
5. TP>1 的 W8A8 与驱逐分数跨卡聚合未实现；
6. page eviction 与 speculative decoding 的安全组合需要解决被拒 draft 的分数污染。

## 结果文件映射

旧结果文件沿用实施阶段命名，不改名以保持链接稳定：

| 旧阶段结果 | 在三项核心优化中的位置 |
| --- | --- |
| `results/stage1-baseline.md` | 优化 A：W8A8 × INT8 KV 组合基线 |
| `results/stage2-fused-attention.md` | 优化 A：INT8 KV 融合 kernel |
| `results/stage3-prefix-reuse.md` | 优化 B：prefix cache 适配 |
| `results/stage4-paged-eviction.md` | 优化 C：page 级 KV cache 驱逐 |
