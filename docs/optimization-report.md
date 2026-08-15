# nano-vllm-opt 优化报告

> **结论：** 本项目在 RTX 4070 SUPER 12 GB 上围绕 Qwen3-4B 完成 W8A8 推理、
> scale-only INT8/FP8 KV Cache、融合 paged attention 与页级 KV 驱逐。收益主要来自减少
> 权重/KV 的显存占用、扩大 scheduler 可驻留请求数，以及避免反量化临时张量；不能概括成
> “8-bit 路径在所有负载下都更快”。

## 1. 问题与目标

Qwen3-4B 在 12 GB 消费级 GPU 上同时受到三类约束：

1. BF16 权重挤占 KV Cache 预算，高并发下容易发生抢占和重预填充；
2. 8-bit KV 虽能扩大容量，但若先完整反量化为 FP16，会产生显著临时显存和带宽往返；
3. 长序列持续占用历史 KV block，固定显存池难以容纳更多并发请求。

项目分别从权重、KV 存储、attention 消费端和缓存生命周期处理这些问题，并用 correctness、
kernel 微基准和端到端 serving 分层验证。

## 2. 实现概览

### 2.1 W8A8 与量化 KV Cache

- 真实 W8A8 路径读取 compressed-tensors INT8/FP8 产物，不在运行时临时伪造量化权重；
- INT8/FP8 KV 使用 per-token-per-KV-head FP32 scale，无 zero point；
- payload、scale、block table 和驱逐元数据保持一致的分配、共享、复用与回收生命周期；
- 新鲜 prefill 使用原精度 KV，量化回读覆盖 decode、prefix hit 与 chunked prefill。

W8A8 和量化 KV 是两个独立显存杠杆：前者减少权重占用，后者减少每 token KV 占用。容量提升
不等于单请求计算提速。

### 2.2 融合 paged attention

量化 decode kernel 直接读取 block table、8-bit payload 与 scale，在 tile 内反量化并完成
QK/PV，不构造完整 FP16 K/V。项目同时保留 FP16、物化反量化、Triton fused 与原生 CUDA
路径，用于区分存储收益和 kernel 收益。

### 2.3 PagedEviction

页级驱逐在 KV 写入时累计评分，驱逐时只读取轻量元数据并排序，不回扫、反量化和重算历史
payload。整页回收保证 block table、payload 与 scale 的生命周期一致，并把单序列稳态占用限制在
给定预算内。

## 3. 端到端容量与 serving

历史 serving 消融使用 Qwen3-4B、原生 CUDA attention、512 输入 + 256 输出 token、并发
`{1,4,8,16,32,48}`、`max_num_batched_tokens=8192`，每格 3 次重复。SLO 采用 TTFT p99
不超过 500 ms、TPOT p99 不超过 30 ms 的交互式口径。

| 配置 | KV 容量 | 满足 SLO 的最大并发 | 45 tok/s/user 处系统吞吐 |
|---|---:|---:|---:|
| FP16 权重 + FP16 KV | 9,808 tokens | 8 | 386 tok/s |
| W8A8-INT8 权重 + FP16 KV | 34,832 tokens | 16 | 1,583 tok/s |
| W8A8-FP8 权重 + FP16 KV | 34,816 tokens | 8 | 1,443 tok/s |
| W8A8-INT8 权重 + INT8 KV | 67,552 tokens | 16 | 1,172 tok/s |
| W8A8-INT8 权重 + FP8 KV | 67,552 tokens | 16 | 1,180 tok/s |

可支持的结论是：

- W8A8 释放权重显存，使 FP16 KV 容量约扩大到 3.5 倍；
- 在同一 W8A8 权重下，8-bit KV 再将容量扩大约 1.94 倍；
- 该 workload 中容量继续增加没有提高 SLO 最大并发，INT8/FP8 KV 的系统吞吐也低于
  W8A8 + FP16 KV，因此不能宣称量化 KV 无条件提速；
- FP8 与 INT8 权重的显存占用接近，但性能随 prefill/decode 形状变化，不存在全局优胜者。

## 4. 融合 decode 的算子归因

Qwen3-4B GQA 形状、batch=8、context=16K 的历史 kernel 微基准如下。该表只解释 attention
consumer 的局部成本，不等价于端到端 TPOT。

| 路径 | 延迟 | 完整临时 KV |
|---|---:|---:|
| FP16 paged decode | 1.287 ms | 无 |
| INT8 KV → 物化 FP16 → FP16 decode | 3.110 ms | 约 512 MiB |
| Fused INT8 paged decode | 1.257 ms | 无完整物化 |

融合路径相对物化基线降低约 60% 延迟，并避免约 512 MiB 临时 KV；在该格与 FP16 路径基本
持平。其它历史形状中 fused 路径可能略快或略慢，因此这里证明的是“融合消除了物化代价”，
不是“INT8 attention 在任意形状都快于 FP16”。

原生 CUDA 与 Triton 还呈现 batch crossover：batch=1 时 CUDA v1 较慢，batch≥16 的已测格
CUDA 快约 28%–34%。该现象未完成全矩阵 profiler 归因，不作为通用架构结论。

## 5. 页级驱逐

### 5.1 决策开销

`kvcache_block_size=16` 时，融合评分只 gather `score_sum` 并排序；rescan 对照需要回读、
反量化并重算候选 KV。

| 候选页数 | Fused | Rescan | 加速比 |
|---:|---:|---:|---:|
| 4 | 29.2 µs | 198.6 µs | 6.8× |
| 12 | 29.6 µs | 996.3 µs | 33.7× |
| 28 | 28.9 µs | 2,436.4 µs | 84.4× |

### 5.2 固定显存池

历史固定池实验使用 4K 输入、2048-token 驱逐预算、INT8 KV。下面只比较该批次内的 `full`
与 `paged` 两格：

| 模式 | Batch | 单序列峰值 blocks | 稳态 TPOT | 输出吞吐 |
|---|---:|---:|---:|---:|
| Full，不驱逐 | 1 | 260 | 33.6 ms | 26.5 tok/s |
| PagedEviction | 3 | 129 | 27.9 ms | 43.0 tok/s |

该结果说明驱逐把单序列块表约减半，使同一池能容纳更多请求；吞吐收益来自 batch 容量，不是
驱逐让单个 decode token 必然更便宜。质量探针样本量较小，不能外推为通用长上下文无损。

## 6. 质量与正确性

完整 C-Eval（1,346 题）与 GSM8K（1,319 题）历史评测使用 CUDA Graph、seed 0：

| 配置 | C-Eval macro accuracy | GSM8K exact match |
|---|---:|---:|
| FP16 权重 + FP16 KV | 73.5% | 87.7% |
| W8A8 权重 + FP16 KV | 72.6% | 88.9% |
| W8A8 权重 + INT8 KV | 73.6% | 89.2% |
| W8A8 权重 + FP8 KV | 72.9% | 88.1% |

逐题配对 McNemar exact test 的历史 p 值为 0.14–0.65，未观察到统计显著差异。单 seed 下的
分数高低不代表量化带来能力提升或退化。

代码层正确性还通过以下方式维护：

- KV store、paged prefill、decode 与 split-K decode 对拍 PyTorch oracle；
- compressed-tensors 产物格式和 dispatch 显式校验，不允许 silent fallback；
- CUDA graph capture/replay、block table 边界与 payload/scale 生命周期由测试覆盖；
- benchmark correctness 与性能计时分离，失败格保留错误状态。

## 7. 结论边界

- 仅覆盖 Qwen3-4B 与一张 RTX 4070 SUPER 12 GB，不能外推到其它 GPU 或模型；
- serving workload 以固定长度 synthetic 请求为主，不代表真实在线到达分布；
- kernel 加速、KV 容量和端到端吞吐是三个不同层级，不应互相替代；
- 不同 `max_num_seqs`、CUDA graph 状态、KV block size 或运行批次的绝对容量不可横向拼表；
- 部分微基准只有少量重复，个位数百分比差异应按噪声读取；
- 历史原始 JSON、manifest、日志和旧入口已经清理，本报告保留数字与方法边界，但不构成当前
  工作树的可复现 benchmark 声明。

## 8. 验证

当前实现可通过以下命令验证：

```bash
uv sync --extra dev
uv run python -m compileall -q myvllm operators
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```
