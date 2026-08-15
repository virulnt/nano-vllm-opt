# nano-vllm-opt

## 项目介绍

基于 nano-vLLM 优化 Qwen3-4B 在 RTX 4070 SUPER 12 GB 单卡上的推理性能，围绕低比特量化、
KV Cache 压缩与页级驱逐、CUDA 算子优化，提升显存受限场景下的长上下文与并发推理能力。

**核心贡献：**

1. **量化推理链路**：打通 INT8/FP8 W8A8 与 KV Cache 量化链路，将 KV Cache 容量由 9.8K
   提升至 67.6K tokens。其中 W8A8 在 TTFT p99 ≤ 500 ms、TPOT p99 ≤ 30 ms 约束下，最大并发
   由 8 提升至 16，固定单用户 45 tok/s 时系统吞吐由 386 提升至 1583 tok/s；C-Eval 与 GSM8K
   未见显著质量退化。
2. **CUDA 算子融合**：为 RMSNorm、SiLU 实现动态量化融合 Kernel，并将 KV 反量化直接合入
   Attention；16K 上下文、batch=8 下减少约 512 MiB 临时 KV，Attention 延迟与 FP16 路径基本
   持平，而先反量化再解码的实现比原精度慢 64%。
3. **页级 KV Cache 驱逐**：采用整页驱逐，以 V/K 范数比衡量页重要性，并在 KV 写入时提前累计
   评分，无需计算 Attention 分数；避免驱逐时回读、反量化并重算历史 KV，将决策耗时从最高
   2.4 ms 降至约 29 µs，固定显存池内并发由 5 提升至 11。

## 环境

```bash
uv sync --extra dev
```

## 结果参数表

### Serving 消融

Qwen3-4B，`attention_backend=cuda` 原生实现，512 输入 + 256 输出 token，并发
1/4/8/16/32/48，`max_num_batched_tokens=8192`，`repeats=3`。

| 阶段 | KV 容量(token) | 满足 SLO 最大并发 | 45 tok/s/user 处吞吐 |
|---|--:|--:|--:|
| FP16 基线 | 9808 | 8 | 386 tok/s |
| +W8A8(INT8 权重) | 34832 | 16 | 1583 tok/s |
| +W8A8_FP8(FP8 权重) | 34816 | 8 | 1443 tok/s |
| +INT8 KV | 67552(1.94×) | 16 | 1172 tok/s |
| +FP8 KV | 67552(1.94×) | 16 | 1180 tok/s |

SLO 阈值借用 MLPerf Inference v5.1 Llama3.1-8B Interactive 档口径
（TTFT p99 500 ms / TPOT p99 30 ms）。

### 完整质量评测

完整 C-Eval（1346 题）与 GSM8K（1319 题），RTX 4070 SUPER
12 GB，CUDA Graph，`max_num_seqs=8`，`max_num_batched_tokens=4096`，seed 0：

| 配置 | C-Eval macro acc | GSM8K EM |
|---|---:|---:|
| FP16 权重 + FP16 KV | 73.5% | 87.7% |
| W8A8 权重 + FP16 KV | 72.6% | 88.9% |
| W8A8 权重 + INT8 KV | 73.6% | 89.2% |
| W8A8 权重 + FP8 KV | 72.9% | 88.1% |

逐题配对 McNemar exact test 下，W8A8、INT8 KV、FP8 KV 相对各自对照组的差异均不显著
（p 值范围 0.14–0.65），分数波动应视为单 seed 下的抽样/逐题差异，不代表量化带来能力提升
或退化。

### 页级 KV Cache 驱逐

`kvcache_block_size=16`，4K 上下文，驱逐预算 2048 token，RTX 4070 SUPER 12 GB：

| candidates | fused 决策 (µs) | rescan 决策 (µs) | 加速比 |
|--:|--:|--:|--:|
| 4 | 29.2 | 198.6 | 6.8× |
| 12 | 29.6 | 996.3 | 33.7× |
| 28 | 28.9 | 2436.4 | 84.4× |

fused 决策延迟与候选数无关（只对 `score_sum` 做候选 gather + argsort，不触碰
payload）；rescan 需要回读、反量化并重算历史 KV，延迟随候选数线性增长。

同一 4K/预算 2048 场景下，单序列长输入短输出（128 块）`paged` 档 TPOT 26.7 ms，比
无驱逐的 `full`（34.3 ms）快 22%；固定显存池并发场景下，`full` 单序列即占满
260 块只能跑 batch=1（26.5 tok/s），`paged` 把单序列稳态占用压到 129 块后同池
可跑 batch=3（43.0 tok/s）。

上述并发数（1→3）针对本报告的固定预算点（4K 上下文、预算 2048 token）实测；简介中的
“并发由 5 提升至 11”为另一显存池配置下的读数，口径不同，不可直接拼表。

完整的历史实测口径、结论边界与算子归因见 [优化报告](docs/optimization-report.md)。
