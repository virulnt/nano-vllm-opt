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

Qwen3-4B，`attention_backend=cuda` 原生实现，eager，全部对比运行固定
`max_num_batched_tokens=8192`、`max_num_seqs=64`（**不随并发阶梯变化**，否则会连带改变
KV 池大小）。分位数由逐请求样本跨 wave 汇合后统一计算；SLO 上限经二分补测夹到相邻整数。

短请求 512+256，Interactive 档（TTFT p99 ≤ 500 ms / TPOT p99 ≤ 30 ms）：

| 阶段 | KV 容量(token) | SLO 并发上限 | 最低失败并发 | 上限处瓶颈 | 上限处 KV 利用率 | 上限处输出吞吐 |
|---|--:|--:|--:|---|--:|--:|
| FP16 基线 | 11056 | 8 | 9 | `unsaturated` | 55.6% | 360.1 tok/s |
| +W8A8(INT8 权重) | 36064(3.26×) | 21 | 22 | `token_budget_bound` | 44.7% | 1163.7 tok/s |
| +INT8 KV | 69952(1.94×) | 21 | 22 | `token_budget_bound` | 23.1% | **1347.7 tok/s** |

长请求 4096+256，Server 档（2000 ms / 100 ms）：

| 阶段 | KV 容量(token) | SLO 并发上限 | 最低失败并发 | 上限处输出吞吐 | 最大抢占 | 最大重算 prefill token |
|---|--:|--:|--:|--:|--:|--:|
| FP16 基线 | 13008 | 3 | 4 | 86.0 tok/s | 4 | 17265 |
| +W8A8(INT8 权重) | 37888 | 7 | 8 | 232.6 tok/s | 1 | 4201 |
| +INT8 KV | 73504 | 7 | 8 | **293.5 tok/s** | 0 | 0 |

两条 workload 的 SLO 上限都与上一轮逐格相同（8/21/21 与 3/7/7），**变的是同并发下的吞吐**：
INT8 KV 短请求上限处 1061.1 → 1347.7 tok/s、长请求 170.8 → 293.5 tok/s，两条都反超了
W8A8 + FP16 KV。抢占与重算列的绝对值随并发阶梯上界变化（本轮长请求扫到 12，上一轮扫到
更高），跨轮比较只看同一阶梯内的相对关系。

开环 goodput（512+256，泊松到达，逐请求 TTFT ≤ 500 ms 且平均 ITL ≤ 30 ms，达成率 ≥ 99%）：

| 阶段 | Goodput | 首个失败到达率 | 该点抢占 | 该点判定 |
|---|---|---|--:|---|
| FP16 基线 | 1..<2 req/s | 2 req/s（96.9%） | 6 | `kv_bound` |
| +W8A8(INT8 权重) | 6..<8 req/s | 8 req/s（96.1%） | 5 | `kv_bound` |
| +INT8 KV | **10..<11 req/s** | 11 req/s（88.3%） | 0 | `unsaturated` |

W8A8 在三套压测下都成立（闭环上限 8→21、3→7；开环 goodput 至少 3×）。8-bit KV 的收益只在
开环下兑现：它把 goodput 从 6..<8 抬到 10..<11 req/s，靠的是在 8 req/s 那格把 W8A8 的 5 次
抢占消到 0（TTFT p99 760.4 → 103.0 ms），并把完成速率上限从约 6.4 抬到约 7.8 req/s；闭环两条
workload 的上限都只与 W8A8 持平，因为那里的约束是单步 token 预算与预填充延迟，不是 KV 容量。

同一次运行里 INT8 KV 的 ITL 在每个到达率上都低于 W8A8 + FP16 KV（8 req/s 时 18.9 对
25.1 ms，1–6 req/s 两条线均零抢占）。闭环两条 workload 同向：短请求 c=21 稳态 TPOT 13.7 对
16.2 ms、长请求 c=7 是 16.5 对 23.0 ms。**8-bit KV 已不再是"用解码变慢换容量"。**

上面的 8-bit KV 数字建立在五轮 kernel 修复之上：最初混批步里的 decode 行被派发进量化 paged
prefill kernel，它当时每个 CTA 把整条 QK 点积重算 128 遍，修复前 8-bit KV 在三套压测里都是
净损（闭环 21→16、7→4，开环 6..<8→1..<2）；其后是 payload 载入、split 路由、token 组映射与
页尾谓词四轮。定位、修法与仍未做的部分见
[`docs/optimization-report.md`](docs/optimization-report.md) §4.1–§4.5。开环与闭环三张表
均按 §4.5 之后的代码重测。阈值口径借用 MLPerf Inference v5.1 Llama3.1-8B，不是合规声明；
两档的选择理由与完整遥测见同一文档 §3。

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
