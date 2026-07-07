# nano-vllm-opt

## 项目介绍

项目描述：基于 nano-vLLM 优化 Qwen3-4B 在 RTX 4070 SUPER 12 GB 单卡上的推理性能，围绕低比特量化、KV Cache 压缩与页级驱逐、CUDA 算子融合，提升显存受限场景下的长上下文与并发推理能力。

核心贡献：

1. 量化推理链路：打通 INT8/FP8 W8A8 与 per-token-per-KV-head 8-bit KV Cache；开环请求压测中，以 99% 请求满足 TTFT≤500 ms、平均 TPOT≤30 ms 为服务目标，最高稳定到达率由 FP16 基线的 1 req/s 提升至 INT8 W8A8 的 6 req/s，叠加 INT8 KV 后达到 10 req/s；固定 WikiText-2 raw PPL 作为日常量化质量观测门禁，C-Eval/GSM8K 保留为按需 task validation。
2. CUDA 算子融合：为 RMSNorm、SiLU 实现 per-token 动态量化融合算子，避免中间激活写回与回读；并将 KV 反量化融合进 Attention 计算路径，相比先反量化再计算的两阶段路径延迟由 3.11 ms 降至 1.26 ms，同时在 16K 上下文、batch=8 下避免物化约 512 MiB FP16 KV 中间张量。
3. 三级 KV 风险驱逐：以真实 KV pool utilization 和近期 preemption 作为 CRITICAL 门槛；仅在严重压力下按 V/K page-mean score 回收一个独占页，避免把有损 reclaim 当成常规压缩。当前 8K 单波实验未达到默认门槛，尚无可宣称吞吐或长上下文质量收益。

## 环境

```bash
uv sync --extra dev
```

## 实测结果

### Serving 消融

统一配置：Qwen3-4B、CUDA attention、eager、`max_num_batched_tokens=8192`、
`max_num_seqs=64`；逐请求分位数跨 wave 汇合，SLO 上限补测至相邻整数。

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

INT8 KV 未继续提高闭环 SLO 上限（受 token 预算和 prefill 限制），但上限处输出吞吐分别提升至
1347.7 和 293.5 tok/s，并在长请求中消除抢占与重算。

开环 SLO sustainable offered-rate（DistServe / MLPerf server 的 goodput 定义；512+256、泊松到达、
逐请求 TTFT ≤ 500 ms、平均 TPOT ≤ 30 ms、达成率 ≥ 99%）：

| 阶段 | Sustainable offered-rate 区间 | 首个失败到达率 | 该点抢占 | 该点判定 |
|---|---|---|--:|---|
| FP16 基线 | 1..<2 req/s | 2 req/s（96.9%） | 4 | `kv_bound` |
| +W8A8(INT8 权重) | 6..<8 req/s | 8 req/s（93.0%） | 4 | `kv_bound` |
| +INT8 KV | **11..<12 req/s** | 12 req/s（91.4%） | 0 | `unsaturated` |

W8A8 将闭环上限从 8/3 提升至 21/7，开环 sustainable offered-rate 至少提升 3×；INT8 KV 进一步
提升至 11..<12 req/s，并在 8 req/s 消除抢占。其 TPOT 在所有已测到达率上均低于 FP16 KV 路径。
完整瓶颈分析与 kernel 修复过程见[优化报告](docs/optimization-report.md) §3–§4。

### ARC 前缀缓存替换

目标负载为显存受限、共享长前缀且热点随窗口迁移的离线推理。请求内容来自 QuALITY v1.0.1，
访问顺序使用合成的窗口化热度迁移分布；它不是生产请求 trace。共 3,072 条请求（6 个窗口，
每窗口 512 条），batch=1、输出 1 token，Qwen3-4B W8A8 + INT8 KV、CUDA Graph、无 PagedEviction
与 speculative decoding。实际 KV 池为 4,147–4,148 块，工作集 133,769 块，等效压力
32.25–32.26×。

为控制执行顺序影响，分别运行 LRU→ARC 与 ARC→LRU。下表给出两轮实测值的范围；百分比降幅
均为每轮内部 ARC 相对 LRU 的配对结果，不是跨轮绝对值直接相除。

| 策略 | reuse capture ↑ | prefill tok/req ↓ | mean TTFT ↓ | p50 TTFT ↓ |
|---|---:|---:|---:|---:|
| LRU | 33.84%–33.85% | 4119.5–4119.8 | 313.55–313.63 ms | 307.77–308.49 ms |
| ARC | 37.67%–37.70% | 3920.8–3922.2 | 301.34–302.51 ms | 243.95–246.01 ms |
| ARC vs LRU | **+3.83–3.85 pp** | **−4.79%–−4.82%** | **−3.55%–−3.90%** | **−20.25%–−20.74%** |

两轮均为零抢占、prefill accounting residual 为 0，且同轮策略共享 token fingerprint 与物理
KV 容量。结果支持在该目标负载中默认使用 ARC；它不构成 ARC 对所有访问模式都优于 LRU 的保证。

复现命令：

```bash
uv run python tests/benchmarks/run_paper_experiments.py --workload quality --windows 6 --policies lru,arc --batch-size 1 --output-tokens 1 --tag stable_ab
uv run python tests/benchmarks/run_paper_experiments.py --workload quality --windows 6 --policies arc,lru --batch-size 1 --output-tokens 1 --tag stable_ba
```

### 日常 PPL 质量门禁

固定 WikiText-2 raw test（299,078 tokenizer tokens）的 teacher-forced、cache-aware PPL 是日常
量化质量观测入口。协议使用 `context_length=2048`、`stride=512`、`cache_chunk_size=256`、eager，
不加 BOS/chat template、不生成文本；所有 PPL 以全局 token-weighted NLL 聚合。RTX 4070 SUPER
12 GB 的完整四配置结果如下，`Δmean NLL` 只与表中指定 reference 配对：

| 配置 | mean NLL | PPL | reference | Δmean NLL |
|---|---:|---:|---|---:|
| FP16 权重 + FP16 KV | 2.428460 | 11.341404 | — | — |
| W8A8 权重 + FP16 KV | 2.423051 | 11.280226 | FP16 + FP16 KV | −0.005409 |
| W8A8 权重 + INT8 KV | 2.424764 | 11.299559 | W8A8 + FP16 KV | +0.001712 |
| W8A8 权重 + FP8 KV | 2.425828 | 11.311589 | W8A8 + FP16 KV | +0.002776 |

FP16 重跑的 `Δmean NLL=0.000000`。64K-token regression profile 保留了三种 W8A8 KV 配置的
排序（FP16 KV < INT8 KV < FP8 KV）；16K profile 未保留该排序，不能用于日常回归。当前仅报告
指标，不设阻断阈值。原始 JSON 与 manifest 位于本地 ignored 的 `data/ppl/`。

复现一格：

```bash
uv run python tests/benchmarks/ppl_eval.py \
  --model "$HOME/huggingface/w8a8-community/llmc-a0.8" \
  --quantization w8a8 \
  --kvcache-dtype int8_per_token_head \
  --mode cache_aware \
  --context-length 2048 --stride 512 --cache-chunk-size 256 \
  --reference-json data/ppl/w8a8-fp16-cache-aware-full.json \
  --json data/ppl/w8a8-int8-cache-aware-full.json
```

PPL 评价 next-token distribution，不能换算为 task accuracy，也不是 active eviction 质量证据；
后者仍由 `tests/benchmarks/eviction_retention.py` 的 scheduler-driven retention workload 验证。

### 按需 task validation（历史）

完整 C-Eval（1,346 题）与 GSM8K（1,319 题）的历史 CUDA Graph、seed 0 结果保留用于按需 task
validation，而不再是日常量化门禁：

| 配置 | C-Eval macro acc | GSM8K EM |
|---|---:|---:|
| FP16 权重 + FP16 KV | 73.5% | 87.7% |
| W8A8 权重 + FP16 KV | 72.6% | 88.9% |
| W8A8 权重 + INT8 KV | 73.6% | 89.2% |
| W8A8 权重 + FP8 KV | 72.9% | 88.1% |

逐题配对 McNemar exact test 的差异均不显著（p=0.14–0.65）；单 seed 分数不代表量化带来
能力提升或退化。

### 三级 KV 风险驱逐

生产路径把有损 reclaim 限制为最后一级：Level 1 是无损的 prefix-cache replacement；Level 2 在
KV allocation failure 时 preempt 并记录重算代价；仅当 KV pool utilization 达到 95%，且最近 32 个
scheduler step 内已有至少 2 次 preemption 时，Level 3 才进入 CRITICAL，按全局最低 V/K page-mean
score 回收一个 closed、非 recent、retention floor 以上且独占的页。利用率降至 90% 后退出
CRITICAL。未达门槛时不会执行有损 reclaim。

本次 8K 主实验（8192+256、Qwen3-4B W8A8 + INT8 KV）没有形成可报告的 Level 3 收益：90% pool
时 KV utilization 约 95.8% 但没有 preemption；87% pool 时达到 100% 但只有 1 次 preemption，均不
满足默认门槛。Baseline/Critical 吞吐分别为 158.16/157.54 tok/s，不能宣称性能收益。

一次 8K request 的 preemption 会释放约 512 页，足以解除该单波 workload 的压力。要验证真实的
Level 3 收益，需要持续到达/open-loop 压力或更长 decode；本轮也没有形成可报告的 long-context
quality-loss 样本。旧的固定预算驱逐、Oldest 对照与“并发 29 / +56%”结果属于已移除实现，不能用于
描述当前生产行为。

完整的实测口径、结论边界与算子归因见 [优化报告](docs/optimization-report.md)。
