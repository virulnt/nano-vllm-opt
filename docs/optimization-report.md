# nano-vllm-opt 优化报告

> **结论：** 本项目在 RTX 4070 SUPER 12 GB 上围绕 Qwen3-4B 完成 W8A8 推理、
> scale-only INT8/FP8 KV Cache、融合 paged attention 与页级 KV 驱逐。W8A8 在实测的两条
> workload 上都是净赢（SLO 并发上限 8→21 与 3→7，开环 sustainable offered-rate 至少 3×）；8-bit KV 的**并发
> 上限**收益只在开环压测下兑现（sustainable offered-rate 6..<8 → 11..<12 req/s，靠消掉 W8A8 在阵发下的抢占），
> 闭环两条 workload 的 SLO 上限只与 W8A8 持平——那里的约束是单步 token 预算和预填充延迟，
> 不是 KV 容量；但闭环的**吞吐**是动的，同一上限并发下 INT8 KV 反超 W8A8（短 1,347.7 对
> 1,163.7、长 293.5 对 232.6 tok/s）。**同一份代码在不同压测方式、不同指标上给出不同结论，
> 这本身就是结果的一部分。** 不能把容量倍数直接当作 serving 收益，也不能只报一个指标。
> 这些数字都建立在 §4.1–§4.5 的 kernel 修复之上：§4.1 修复前 8-bit KV 在三套压测里都是净损。
> Prefix Cache 侧（§6）这一轮做的是**按论文作者的公开实现重新移植 ARC**，并用逐事件对拍
> 证明等价（5 个 seed × 500 步逐字段相同）。移植改变了结论：CPU 全矩阵 600 次重放里，
> 移植前的 5 个退化格只剩 1 个（session/2×），主场 `explicit_scan`/2× 从 +38.6 增强到
> +46.4 个百分点。为把「模拟器修复」与「算法移植」分开，另跑了一组对照——模拟器效应中位数
> 0.00%、最大 0.75%，**一格判词都没改变**，变化全部来自算法。
> 论文条件的复现只完成一套 workload：QuALITY 原规模 3,072 条、压力 32.25–32.26×；AB/BA
> 两轮中，`lru → arc` 捕获率 +3.83–3.85 个百分点、实测 prefill −4.79%–−4.82%、mean TTFT
> −3.55%–−3.90%、p50 TTFT −20.25%–−20.74%，方向一致。
> **两条旧结论被自己的数据推翻**：「低压退化是分区规则本身、不是实现偏差」不成立（缺 active
> 记账所致），「要有排队可缩短才看得到 TTFT 收益」也不成立（batch=1 无排队下 p50 仍随 prefill
> 下降）。修复前产物里 mean TTFT 被离群请求支配的现象在当前工作树重测中未复现；旧现象的
> 成因仍未确认，不再用作当前性能结论。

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

### 2.3 三级 KV 风险驱逐

KV 写入时累计 V/K page score；仅在 CRITICAL 下的 allocation failure，scheduler 才读取这些元数据，
从符合 closure、recent window、retention floor 和独占引用约束的页中回收一个。整页回收保持 block
table、payload 与 scale 的生命周期一致。它不是每序列固定预算或常规压缩机制；当前质量与性能证据
边界见 §5.2–§5.3。

## 3. 端到端容量与 serving

### 3.1 测量口径

Qwen3-4B、原生 CUDA attention、eager、`kvcache_block_size=16`、每格 2–3 次重复。所有对比
运行固定 `max_num_batched_tokens=8192`、`max_num_seqs=64`、`gpu_memory_utilization=0.9`，
**这两个旋钮不随并发阶梯变化**：它们同时决定启动 profiling 的批形状，而 KV 池大小由那次
profiling 的 activation 峰值反算，让它们跟着 `--concurrency` 走会在阶梯中途换掉被测系统。
本次运行中同一级各并发格的 KV 容量因此逐字节相同。

延迟分位数由该级该格全部 wave 的逐请求样本汇合后统一计算（样本数 = 并发 × wave 数），不对
wave 级分位数做二次聚合；抢占次数、重算 token、KV 与 token 预算的峰值占用等峰值语义指标
跨 wave 取最大值。SLO 上限用二分补测夹到相邻整数，同时报出最低失败并发，使上限的精度由
系统而非阶梯粗细决定。

两条 workload 各用 MLPerf Inference v5.1 Llama3.1-8B 的一档阈值口径（借阈值，不是合规
声明）：短请求用 Interactive 档（TTFT p99 ≤ 500 ms、TPOT p99 ≤ 30 ms），长请求用 Server 档
（2000 ms / 100 ms）。长请求不用 Interactive 档是因为 4096-token 的单次预填充本身就要
240–520 ms，该档下没有任何配置能通过，测不出配置间差异。

W8A8-FP8 权重与 FP8 KV 两档未在本口径下重测。它们的历史数字来自 `max_num_seqs=48`、
未汇合分位数、未夹紧边界的旧运行，与下面两张表不可并列比较。

### 3.2 短请求（512 输入 + 256 输出，Interactive 档）

| 配置 | KV 容量 | 同负载理论驻留 seq | SLO 并发上限 | 最低失败并发 | 上限处判定 | 上限处 KV 利用率 | 该点输出吞吐 |
|---|---:|---:|---:|---:|---|---:|---:|
| FP16 权重 + FP16 KV | 11,056 | 14 | 8 | 9（511 ms） | `unsaturated` | 55.6% | 360.1 tok/s |
| W8A8-INT8 权重 + FP16 KV | 36,064（3.26×） | 46 | 21 | 22（513 ms） | `token_budget_bound` | 44.7% | 1,163.7 tok/s |
| W8A8-INT8 权重 + INT8 KV | 69,952（1.94×） | 91 | 21 | 22（514 ms） | `token_budget_bound` | 23.1% | **1,347.7 tok/s** |

三行来自 §4.5 之后的同一次运行（阶梯 1,4,8,12,16,20,24 加二分补测，每格 2 次）。前两行逐格
复现了 §4.1 之后那次：FP16 基线上限仍是 8、c=8 输出 360.1 对 359.5 tok/s；W8A8 对照线上限仍是
21、c=21 输出 1,163.7 对 1,161.7 tok/s、TTFT p99 491.4 对 491.7 ms。**三级的 SLO 上限一格未动，
变的是同并发下的吞吐**：INT8 KV 在上限处从 1,061.1 抬到 1,347.7 tok/s（+27%），并反超了
W8A8 + FP16 KV。

三级的上限都由 TTFT 决定，且都不是 KV 容量造成的：

- FP16 基线在上限那格 KV 只用了 57.2%、token 预算 50%、零抢占，两种资源都没打满，上限
  纯粹是预填充算力。
- W8A8 把上限从 8 抬到 21（2.62×），与同并发下的预填充延迟比一致（c=8 时 454.4 ms 对
  173.4 ms，2.62×）。SLO 上限在这条 workload 上就是预填充吞吐的代理量。
- INT8 KV 与 W8A8 同为 21，两者的失败格都是 22。它的容量再涨 1.94 倍但只用掉 23.1%，在
  这条 workload 上仍然用不上——上限被 token 预算和预填充夹住，与 KV 无关。**但解码不再是
  代价**：c=8 输出吞吐 636.4 对 579.6 tok/s、稳态 TPOT 11.9 对 13.2 ms，c=21 是 1,347.7 对
  1,163.7 tok/s、13.7 对 16.2 ms，两个截面上 INT8 KV 都更快。§4.1 之后那次这里还是反的
  （c=8 输出 534.0 对 579.8 tok/s、TPOT 14.4 对 13.2 ms），扭转它的是 §4.2–§4.5。
  §4.1 修复前这一行是上限 16、c=8 输出吞吐 481.3 tok/s、稳态 TPOT 16.0 ms。

FP16 基线的 KV 墙确实存在，但落在 SLO 之外：并发 16 起 KV 占用 98.4%、出现 3 次抢占、
重算 2,112 个 prefill token，TTFT p50 仍是 910 ms 而 p99 已到 7.7 s。这个 p50/p99 劈叉是
汇合分位数才看得见的——按 wave 各算 p99 再取中位数会把它抹平。

### 3.3 长请求（4096 输入 + 256 输出，Server 档）

| 配置 | KV 容量 | 同负载理论驻留 seq | SLO 并发上限 | 最低失败并发 | 上限处判定 | 该点输出吞吐 |
|---|---:|---:|---:|---:|---|---:|
| FP16 权重 + FP16 KV | 13,008 | 2 | 3 | 4（9,153 ms） | `kv_and_token_budget_bound` | 86.0 tok/s |
| W8A8-INT8 权重 + FP16 KV | 37,888 | 8 | 7 | 8（2,143 ms） | `token_budget_bound` | 232.6 tok/s |
| W8A8-INT8 权重 + INT8 KV | 73,504 | 16 | 7 | 8（2,191 ms） | `token_budget_bound` | **293.5 tok/s** |

三行来自 §4.5 之后的同一次运行（阶梯 1,2,3,4,6,7,8,10,12 加二分补测，每格 2 次）。W8A8 对照线
逐格复现：c=7 的 TTFT p99 1,862.4 对 1,865.8 ms、输出吞吐 232.6 对 232.4 tok/s，失败格同为
8（2,143.0 ms）。**上限仍是 3/7/7 一格未动，INT8 KV 在上限处的吞吐从 170.8 抬到
293.5 tok/s（+72%），同样反超了 W8A8。**

| 配置 | 最大同时驻留 seq | 最大抢占次数 | 最大重算 prefill token |
|---|---:|---:|---:|
| FP16 权重 + FP16 KV | 3 | 4 | 17,265 |
| W8A8-INT8 权重 + FP16 KV | 9 | 1 | 4,201 |
| W8A8-INT8 权重 + INT8 KV | 12（等于阶梯上限，未被池子挡住） | 0 | 0 |

抢占与重算 token 是沿阶梯累积的峰值，其绝对值随阶梯上界变化（本轮扫到并发 12，§4.1 之后
那轮扫得更高，故 FP16 行是 4 次/17,265 对 9 次/37,467）；可比的是同一轮内三级之间的关系。

即：INT8 KV 消除了长上下文下的抢占与重预填充（17K → 0 个重算 token），SLO 上限与 W8A8 持平
（都是 7，都被 token 预算和 TTFT 夹住）。容量差别要越过 SLO 上限才看得见：并发 12 时 W8A8 的
KV 池打满（利用率 100%、1 次抢占、4,201 个重算 token），TTFT p99 9.41 s、输出吞吐回落到
206.4 tok/s；同一格 INT8 KV 的 KV 利用率只有 71.0%、零抢占，TTFT p99 3.33 s、输出吞吐
364.5 tok/s（§4.1 之后那轮同格是 252.4 tok/s）。§4.1 修复前这一行是上限 4、c=8 稳态
TPOT 44.7 ms。

### 3.4 为什么闭环定并发下 8-bit KV 等不到主场

一个容易走的弯路是「把上下文再拉长就能测出 KV 收益」。在这台卡上走不通，原因不是规模不够，
而是两个约束同比例缩放。设预填充吞吐 R、TTFT 阈值 T、prompt 长度 L、输出长度 O：

```
C_ttft = T·R / L              TTFT 允许的并发
C_kv   = KV_cap / (L + O)     KV 池允许的并发

C_ttft / C_kv = T·R·(1 + O/L) / KV_cap  ──L≫O──►  T·R / KV_cap
```

**L 被消掉了**：长 prompt 下这个比值与上下文长度无关，把 4K 换成 16K 不会改变谁先撞墙。
代入本次实测的常数（Server 档 T=2 s；R 由 §3.2 的预填充延迟反推：W8A8 约 22–24 K tok/s、
FP16 约 9 K tok/s）：

| 配置 | C_ttft / C_kv | 含义 | 与实测是否一致 |
|---|---:|---|---|
| FP16 权重 + FP16 KV | 1.42 | KV 明确先撞 | 一致：上限 3，该点 KV 100.0%、1 次抢占 |
| W8A8 + FP16 KV | 1.17 | 恰好在交叉点 | 一致：上限 7 时 KV 80.4%，下一格 91.9% |
| W8A8 + INT8 KV | 0.60 | TTFT 领先约 40% 撞墙 | 一致：上限 7 时 KV 仅 41.4% |

这是对实测常数做的算术，不是新的测量；它忽略了单步 token 预算与解码干扰，所以只解释
"谁先撞墙"，不预测上限的具体数值。§4.1–§4.5 的 kernel 修复都没有改变这张表：式中只有预填充
吞吐 R 与 KV 容量，两者都不受 decode 影响。INT8 KV 的预填充延迟与 W8A8 始终同档
（§4.5 之后 c=7 是 1,908.7 对 1,862.4 ms），§4.1 只是让实测上限回到该式预期的位置（4 → 7），
§4.2–§4.5 抬高的是同并发下的吞吐而不是上限，比值仍是 0.60。

结论：**只要每个请求都付全额预填充，闭环定并发下 8-bit KV 拿不到主场**——它的上限与
W8A8 持平而不是更高。开环（§3.5）是例外：泊松阵发会让驻留请求数超过池容量，KV 于是先于
TTFT 饱和，容量优势在那里直接兑现。能在闭环里把两个约束分开的只有四类手段，其中只有
第一类既接近真实 serving 又能在本硬件上复现：

- **前缀复用 / 多轮对话**：共享 system prompt 与历史使预填充被摊薄，`C_ttft` 发散而 `C_kv`
  不变。本报告的 serving 入口刻意关闭了前缀缓存（每轮清哈希元数据）以隔离容量与调度效应，
  因此**没有覆盖这个区间**；
- 放松 TTFT 阈值（T ≥ 4 s 时 KV 才明确先撞）——但那等于自选一个有利的阈值；
- PD 分离，使 decode 侧不承担 TTFT（`myvllm/engine/pd_engine.py` 已实现，未接入本 benchmark）；
- 更高的预填充吞吐/KV 容量比，即更大的 GPU 与模型。

### 3.5 开环 SLO sustainable offered-rate（512+256，Interactive 档，泊松到达）

上面两节是闭环定并发压测，没有"请求速率"这一维。这里用 `tests/benchmarks/bench_goodput.py`
按泊松到达率开环加压：每格提交 160 个请求、按到达顺序裁掉前 32 个爬坡样本，逐请求判定
TTFT ≤ 500 ms 且平均 TPOT ≤ 30 ms。顶层结论写为 SLO sustainable offered-rate：达成率仍不低于
99% 的最高有效到达率及首个失败率组成区间；它采用 DistServe / MLPerf server 所谓 goodput 的定义，
而每个到达率格另报 `request_goodput_req_s` 以便与 vLLM 的速率读数横比。TTFT 的
起点是**计划到达时刻**，因此包含等待 scheduler 迭代边界的入场排队——那是迭代级调度的固有
性质，不是测量误差。

| 配置 | Sustainable offered-rate（达成率 ≥99%） | 通过格请求 goodput | 首个失败到达率的达成率 / 请求 goodput | 该点 TTFT p99 | 该点 TPOT p50 | 该点抢占 | 该点判定 |
|---|---|---:|---:|---:|---:|---:|---|
| FP16 权重 + FP16 KV | **1..<2 req/s** | 0.91 req/s | 2 req/s → 96.9% / 1.70 req/s | 811.6 ms | 24.0 ms | 4 | `kv_bound` |
| W8A8-INT8 权重 + FP16 KV | **6..<8 req/s** | 4.81 req/s | 8 req/s → 93.0% / 5.35 req/s | 907.6 ms | 25.4 ms | 4 | `kv_bound` |
| W8A8-INT8 权重 + INT8 KV | **11..<12 req/s** | 7.70 req/s | 12 req/s → 91.4% / 7.22 req/s | 713.0 ms | 22.8 ms | 0 | `unsaturated` |

三行全部来自当前工作树的同一次正式运行（阶梯 1,2,3,4,6,8,9,10,11,12 req/s；每格 160 请求、
裁掉前 32 个）。`请求 goodput` 的分母是首个稳态请求计划到达至最后一个稳态请求完成的窗口，
故它是该有限窗口内 SLO 达标请求的实际完成速率，不能与 offered rate 或整段输出吞吐互换。

完成速率的封顶随之抬高：FP16 基线约 2.26 req/s，W8A8 + FP16 KV 约 6.36 req/s，
W8A8 + INT8 KV 约 8.14 req/s。INT8 KV 的 12 req/s 首次不达 SLO，但仍是零抢占、
`unsaturated`；TTFT p99 为 713.0 ms，因此失败是排队尾延迟，**不是 KV**。

开环揭示了两件闭环看不到的事：

**一、FP16 基线在开环下是真正的 KV-bound。** 闭环里它的 SLO 上限那格判定为 `unsaturated`
（§3.2），因为整波请求在 t=0 一次提交、KV 占用只到 57%。开环下泊松到达的阵发让驻留请求数
超过池容量：2 req/s 即出现 4 次抢占，3 req/s 有 52 次抢占、TTFT p99 涨到 10.5 s、完成速率
封顶 2.26 req/s。**同一套权重与 KV 配置，压测方式换掉之后瓶颈判定就变了**——这正是不能拿闭环
读数外推线上行为的直接证据。

**二、开环是三套压测里唯一让 8-bit KV 的容量兑现的一套。** 8 req/s 那格 W8A8 + FP16 KV
完成 5.84 req/s，已被阵发挤爆：4 次抢占、判定 `kv_bound`、TTFT p99 907.6 ms，达成率跌到
93.0%；INT8 KV 在同一格零抢占、判定 `unsaturated`、TTFT p99 81.7 ms，达成率 100%，完成
6.25 req/s。INT8 KV 直到 12 req/s 才首次不达 SLO；该格仍零抢占、`unsaturated`，故失败原因
**仍不是 KV**，而是有限到达窗口中的 TTFT 尾延迟。

也就是说：闭环里 8-bit KV 的容量优势被 token 预算和预填充挡在门外（§3.2/§3.3 上限都与
W8A8 持平），开环里它换来了 W8A8 拿不到的那一格。

**三、§4.2–§4.5 之后，"8-bit KV 用解码变慢换容量"这条不再成立。** §4.1 之后那次运行里
8 req/s 的 TPOT p50 是 26.1（INT8 KV）对 25.0 ms（W8A8 + FP16 KV），解码略慢是当时的定论。
本次同口径重测下 INT8 KV 在**每一个到达率上 TPOT 都更低**：

| 到达率 req/s | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| W8A8 + INT8 KV | 11.5 | 12.2 | 13.6 | 15.4 | **17.7** |
| W8A8 + FP16 KV | 13.2 | 13.7 | 16.0 | 20.2 | 25.4 |

1–6 req/s 两条线都是零抢占，所以这个差是纯解码速度而不是 KV 容量的间接效果，与 §4.5 末尾
按唯一 KV 字节折算的 0.545–0.564 比值一致。8 req/s 那格 FP16 KV 已有 4 次抢占，其 TPOT 还含
重算成本，不宜单独引用。

闭环同向：§3.2/§3.3 已按同一轮代码重跑，短请求 c=21 的稳态 TPOT 是 13.7（INT8 KV）对
16.2 ms（W8A8 + FP16 KV），长请求 c=7 是 16.5 对 23.0 ms，输出吞吐也分别反超
（1,347.7 对 1,163.7、293.5 对 232.6 tok/s）。三套压测在这一点上给出同一个方向。

### 3.6 可支持的结论

- W8A8 是三套压测下都成立的净赢项：闭环 SLO 并发上限 8→21（短）与 3→7（长），开环 sustainable
  offered-rate <2 → 6..<8 req/s（至少 3 倍），KV 容量同时扩大约 3.3 倍。
- 8-bit KV 的**并发上限**收益只在开环下兑现：sustainable offered-rate 6..<8 → 11..<12 req/s，靠的是在
  8 req/s 那格把 W8A8 的 4 次抢占消到 0，并把完成速率上限从约 6.36 抬到约 8.14 req/s。闭环两条
  workload 的 SLO 上限都与 W8A8 持平（21 与 7），因为那里的约束是单步 token 预算与预填充
  延迟，不是 KV 容量——上限那格 KV 只用掉 23.1%（短）与 41.4%（长）。
  **"容量扩大 1.94 倍"不能直接表述为 serving 收益，要指明是哪种压测下的哪一格。**
- 但闭环的**吞吐**是动的：同一个 SLO 上限并发下，INT8 KV 短请求 1,061.1 → 1,347.7 tok/s、
  长请求 170.8 → 293.5 tok/s，两条都反超了 W8A8 + FP16 KV。所以"收益只在开环兑现"这句话
  要限定在"并发上限"这一个指标上，不适用于吞吐与 TPOT。
- 这些数字都建立在 §4.1–§4.5 的 kernel 修复之上。§4.1 修复前 8-bit KV 在三套压测里都是净损
  （闭环 21→16、7→4，开环 6..<8→1..<2），而根因是 kernel 缺陷，不是量化 KV 的固有代价；
  §4.2–§4.5 之后它在**三套压测里的解码延迟与吞吐都优于 W8A8 + FP16 KV**，"用解码变慢换
  容量"这个此前成立的取舍已经不再成立。
- 「SLO 最大并发」在闭环这套配置下是预填充吞吐的代理量而不是 KV 容量的度量。跨配置比较该
  数字前必须先核对两端的瓶颈判定：判定不同的两格相减没有单一物理含义。
- §3.2/§3.3 是闭环定并发读数，不是开环 sustainable offered-rate；开环读数见 §3.5。两者对同一配置可能给出
  不同的瓶颈判定（FP16 基线闭环 `unsaturated`、开环 `kv_bound`），互相不能替代。
- **这是一个小规模 testbed，不是生产 serving 配置**：4B dense 单卡、eager（无 CUDA graph）、
  饱和并发只有个位数到二十几、消费级显存带宽、无前缀复用。生产路径是多卡 TP/PP 上的
  70B+/MoE、CUDA graph、数百并发与大量前缀命中。因此本节的**绝对数字与"某个模块是否有用"
  的判定都不外推**；可迁移的是 §3.4 的比值判据与"先确认哪种资源饱和再归因"的方法。
- §3.4 指出前缀复用是本硬件上唯一能让 KV 在闭环里先于 TTFT 饱和的现实手段；§3.5 补了一条：
  开环阵发本身就能做到这件事，不必先去找一个 KV 更紧的 workload。

## 4. 融合 decode 的算子归因

### 4.1 混批步里的量化 paged prefill kernel（已修复）

§3.5 的开环压测暴露出一个 kernel 缺陷：INT8 KV 在 1 req/s 就有 189 ms 的单步墙钟，而同配置
的 W8A8 是 47.6 ms。逐 kernel 归因（`torch.profiler`，Qwen3-4B、36 层、12 条驻留序列、
一个 512 token 的新预填充混批）显示 88.6% 的 GPU 时间落在
`mfa_prefill_quant::paged_prefill_quantized_kernel`，每层 5.57 ms。

根因不在 decode kernel，而在**它没有被调用**：混批步里 prefill 与 decode 走同一次
`prepare_prefill`，`Context.prefill_groups` 只按 fresh / cache-backed 切分，于是 decode 行
（`q_len == 1`）和分块预填充行一起进了量化 paged prefill kernel。那个 kernel 当时的线程映射
是「每线程算一个输出维度」：同一 CTA 的 128 个线程各自把整条 `head_dim = 128` 的 QK 点积重算
一遍，K 的读取指令被放大 128 倍，且每次都是 warp 内广播的 4 字节标量读。

修复把它改成与 decode kernel 同一套映射——一个 CTA 算一行 `(query, q_head)`，4 个 warp 交错
扫描 token，warp 内 32 个 lane 分摊 head_dim 后用 XOR-shuffle 归约 QK，四路 online softmax
最后按 LSE 合并。逐元素反量化的数值口径保持不变，只有 warp 内归约从顺序累加变成树形。

顺带修掉 decode kernel 自身的一处指令开销：分页 payload 与 scale 的四段 64-bit 地址乘法原本
每个 token 重算一次。ncu 实测每 token 130 条 warp 指令、其中 55 条在 FMA 流水（IMAD 地址计算）。
改成逐物理页扫描、页内指针步进后降到 88 条；scale 的「lane 0 读 + `__shfl` 广播」也换成 warp
内一致地址的广播读。split-K 变体共用同一映射，同步修改。

kernel 微基准（RTX 4070 SUPER，Qwen3-4B GQA 形状 32:8、head_dim 128、page 16、fp16 Q）：

| 输入形状 | 量化 paged prefill（修复前） | 修复后 | 同工作量的 Triton | 同工作量的 CUDA decode kernel |
|---|---:|---:|---:|---:|
| 12 行 `q_len=1`，context 700 | 4,790 µs | **128 µs** | 375 µs | 83 µs |
| 32 行 `q_len=1`，context 700 | 11,309 µs | **313 µs** | 978 µs | 219 µs |
| 64 行 `q_len=1`，context 700 | 21,806 µs | **622 µs** | 1,892 µs | 489 µs |
| 1 行 `q_len=512`，context 512 | 62,815 µs | **1,507 µs** | 80 µs | — |

「修复前」列取自改动前的同一脚本；其余三列是两处 kernel 都改完之后同一次运行的读数。

引擎单步（W8A8 权重、eager、`attention_backend=cuda`）：

| step 组成 | FP16 KV | INT8 KV 修复前 | INT8 KV 修复后 |
|---|---:|---:|---:|
| 512 预填充 + 12 解码 混批 | 30.5 ms | 164–215 ms | 31.3 ms |
| 512 预填充 + 32 解码 混批 | 38.6 ms | — | 36.8 ms |
| 纯解码，12 条序列 | 13.5 ms | 15.5 ms | 14.1 ms |
| 纯解码，32 条序列 | 18.1 ms | 20.4 ms | 19.1 ms |

回归门禁 `test_cuda_paged_prefill_quantized_decode_rows_track_decode_kernel` 用同一次运行内
的中位数比值判定（`q_len=1` 的 prefill 行不得超过 decode kernel 的 4 倍），修复前实测 41 倍。

**仍未做的**：量化 paged prefill 的 query 行之间不共享 K/V 读取，也不走 tensor core，因此
真正的长 `q_len` 分块预填充仍比 tiled Triton 路径慢约 20 倍（上表最后一行）。本次修复只消掉
了 128 倍的冗余，没有做 Q 分块。decode kernel 侧也仍有余量：batch=32、context=768 时它读一半
字节却与 FP16 flash decode 同耗时（259.4 对 259.1 µs）。按唯一 KV 字节折算，该格 INT8 只有
200 GB/s、FP16 是 389 GB/s；batch=64 时 FP16 升到 431 GB/s（这张卡 504 GB/s DRAM 峰值的 85%）
而 INT8 仍停在 197 GB/s（39%）。ncu 显示瓶颈是 L1TEX/指令发射而不是 DRAM：每 token 仍有 88 条
warp 指令（5 次 shuffle 归约 + 逐元素 int8→float 转换）。其中的访存指令部分已在 §4.2 修掉，
lane 分组已在 §4.4 修掉；MMA 路径在 §4.5 用同卡微基准判定不划算（GQA 32:8 的 M=4 让
tensor core 的 padding 吃掉全部优势）。长上下文低并发的 split 路由偏保守（batch=1、context=8K 时
`auto_quantized_decode_num_splits` 只给 2 个 split）已在 §4.3 修掉。

### 4.2 decode kernel 的 payload 载入与尾页收敛守卫（已修复）

§4.1 留下的「每 token 88 条 warp 指令」里，有两项是代码结构造成的、与算法无关。反汇编
已编译的 `paged_decode_quantized.cuda.o`（sm_89）可以直接看到：

- **4 字节 payload 被编成 4 条字节载入。** `load_payload4` 原本用定长 `memcpy` 读取，
  为的是兼容非零 `storage_offset` 的错位视图。nvcc 因此无法证明 4 字节对齐，每个 payload
  展开成 `LDG.E.U8 [R+0/+1/+2/+3]`。K 与 V 合计每 token 8 条字节载入，而不是 2 条 32 位载入。
- **尾页判据引入了 warp 收敛守卫。** 页内循环写作 `for (pos = warp_id; pos < page_len;
  pos += kNumWarps)`，trip count 随 `context_len` 变化，编译器无法证明 XOR-shuffle 处整个
  warp 都活跃，每 token 多出 2 条 `BRA.DIV` 与对应的 `CALL.REL.NOINC` 慢路径。

修复对应两处：入口 `check_paged_decode_quantized_inputs` 显式断言 payload 基址 4 字节对齐、
`load_payload4` 改为对齐向量载入；页内循环改成固定 `kBlockSize / kNumWarps` 步、尾页由
`active` 谓词收尾，非活跃 slot 跳过状态更新与 V 载入（E4M3FN 的未初始化字节可能是 NaN，
不能靠 `weight = 0` 消化）。split-K 变体共用同一映射，同步修改。

对齐从「静默逐字节兼容」改成显式契约：引擎侧 `build_kv_cache` 分配单块 payload，每层切片的
storage offset 是 `block_size * num_kv_heads * head_dim` 的倍数，必然对齐；错位视图只能由
手写调用构造，现在会直接报错而不是让真实推理路径恒定多付访存指令。

SASS 计数（`cuobjdump -sass`，INT8/fp16 变体全函数）：

| | 修复前 | 修复后 |
|---|---:|---:|
| `LDG.E.U8` | 32 | 0 |
| `BRA.DIV` | 4 | 0 |
| `CALL.REL.NOINC` | 16 | 1 |

静态指令总数几乎不变（页内每 token 68 → 70.5 条），变的是访存指令：每 token 从 8 条字节
载入 + 2 条 scale 读降到约 4.25 条 32 位载入。

单核路径冷 L2 延迟（RTX 4070 SUPER，Qwen3-4B GQA 32:8、head_dim 128、page 16、fp16 Q，
`measure_cuda_us` 冲刷整个 L2，50 样本中位数）：

| 形状 | INT8 修复前 | INT8 修复后 | FP8 修复前 | FP8 修复后 |
|---|---:|---:|---:|---:|
| batch=32, context=768 | 367.6 µs | **286.7 µs** | 330.3 µs | **276.7 µs** |
| batch=64, context=768 | 610.3 µs | **512.3 µs** | 555.0 µs | **494.6 µs** |
| batch=1, context=8192 | 1,244.2 µs | **1,006.6 µs** | 1,073.2 µs | **945.5 µs** |
| batch=8, context=16384 | 2,539.5 µs | **2,072.6 µs** | 2,318.3 µs | **2,054.3 µs** |

INT8 提速 1.19–1.28 倍，FP8 1.12–1.19 倍。两列取自同一脚本、同一台机器的两次构建，
只有上述 device 侧改动不同。**这些绝对值与 §4.1 的表不可并列**：这里强制冲刷 L2 且只测
`num_splits=1` 的单核入口，口径更保守，可比的是同表内的前后比值。端到端读数见 §3（全部五轮
之后的重测）。

lane 分组（每 token 一个 warp 全归约 → thread-group 分组 + 16 字节载入）见 §4.4，
GQA 组内共享 K/V 读取见 §4.5（实测不必做）。split 路由见 §4.3。

### 4.3 split-K 路由（已修复）

修完 §4.2 之后，量化 decode 在长上下文仍显著慢于同仓库的 FP16 flash decode
（`flash_decode_fp16.cu`）。归因不在 kernel：INT8 与 FP8 走的是**两套不同的 split 启发式**，
而它们共用同一个 kernel 与线程映射——单核路径实测 285.7 对 284.7 µs，几乎逐格相同。

固定 split 数扫描（batch=1、context=8192，冷 L2 中位数）直接把责任落到路由上：

| num_splits | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| 延迟 | 1003.5 µs | 524.3 µs | 281.6 µs | 159.7 µs | **103.4 µs** | 104.4 µs |

旧的 `auto_quantized_decode_num_splits` 在这一格给 2，FP8 的 `_fp8_cuda_decode_num_splits`
给 8，最优是 16。旧实现的问题是只看占用率下界并额外用「每 split 至少 256 token」再压一次：

```python
target = math.ceil(sm_count / (batch * num_q_heads))   # batch*heads ≥ SM 数时恒等于 1
max_by_context = max(1, max_context_len // 256)
return max(1, min(target, max_by_context, MAX_QUANTIZED_DECODE_SPLITS))
```

`batch * num_q_heads` 一旦超过 SM 数就恒等于 1，哪怕每个 CTA 要串行扫 16K 个 token。

修复把三条路径（INT8 CUDA、FP8 CUDA、Triton）统一到一个启发式，取两个下界的较大者：
占用率下界 `ceil(sm_count * 16 / (batch * num_q_heads))`，和串行下界
`ceil(context / 128)`。两者的上限不同——占用率下界可以切到 16，串行下界封顶在 4。这个区别
是实测逼出来的：低并发格从 8 切到 16 还有 14%–35% 收益，而 batch=32/context=512 与
batch=64/context=768 从 4 切到 8 各退约 5%。占用率下界是在补并行度，串行下界只是在断
online softmax 的依赖链，机器填满后再切只剩 merge 与 partial 写回的开销。

FP8 路径的 `_fp8_cuda_decode_num_splits` 一并删除。

与 FP16 flash decode 的同工作量对比（RTX 4070 SUPER，Qwen3-4B GQA 32:8、head_dim 128、
page 16、fp16 Q，各自的 auto 路由，冷 L2 50 样本中位数）：

| 形状 | 选中 split | FP16 flash | INT8 融合 | FP8 融合 | INT8/FP16 |
|---|---:|---:|---:|---:|---:|
| batch=1, ctx=128 | 16 | 16.4 µs | 11.0 µs | 11.3 µs | 1.49× |
| batch=1, ctx=512 | 16 | 23.6 µs | 16.6 µs | 17.9 µs | 1.42× |
| batch=1, ctx=8192 | 16 | 141.3 µs | 103.4 µs | 102.4 µs | 1.37× |
| batch=1, ctx=16384 | 16 | 260.1 µs | 187.4 µs | 182.3 µs | 1.39× |
| batch=8, ctx=256 | 4 | 48.1 µs | 47.1 µs | 47.1 µs | 1.02× |
| batch=8, ctx=16384 | 4 | 1418.1 µs | 1204.4 µs | 1198.1 µs | 1.18× |
| batch=32, ctx=128 | 1 | 66.6 µs | 66.6 µs | 66.6 µs | 1.00× |
| batch=32, ctx=512 | 4 | 234.5 µs | 184.3 µs | 184.3 µs | 1.27× |
| batch=32, ctx=768 | 4 | 335.6 µs | 272.4 µs | 271.4 µs | 1.23× |
| batch=64, ctx=256 | 2 | 224.3 µs | 184.3 µs | 183.2 µs | 1.22× |
| batch=64, ctx=768 | 4 | 544.8 µs | 458.8 µs | 457.6 µs | 1.19× |
| batch=64, ctx=2048 | 4 | 1321.0 µs | 1104.9 µs | 1082.4 µs | 1.20× |

修复前 batch=1/ctx=8192 是 0.28×、batch=8/ctx=16384 是 0.69×。修复后测到的 12 格里没有
一格慢于 FP16 flash decode。

**边界**：常量 `TARGET_RESIDENT_CTAS_PER_SM=16`、`TOKENS_PER_SPLIT=128`、
`MAX_SERIAL_SPLITS=4`、`MAX_QUANTIZED_DECODE_SPLITS=16` 是在这一张卡、这一个模型形状上按
上述网格标定的，换硬件或换 GQA 比例需要重标。启发式只用 host-side shape，不读
device `context_lens`，CUDA graph 路径仍可传显式 split 数。**按唯一 KV 字节折算的效率仍未
追平**：batch=64/ctx=768 这格 FP16 是 370 GB/s，INT8 只有 224 GB/s——它读一半字节只快 19%，
§4.2 末尾列的 lane 分组与 GQA 组内共享 K/V 当时被视为这部分的唯一出路——前者见 §4.4，
后者已由 §4.5 的 ncu 实测否定。端到端读数见 §3。

### 4.4 token 组映射与 128 位向量载入（已修复）

§4.2 只把「每个 payload 编成 4 条字节载入」这一处修掉，线程映射本身没动：一个 warp 算一个
token，32 个 lane 各持 head_dim 的 4 个元素，QK 归约要跨整个 warp 做 5 步 XOR-shuffle。
访存指令与归约步数都随 token 数线性增长。

改成 FlashInfer 式的 token 组映射（`decode.cuh` 的 `bdx = head_dim / vec_size`）：

```
kElemsPerThread = 16          每 lane 一次 16 字节 → 一条 LDG.E.128
kLanesPerToken  = 128 / 16 = 8   8 个 lane 分摊一个 token 的整行 head_dim
kTokensPerBlock = 128 / 8 = 16   一个 CTA 一步正好吃掉一整页（kBlockSize = 16）
```

三处随之改变：

- **归约降到 3 步**，且组不跨 warp——一条 shuffle 指令里 4 个组各自归约，掩码恒为全 warp。
- **页内不再有 token 循环**。token 组 g 负责每一物理页的第 g 个 token，token 下标与段偏移
  都由 `threadIdx` 固定，页循环里只剩 `physical_block` 一次 64 位乘法。
- **收尾从 4 路变 16 路 LSE 归并**，分两级：先在 warp 内用 XOR butterfly 把 4 个 token 组
  合成一路（offset 只翻 lane 的高位，`dim_slot` 不变，所以每个 lane 始终在合并自己那一段
  head_dim，不需要 shared memory），再让 4 个 warp 过 shared memory 合成最终结果。
  shared memory 用量保持 `[kNumWarps][kHeadDim]` 不变。

对齐契约从 4 字节收紧到 16 字节（`LDG.E.128` 的要求）。引擎侧 `build_kv_cache` 的单块
payload 切片天然满足：页内偏移是 head_dim=128 的倍数，段内偏移是 16 的倍数。

SASS（INT8/fp16 变体，`cuobjdump -sass`；口径统一为「每 token 的 warp 指令数」）：

| | §4.1 后 | §4.2 后 | §4.4 后 |
|---|---:|---:|---:|
| payload 载入 | 8 × `LDG.E.U8` | 2 × `LDG.E.32` | **0.5 × `LDG.E.128`** |
| scale 载入 | 2 | 2 | **0.5** |
| `SHFL.BFLY` | 5 | 5 | **0.75** |
| `BRA.DIV` 收敛守卫 | 2 | 0 | 0 |
| `I2F`（元素数地板） | 8 | 8 | 8 |
| 主循环合计 | 68 | 70.5 | **46.3** |

冷 L2 延迟（RTX 4070 SUPER，各自 auto 路由，50 样本中位数）：

| 形状 | FP16 flash | §4.3 后 INT8 | §4.4 后 INT8 | §4.4 后 FP8 | INT8/FP16 |
|---|---:|---:|---:|---:|---:|
| batch=1, ctx=128 | 16.0 µs | 11.0 µs | **10.2 µs** | 10.2 µs | 1.56× |
| batch=1, ctx=8192 | 141.3 µs | 103.4 µs | **97.4 µs** | 93.2 µs | 1.45× |
| batch=1, ctx=16384 | 260.1 µs | 187.4 µs | **176.1 µs** | 169.0 µs | 1.48× |
| batch=8, ctx=256 | 49.1 µs | 47.1 µs | **33.6 µs** | 32.8 µs | 1.46× |
| batch=8, ctx=16384 | 1446.9 µs | 1204.4 µs | **880.1 µs** | 832.5 µs | 1.64× |
| batch=32, ctx=128 | 66.7 µs | 66.6 µs | **46.1 µs** | 44.0 µs | 1.45× |
| batch=32, ctx=768 | 335.9 µs | 272.4 µs | **204.9 µs** | 197.6 µs | 1.64× |
| batch=64, ctx=768 | 544.8 µs | 458.8 µs | **353.3 µs** | 346.1 µs | 1.54× |
| batch=64, ctx=2048 | 1321.0 µs | 1104.9 µs | **799.7 µs** | 776.2 µs | 1.65× |

高并发格再提速 1.29–1.44 倍；低并发格只有 1.02–1.08 倍，因为那里 split-K 已经把 CTA 铺满，
瓶颈不在单 CTA 的指令数。

按唯一 KV 字节折算的带宽利用率（504.2 GB/s 峰值；8-bit 口径含每 token 每 kv_head 的 4 字节
FP32 scale）：

| 形状 | FP16 | 8-bit（§4.2 后） | 8-bit（§4.4 后） |
|---|---:|---:|---:|
| batch=64, ctx=768 | 370 GB/s (73%) | 224 GB/s (44%) | **294 GB/s (58%)** |
| batch=64, ctx=2048 | 406 GB/s (81%) | — | **346 GB/s (69%)** |
| batch=8, ctx=16384 | 371 GB/s (74%) | — | **315 GB/s (62%)** |

**与公开数据的对照**：把 8-bit KV 的耗时表示为同形状 16-bit 的比值（理想 0.5，本实现因
per-token scale 的额外流量地板是 0.515），这个量跨硬件可比。vLLM 2026-04-22 的 FP8 KV 报告
（`vllm.ai/blog/2026-04-22-fp8-kvcache`）给出 Llama-3.1-8B（GQA 32:8、head_dim 128，与
Qwen3-4B 同配置）的 decode ITL 斜率比：H100 + FlashAttention-3 是 0.54，B200 + FlashInfer
也是 0.54。本实现在 §4.3 之后是 0.72–0.85，§4.4 之后是 **0.60–0.69**，§4.5 之后见下一节。

**仍未做的**：`I2F` 之前的字节抽取现在是主循环里最大的一块 ALU——`SHF.R.U32.HI` 与 `PRMT`
合计约每 token 6 条，是把 32 位 word 拆成 4 个字节的代价（旧版本靠 `LDG.E.S8` 免费拿到符号
扩展）。CUTLASS/Marlin 式的 int8→half2 位运算转换或 MMA 路径可以再压，但会改变累加精度口径。
GQA 组内共享 K/V 读取（FlashInfer 的 `bdy = GROUP_SIZE`）当时也列为出路，**§4.5 用 ncu 实测
否定了它**。端到端读数见 §3。

### 4.5 页尾谓词挡住访存并发（已修复）

§4.4 之后主循环每页仍带一个 `active` 谓词，用来在最后一页跳过越界 token 的状态更新。代价不在
谓词自身的几条指令，而在 ptxas 的调度：除 K payload 外的三条载入（V payload、`k_scale`、
`v_scale`）都只在谓词内被消费，编译器把它们**沉进分支体**，于是每页只有一路访存并发，要等 QK
归约结束才发下一条 load。

反汇编（INT8/fp16 split-K 变体，`cuobjdump -sass`）：

```
/*0ae0*/ LDG.E.CONSTANT      R39, [R58.64]    block_table
/*0b70*/ LDG.E.128.CONSTANT  R16, [R16.64]    K payload
/*0b90*/ BSSY B0, 0x15f0                      ← active 分支开始
/*10c0*/ @P0 BRA 0x15e0
/*10d0*/ LDG.E.CONSTANT      R59, [R60.64]    k_scale
/*10e0*/ LDG.E.128.CONSTANT  R16, [R16.64]    V payload
/*10f0*/ LDG.E.CONSTANT      R38, [R38.64]    v_scale
```

只在源码里把四条载入提到分支之前**不管用**——ptxas 按同样的理由再沉回去（已实测：耗时无变化，
SASS 与上表一致）。有效做法是让主循环里根本没有分支：按页边界拆成「整页有效」与「尾页」两段，
页体抽成 `accumulate_quantized_page<payload_t, kPredicated>`，`kPredicated` 为编译期常量。主
循环实例化为 `false`，谓词整条消失；尾页实例化为 `true`，在组内归约之后按 `active` 提前返回
（一个 token 组的 8 个 lane 共享 `token_slot`，整组同时活跃或同时不活跃，所以归约不会把尾页的
未初始化字节传给其他组）。

| | §4.4 后 | §4.5 后 |
|---|---:|---:|
| 主循环指令数 | 186 | 179 |
| 分支区（`BSSY`/`BSYNC`） | 1 | **0** |
| 页首发出的 `LDG` | 2 | **5** |

ncu（RTX 4070 SUPER，INT8 payload，auto 路由即 split-K）：

| | b=64/ctx=2048 §4.4 后 | §4.5 后 | b=1/ctx=8192 §4.4 后 | §4.5 后 |
|---|---:|---:|---:|---:|
| kernel 耗时 | 788.8 µs | **739.5 µs** | 74.2 µs | **58.1 µs** |
| `long_scoreboard` 停顿 | 5.94 | **2.94** | 6.20 | **2.97** |
| XU pipe | 83.2% | 88.5% | 67.8% | 76.7% |
| DRAM throughput | 72.8% | 77.7% | 47.6% | 60.7% |

冷 L2 网格（各自 auto 路由，30 样本中位数）：

| 形状 | §4.4 后 | §4.5 后 | 加速 |
|---|---:|---:|---:|
| b=1, ctx=8192 | 96.2 µs | **78.1 µs** | 1.23× |
| b=32, ctx=768 | 207.4 µs | **183.0 µs** | 1.13× |
| b=8, ctx=16384 | 864.3 µs | **793.4 µs** | 1.09× |
| b=8, ctx=8192 | 479.2 µs | **440.6 µs** | 1.09× |
| b=16, ctx=4096 | 434.0 µs | **401.4 µs** | 1.08× |
| b=64, ctx=512 | 263.2 µs | **242.7 µs** | 1.08× |
| b=32, ctx=2048 | 433.0 µs | **406.4 µs** | 1.07× |
| b=64, ctx=2048 | 777.2 µs | **739.7 µs** | 1.05× |

**GQA 组内共享 K/V：实测不必做。** §4.4 结尾按「同一个 kv head 被 4 个 q head 各读一遍」把它
列为剩余出路。ncu 否定了这条：split-K 路径 b=64/ctx=2048 的 `dram__bytes_read` 是 278.97 MB，
唯一 KV 字节 276.8 MB——4× 重复读被 L2 完整吸收（L2 命中率 79.2%），DRAM 上没有冗余；L1TEX
48.6%、L2 64.0% 也都有余量。单核路径确实有冗余（同形状 408.14 MB，L2 只吸收约 63%），但
`auto_quantized_decode_num_splits` 在该形状选 split-K，单核路径只在 `ctx≤128 且 batch≥28` 时
才被选中，那里页数太少、漂移不足以打散 L2，实测无差异。

**同轮测过并已回退的两项**，都无数值口径变更，都是净中性或净负，记录以免重复尝试：

- **KV stride 编译期常量化**。v1 冻结工作点下 payload 与 scale 的 stride 全是常量，折叠后主
  循环 179 → 160 条指令、寄存器 64 → 62。实测**全面变慢 3%–19%**（b=1/ctx=8192 从 78.1 到
  93.2 µs，两次运行完全复现）。
- **Q 载入与输出写回向量化**。逐元素写法编成 16 条 `LDG.E.U16` + 16 条 `STG.E.U16`；改成每行
  两条 16 字节向量访存后 SASS 里标量访存归零，耗时却全部落在 ±0.3% 噪声内（b=64/ctx=2048
  739.3 → 737.7 µs），且要给入口新增 q/out 的对齐契约。

两项一致地说明：**§4.5 之后这个 kernel 不再受指令数限制**。

**当前瓶颈是 XU pipe**（数据转换与 transcendental）88.5%，高于 DRAM 的 77.7%。主循环 179 条
指令里 70 条落在 XU：32 条 `I2F`（payload widening，元素数地板）、24 条
`SHF.R.U32.HI`+`PRMT`（32 位 word 拆字节）、8 条地址 `SHF`、3 条 `SHFL.BFLY`、2 条 `MUFU.EX2`。
XU 的发射宽度是 FMA 的 1/8，所以它 88.5% 而 FMA 只有 24.4%。

**与公开数据的对照。** 同一 harness、同一冷 L2 口径重测 FP16 CuTe flash decode 作基线
（复现了 §4.4 那一列：142.3/261.4/1457.2/336.5/543.6 µs 对当时的 141.3/260.1/1446.9/335.9/
544.8 µs），比值因此可比：

| 形状 | FP16 flash | 8-bit | 比值 |
|---|---:|---:|---:|
| b=32, ctx=768 | 336.5 µs | 183.3 µs | **0.545** |
| b=1, ctx=16384 | 261.4 µs | 143.4 µs | **0.548** |
| b=8, ctx=16384 | 1457.2 µs | 800.8 µs | **0.550** |
| b=1, ctx=8192 | 142.3 µs | 79.8 µs | **0.561** |
| b=64, ctx=2048 | 1301.2 µs | 733.9 µs | 0.564 |
| b=8, ctx=256 | 50.1 µs | 29.7 µs | 0.592 |
| b=64, ctx=768 | 543.6 µs | 332.4 µs | 0.611 |
| b=64, ctx=512 | 390.1 µs | 244.9 µs | 0.628 |
| b=32, ctx=128 | 67.6 µs | 43.0 µs | 0.636 |
| b=1, ctx=128 | 18.4 µs | 12.5 µs | 0.679 |

长上下文格 0.545–0.564，与 FlashInfer(B200)、FA3(H100) 公布的 0.54 持平，距 per-token scale
决定的 0.515 地板还有约 6%（§4.4 时是 0.60–0.69）。短上下文格 0.59–0.68 仍差：那里字节数优势
被 prologue 与 launch 摊薄，属于另一类瓶颈。

**这个比值的边界**：分母是本仓库自己的 FP16 CuTe decode，它在 b=64/ctx=2048 只到 DRAM 峰值的
81%，不是 FA3 那一级的 kernel。换一个更强的 16-bit 基线，比值会向 1.0 恶化。跨实现比较时这条
必须一起说，否则会把"自家基线偏弱"读成"量化路径更优"。

**tensor core 路径的实测边界。** GQA 32:8 的 decode 里一个 kv head 只对应 4 个 q head，
`mma` 的 M=16 有 12 行是 padding。同卡纯算术微基准（操作数驻留寄存器，无访存）：

| 变体 | MAC/s | 相对 FFMA | ×M=4 利用率 |
|---|---:|---:|---:|
| fp32 `FFMA`（现状） | 17.49 T | 1.00× | 1.00× |
| int8 `__dp4a` | 38.74 T | 2.22× | **2.22×** |
| `mma.m16n8k16` f32 累加 | 39.50 T | 2.26× | **0.56×** |
| `mma.m16n8k16` f16 累加 | 78.98 T | 4.52× | 1.13× |
| `mma.m16n8k32` s8/s32 | 158.67 T | 9.07× | **2.27×** |

FFMA 实测 17.49 T 对理论 56 SM × 128 FMA/clk × 2.44 GHz = 17.5 T，harness 可信。两条结论：
fp16 tensor core 配 f32 累加在 M=4 下**比现状还慢**（GeForce 的 f32 累加是半速，实测 f32:f16
= 1:2.00）；IMMA 的 9× 峰值被 M padding 削到 2.27×，与 `__dp4a` 的 2.22× 打平，而 IMMA 要重排
fragment 布局、smem swizzle 与 split-K partial 结构。两条路都要求 Q 量化到 INT8。M 只有在每步
有多个 query token（投机解码）时才填得满。

### 4.6 融合与物化的对比

Qwen3-4B GQA 形状、batch=8、context=16K 的历史 kernel 微基准如下，**采集于 §4.1 的修复之前**，
未重测。该表只解释 attention consumer 的局部成本，不等价于端到端 TPOT，也不能与 §4.1 的表并列。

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

## 5. 三级 KV 风险驱逐

### 5.1 生产契约

固定预算驱逐已移除。当前生产路径把机制分为三层：Level 1 是 `BlockManager` 对空闲 prefix-cache
block 的无损 replacement；Level 2 在 decode allocation failure 时 preempt，并记录重算的 prefill
token；Level 3 是有损的最后一级，只在 KV pool utilization ≥95% 且最近 32 个 scheduler step 内
至少已有 2 次 preemption 时进入 CRITICAL。

CRITICAL 内，scheduler 在发生 allocation failure 的位置调用 `reclaim_one_page()`：它从全部
active decode sequence 中选择一个 closed、recent window 以外、retention floor 以上、且
`ref_count == 1` 的最低 V/K page-mean score page。一次成功必然真正释放一个物理 block；利用率降至
90% 后退出 CRITICAL。未满足门槛时没有 post-step 驱逐，也不会把 retention floor 当作每序列稳定
容量上限。

Serving telemetry 分列 `critical_entries`、`lossy_reclaim_successes`、`preemptions_avoided` 与
Level 1 replacement 计数。warmup 的 pressure history 在正式测量前清除，避免它为正式 workload
提前取得 CRITICAL 资格。

### 5.2 8K 主实验：没有可报告收益

Qwen3-4B W8A8 + INT8 KV、8192+256 的单波实验给出负结果：90% pool 时 KV utilization 约 95.8%，
但没有 preemption；87% pool 时 utilization 达到 100%，但只发生 1 次 preemption。二者都未满足
默认的 32-step/2-preemption 门槛，因此 Level 3 正确保持休眠。

Baseline/Critical 吞吐分别约为 **158.16 / 157.54 tok/s**，没有可宣称的收益。原因是一次 8K request
preemption 会释放约 512 pages，足以立即解除该单波 8192+256 workload 的压力。验证真实 Level 3
收益需要持续到达/open-loop 压力或更长 decode；本轮没有降低生产阈值来制造正结果。

### 5.3 质量与历史结果边界

本轮没有形成可报告的 long-context quality-loss 样本。旧的固定预算、Oldest 对照、GSM8K quality
表、needle retention 表和“并发 29 / 吞吐 +56%”均来自已移除的 post-step 固定预算实现，只保留在
历史产物中，不得用于描述当前生产行为或推断当前质量/性能。

## 6. Prefix Cache 替换策略

`BlockManager` 原本的空闲块复用是隐式 FIFO（`legacy`）。本节把它抽成可插拔策略并加了两档：
`lru`（严格 last-access，**现为默认**）与 `arc`（Adaptive Replacement Cache）。三档都是
**label-free** 的——只看 block 元数据与访问历史，不需要上游按请求打 workload 标签。实现与
两类淘汰的边界见 `myvllm/engine/prefix_cache.py`：它只管 `ref_count == 0` 的空闲块（无损，
丢的是重算机会），与 §5 的 PagedEviction（active KV，有损）不共享 victim 分数。

`arc` 这一档**不是 FAST'03 的直接实现**，而是按 Yang Shen 等人
*Recency/Frequency Adaptive KV Caching for LLM Serving*（arXiv 2606.21238v1）公开引擎 fork
的 `CustomizedARCEvictor` 移植的，血缘与差异见 §6.2。本节区分四种身份，不混报：

| 身份 | 含义 |
|---|---|
| 作者参照 | `tests/helpers/prefix_arc_reference.py`，原样收录作者代码（Apache-2.0） |
| 本项目移植 | `myvllm/engine/prefix_cache.py` 的 `ArcFreeBlockQueue` |
| 移植前实现 | 2026-09-04 及之前的 ARC，与上面两者都不等价；旧数字保留但标注 |
| 论文方法 + 本机条件 | 用论文的 workload / 驱动 / 指标，跑在本机模型与容量上 |

### 6.1 三层测量与它们各自能判什么

**CPU 机制层**（`tests/benchmarks/prefix_matrix.py`，驱动 `prefix_sim.replay`）跑的是真的
`BlockManager`——命中判定、链式哈希、尾块不共享、引用计数全走生产代码，只去掉模型前向。
5 workload × 4 压力 × 10 拓扑 × 3 策略共 600 次重放。三条自变量各排除一种伪信号：

- **压力来自块池，不来自 trace**。同一个 (workload, 拓扑) 只生成一条请求流，四档压力靠缩小
  块池得到。靠加大目标工作集提压会同时抬高请求数、到达密度与总输入 token，四档之间比的就
  不只是「缓存更紧张」；
- **重复来自访问拓扑，不来自 seed**。CPU 重放确定性，而 `seed` 只换 token 取值、不改变复用
  结构——换它重跑得到逐字节相同的数字。真正的方差来源是组的排列与逐组参数。因此区间读作
  「结论对 workload 形状有多敏感」，不是置信区间；
- **持有时长必须不齐**。`hold_s` 为正但恒定时块的释放顺序恒等于到达顺序，LRU 的排序键与
  `legacy` 的 FIFO 序按构造完全一致——200 格实测逐格精确相等。比较这两档必须给正的
  `hold_jitter`。到期请求按 `(完成时刻, 到达序)` 释放；照 `in_flight` 的插入序释放会把抖动
  的效果抹掉，而回池顺序直接决定块进 T1/T2 的次序。

它能判「哪种策略少丢多少可复用 token、这个结论跨形状稳不稳」，**不能判** TTFT、吞吐与抢占；
这一层的 prefill 量是推导的（`prompt 总量 − 命中量`），字段名用 `required_` 与生产层的
`measured_` 区分。

一条被收窄的旧表述：「串行重放测不出替换策略」只对 `legacy` 与 `lru` 这一对成立（常数 hold
下释放序恒等于到达序，两档按构造给同一个 victim）；`arc` 与 `lru` 的分野是结构性的，串行下
照样区分得开。

**生产路径层**（`tests/benchmarks/bench_prefix_cache.py` 与
`tests/benchmarks/run_paper_experiments.py`）：Qwen3-4B compressed-tensors W8A8 + INT8
per-token-head KV + CUDA Graph、TP=1、block size 16、关 PagedEviction、关投机。三条测量纪律：

- **同一格的各档策略同进程轮转**（换 `free_block_ids` + `reset_prefix_cache`）。
  `num_kvcache_blocks` 由 ModelRunner 按实测显存无条件覆盖，进程之间会漂——历史数据里同一个
  scan/2× 的三档策略分别拿到 1,589 / 1,584 / 2,099 块，于是跑的是不同的请求流、不同的 oracle，
  那一格的对比无效。同进程轮转让容量在物理上就是同一块 KV payload；
- **请求列表由父进程一次算定下发**，每格带指纹，配对前强制校验指纹、请求数、oracle 总量、
  工作集与容量，不可比的格如实判废而不是硬配对；
- **实际 prefill 逐 step 累计** `engine.step()` 的返回值。无抢占时必须满足
  `实测 prefill == prompt 总量 − 命中量`，残差非零即整格作废。

**作者参照层**（`tests/helpers/prefix_arc_reference.py`）：把作者的 evictor 与 allocator 接线
原样喂同一条事件流，用于逐事件对拍。它判的是「移植是否等价」，不产出任何性能数字。

判定量取**复用捕获率**差（候选 − 基线，字段 `reuse_capture_ratio`，单位是可复用上界的百分点）。
它表示「无限缓存下本可复用的 token，有多少被实际缓存保住」，在「LRU 满分、ARC 让出一截」时
仍有定义。W8A8 + INT8 KV、CUDA、`explicit_scan`/2× 单格校验中，legacy / LRU / ARC 的
`reuse_capture_ratio` 为 0.0% / 50.0% / 100.0%；结果与 manifest 在
`data/quality-eval-local/prefix-explicit-scan-p2-ratio-schema.json`。这是字段与配对语义的单格
验证，不替代 §6.4 的跨 topology 矩阵结论。

```
EvictionPolicy → ReuseCapture → 实测 prefill tok/req → TTFT
```

### 6.2 ARC 按论文作者实现移植

参照对象固定在 `Y-aang/vllm-ARC` 分支 `arc`、revision `8e1267bcd93bea63e29ed8cbc7159e49fa372044`
的 `CustomizedARCEvictor` 及其在 `PrefixCachingBlockAllocator` 里的接线（Apache-2.0）。移植了
八条语义，其中五条与移植前的实现不同：

| 语义 | 作者 | 移植前 |
|---|---|---|
| 分区内序 | `(last_accessed, -num_hashed_tokens, block_id, hash)` 的精确表 + 堆 | 回池插入序的 `OrderedDict` |
| active 归属 | `T1_active` / `T2_active`，**计入分区大小判断与 ghost 裁剪** | 只有一个「已复用」集合，不参与大小判断 |
| `p` 学习率 | 整数 `max(1, \|B_other\| // max(1, \|B_hit\|))` | 浮点除法 |
| REPLACE 判据 | `n1 = \|T1\| + \|T1_active\|`；`n1 > p` 或（本次 miss 在 B2 且 `n1 == p`） | `\|T1\| >= int(target_t1)` |
| 学习时机 | `evict(content_hash)`，真实分配那一刻、**按块**发生 | `can_allocate` 预检查里消费 ghost + 回池兜底 |

学习时机这条同时关掉一个缺陷：容量不足时调用方会重试 `can_allocate`，同一次 miss 被重复计账；
同哈希多副本还会让重试做出方向相反的两次学习。现在预检查**完全只读**。

**等价性证据**：同一条随机事件流（10 块池、25 个内容哈希、500 步、seed 1–5）喂给作者参照与
本项目队列，**每一步**比较空闲块计数、`p`、T1/T2 的逻辑 recency 序、active 归属、B1/B2 顺序，
五个 seed × 500 步逐字段相同（`test_project_arc_matches_the_author_step_by_step`）。对拍用的
allocator 两侧逐字相同，因此它证明的是 policy 层等价，不自动覆盖生产 `BlockManager` 接线。

并发相同前缀的生产接线已补一条额外安全适配：同批请求在 KV 发布前都会 miss，各自需要临时块；
`hash_blocks` 发布时把重复内容合并到先发布的 canonical block，临时块以纯空块回收。ARC 同时强制
B1/B2 的内容身份互斥，避免同 hash 多副本产生方向相反的两次学习。该修复有 CPU 生命周期用例；
§6.5 已重跑 batch=1 GPU 主实验，但并发同前缀路径仍没有专门的 GPU 压测。

**仍未对齐的一处**：作者的 `last_accessed` 由 scheduler 每步刷新，本项目取
`Sequence.cache_access_time`（请求到达时刻）。改成 per-step 刷新要动 scheduler，超出本轮范围，
差异单列用例钉住（`test_the_recency_clock_is_the_one_remaining_documented_divergence`）。

**本项目相对作者刻意多做的一处**：块带着 `hash == -1` 回池时清掉分配期的 active 登记。作者在
同哈希多副本的分支上会把块退回纯空块池却不撤销登记，造成 active 集合泄漏；本项目的
`hash_blocks` 允许同哈希多副本，该情形更常见，不处理会让物理块被下一份内容复用时拿到错误的
分区归属。

**作者侧记录在案的缺陷**共 8 条（参照实现原样保留，不在 oracle 里默默纠错），其中一条由随机
事件流实测触发：`_prune_ghosts` 自称守住 L1、L2 各 ≤ c，实际只在「全新块」分支被调用，池子捂热
后那条分支再也走不到，**真正成立的界是总量 ≤ 2c**。本项目跟随作者的实际触发时机，不改成更紧
的界——口径要的是与作者逐事件等价。

### 6.3 legacy → lru：纯空块优先

`lru` 相对 `legacy` 的第一条行为差异不是排序键，而是「`hash == -1` 的纯空块永远优先被分配」
——覆盖一个从没进过缓存的空块没有任何 miss 代价。Qwen3-0.6B、FP16 KV、27 格扫描的丢失 token
（越低越好）：

| trace | pressure | legacy | lru | 降幅 |
|---|---:|---:|---:|---:|
| scan | 4 | 50,624 | **0** | +100% |
| shift | 4 | 61,072 | 53,488 | +12.4% |
| session | 4 | 206,176 | 198,688 | +3.6% |
| scan / session / shift | 8 | 169,216 / 477,568 / 170,688 | 165,904 / 475,520 / 166,976 | +0.4%–+2.2% |

pressure ≤ 2 的三个 workload 上 `legacy` 与 `lru` **都是 100% 捕获、无差别**。**默认策略因此
从 `legacy` 改为 `lru`**：它在有差异的格上从不劣化。

CPU 机制层复现不出这个差异——`hold_jitter=0` 时两档逐格精确相等（见 §6.1）。真实引擎里请求的
持有时长本就不齐，差异因此更大。**这一档只能以 GPU 数据为准，CPU 层不构成证据。**

修复前的 QuALITY 历史运行曾观察到 `legacy → lru` 捕获率差仅 +0.1 个百分点；当前 §6.5
主实验不再包含 legacy，因此该数字只用于解释历史默认值迁移，不作为当前性能证据。

### 6.4 lru → arc：CPU 全矩阵（移植后重算）

600 次重放，捕获率差 = ARC − LRU，单位是可复用上界的百分点：

| workload | 1× | 2× | 4× | 8× |
|---|---|---|---|---|
| **explicit_scan** | **+9.2% 稳定获益 10/10** | **+46.4% 稳定获益 10/10** | **+12.7% 稳定获益 10/10** | +2.0% 无实质差异 5/0 |
| structural | ±0 逐格打平 | ±0 | ±0 | ±0 |
| scan | ±0 | ±0 无实质差异 | −1.5% 有取舍 1/4 | +0.9% 有取舍 5/1 |
| session | ±0 | **−6.9% 退化 0/10** | −1.4% 有取舍 1/4 | +2.5% 稳定获益 6/0 |
| shift | ±0 | −0.9% 无实质差异 0/1 | **+5.0% 稳定获益 7/0** | +1.8% 无实质差异 4/0 |

ARC 的主场仍是 `explicit_scan`（热集合连访两轮 → 一次性流量整段冲刷 → 回访热集合），
`structural` 四档逐格精确打平。

**移植改变了结论。** 为把「模拟器修复」与「算法移植」分开，另跑了一组「移植前算法 + 修复后
模拟器」（临时换回旧文件，跑完按 sha256 校验还原）：

| | 中位数 | 最大 |
|---|---:|---:|
| \|模拟器效应\| | **0.00%** | 0.75% |
| \|算法效应\| | 0.99% | **7.61%** |

模拟器效应全部低于 2% 的实质阈值，**一格判词都没改变**；判词的变化全部来自算法移植：

| workload | 压力 | 移植前 | 移植后 | 判词变化 |
|---|---:|---:|---:|---|
| scan | 2× | −3.2% | **±0** | 退化 → 无实质差异 |
| scan | 4× | −3.0% | −1.5% | 退化 → 有取舍 |
| session | 4× | −7.2% | −1.4% | 退化 → 有取舍 |
| session | 8× | +0.4% | +2.5% | 无实质差异 → 稳定获益 |
| shift | 2× | −3.0% | −0.9% | 退化 → 无实质差异 |
| shift | 4× | −0.9% | **+5.0%** | 有取舍 → 稳定获益 |
| shift | 8× | −1.2% | +1.8% | 有取舍 → 无实质差异 |
| explicit_scan | 2× | +38.6% | **+46.4%** | 稳定获益（更强） |
| explicit_scan | 4× | +6.9% | +12.7% | 稳定获益（更强） |
| session | 2× | −6.2% | −6.9% | 退化 → 退化（唯一仍退化的格） |

**移植前的 5 个退化格（scan/2×、scan/4×、session/2×、session/4×、shift/2×）现在只剩
session/2× 一个**，同时主场变强。

**一条被收回的旧结论**：先前报告称「低压退化的成因不是本实现的偏差，是分区规则本身」。
**这条不成立。** 移植前的 `_replace` 只看 `|T1|`、不计在用块，于是 `|T1| >= int(target_t1)` 在
低压下长期为假，victim 被路由进 T2——已经证明会被复用的那个分区。把在用块计进 `n1` 之后，
scan/2× 与 shift/2× 的自适应根本不再启动（B1、B2 命中都是 0），让步随之消失。

准确的说法是：**低压让步伴随 B1 主导的偏单向自适应**。当前 `session`/2× 重测中 B1 命中
中位数 222.5、B2 中位数 0；8/10 topology 的 B2 为 0，另两条分别为 9 和 93，不能再表述成
“B2 恒为 0”。移植前的实现因为缺 active 记账，把更多本不该启动自适应的格拖了进去。

同时被推翻的还有「`explicit_scan` 的收益来自双向 ghost 反馈」：移植后该格 ARC 全捕获而 LRU
只捕获一半，**B1、B2 命中都是 0、`target_t1` 全程为 0**——收益纯粹来自 T1/T2 分区本身。

ARC 现为默认策略，`lru` 保留为显式 recency 基线；session/2× 上仍有 10/10 的退化，使用该类 workload 时应显式选择 `lru` 并单独评估。

### 6.5 论文 workload + 本机条件：QuALITY（Figure 3，部分复现）

按论文的 QuALITY workload 与驱动跑，硬件与模型换成本机——**不与论文数字并列**。照做的是：
QuALITY v1.0.1 HTML-stripped 语料、`doc + " " + question` 模板、每窗口 512 请求、Zipf
exponent 1.0、每窗口原地重排文档热度、离线 batch=1、每请求输出 1 token、请求级 mean TTFT
为主延迟量。

本次主实验只比较 `lru/arc`，**没有论文用于隔离固定分区与自适应的 DBL 对照**；主命中指标
也是 oracle capture，不是论文的 block-query hit rate。因此本节只算 QuALITY 单 workload 的
项目侧对照，不算完整论文方法复现。

**3,072 条 = 论文原规模（6 窗口 × 512），未缩减。** 运行身份：`max_model_len=12288`
（24 条 prompt 超 8,192，最长 8,458；按「提上限而不是截断」处理）、`gpu_memory_utilization=0.9`。
两轮实测 KV 池 **4,147–4,148 块 = 66,352–66,368 token**，工作集 **133,769 块**，**压力
32.25–32.26×**——长文档 workload 在本机天然落在论文容量轴的高压端。两档策略在两轮中均
**抢占 0、prefill 恒等式残差 0**，同轮共享 token fingerprint 与物理 KV 容量。

| 策略 | 可复用前缀捕获率 ↑ | 实测 prefill tok/req ↓ | mean TTFT ↓ | p50 TTFT ↓ |
|---|---:|---:|---:|---:|
| LRU | 33.84%–33.85% | 4,119.5–4,119.8 | 313.55–313.63 ms | 307.77–308.49 ms |
| ARC | 37.67%–37.70% | 3,920.8–3,922.2 | 301.34–302.51 ms | 243.95–246.01 ms |
| ARC vs LRU | **+3.83–3.85 pp** | **−4.79%–−4.82%** | **−3.55%–−3.90%** | **−20.25%–−20.74%** |

捕获率指「无限缓存参考中本可复用的 token，有多少被实际缓存捕获」。

`lru → arc`：两轮内部配对的捕获率差均约 **+3.8 个百分点**，实测 prefill tok/req 均
约 −4.8%，mean 与 p50 TTFT 也同向下降。它支持在该目标负载中默认使用 ARC，但不是跨
workload / 压力的稳定获益判定。

AB（LRU→ARC）与 BA（ARC→LRU）两轮结果方向一致。两轮物理容量相差 1 块，capture、
prefill 与延迟均按各自轮内配对报告范围，不把它们伪装成完全相同。

本实验 batch=1、每请求输出 1 token、批与批不重叠，**完全没有排队**；TTFT 改善来自减少
实际 prefill，而不是缩短 queueing。prefill 减少不保证 TTFT 按比例变化，固定开销、缓存命中
后的 attention 和执行路径仍会影响延迟。

### 6.6 修复后重测：旧 mean TTFT 离群未复现

修复前产物曾出现 mean TTFT 与 p50 方向相反，并由 >1.2 s 的离群请求支配；其成因没有得到
确认。本次当前工作树的 AB/BA 两轮中没有 >1.2 s 请求，ARC 的 mean 与 p50 TTFT 都优于 LRU。
因此当前性能结论使用 §6.5 的新结果；旧离群现象只作为历史测量异常保留，不再代表当前实现。

### 6.7 移植前实现的历史结果（不描述当前代码）

以下数据由 2026-09-04 及之前的 ARC 实现产生，与 §6.2 的移植后实现**不等价**，保留仅供追溯，
**不得引用为当前性能**：

- 生产路径单点（`explicit_scan` / pressure 2、Qwen3-4B W8A8 + INT8 KV、KV 池 4,340 块、三次
  配对运行）：捕获率 50.0% → 96.3%，丢失 token −92.7%，实测 prefill −25.9%，TTFT p50 −2.8%
  （20.06 → 19.50 ms），p99 与吞吐不动；
- 移植后**未在该格复测**，因此「移植是否改变这一格的幅度」未知。

### 6.8 结论边界

**已测且可引用：**

- §6.4 的 CPU 矩阵每格 10 个独立访问拓扑，区间是**跨形状**的敏感度，不是置信区间——CPU 重放
  确定性，同一条 trace 重跑逐字节一致。单家族 workload（session / structural / explicit_scan）
  没有组顺序可打乱，其形状差异来自逐组参数抖动；
- §6.5 的 QuALITY 是**单格**：一套 workload、一个压力区间（32.25–32.26×）、AB/BA 两轮。
  两轮 capture、prefill 与 TTFT 方向一致；区间表示两次执行顺序结果，不是置信区间；
- ARC 把 capacity `c` 取作物理块总数，其前提是淘汰时刻绝大多数块都在缓存里。QuALITY 实测淘汰
  时刻 active 块远少于 4,147–4,148 块的物理池，**前提在该格成立**；
  active KV 更深的部署下必须重新验证，不能外推。

**未测，本轮空缺：**

- **论文 Figure 4（WikiQA）未取数**。语料抓取被叫停；代码已实现并有合成语料的入口测试，但
  没有在真实数据上跑过。后果是**论文容量轴的低压端本轮无覆盖**——QuALITY 落在高压端，
  补不上；
- **论文 Figure 5（Trace A）未取数**。运行参数已定（前缀 13,098 条、`max_model_len=25000`、
  warmup 6,083），CPU 全量重放（43,058 条）也未做。附带确认一处独立于本机硬件的复现缺口：
  Trace A 有 16 条请求超过 40,960 token 的模型位置上限，即便按作者 `Qwen14B_wild` 的
  `max_model_len=25000` 也有 36 条装不下，**作者那一轮同样不可能跑完整条 trace**；
- **论文 Figure 6（batch 轴）、Figure 7（分区时间序列）未做**。QuALITY 结果带有策略终态，
  但没有时间序列；
- **移植后的 ARC 未在 `explicit_scan` / pressure 2 的 GPU 格复测**（§6.7）；
- **CPU 矩阵判为退化的格未上真机**，「ARC 在 session/2× 这类格上在 4B 真机会退化多少」未测；
- **小规模真实 KV/logits 数值对照未做**。当前 GPU 证据只证明记账自洽（prefill 恒等式、抢占
  计数），不证明 payload/scale 的数值一致性；
- 性能表固定关 PagedEviction 与投机解码，组合路径只有正确性用例，没有组合性能数据；
- CPU 矩阵的 workload 是合成 trace，不代表真实在线到达分布；复用的时间尺度是人为设定的。

## 7. 质量与正确性

### 7.1 日常 PPL 质量门禁

日常量化质量观测使用固定的 WikiText-2 raw test，而不是 C-Eval/GSM8K。语料为
`Salesforce/wikitext` 的 `wikitext-2-raw-v1` / `test`；固定文件
`tests/benchmarks/wikitext2_test.raw.txt` 的 SHA256 是
`173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`。worker 将全文以
`tokenizer.encode(raw_text, add_special_tokens=False)` 编为一个连续 stream：不插 BOS/EOS，不套
chat template，不生成文本，也不调用 sampler。

每个 window 的 logits 第 `i` 行预测 token `i+1`；首窗计分 `[1, end)`，后续滑窗只计最后
`stride` 个 target。NLL 在 FP32 的 cross entropy 中逐块计算并以 Python float 累计，最终使用全局
`sum_nll / num_scored_tokens`，不平均各 window 的 PPL。固定协议为 `context_length=2048`、
`stride=512`、`cache_chunk_size=256`、`enforce_eager=True`；`cache_aware` 强制调用
`forward_logits_chunked()`，后续 chunk 回读分页 KV。

在 RTX 4070 SUPER 12 GB、Qwen3-4B、299,078 tokenizer tokens、582 windows 上的完整四配置
cache-aware 结果如下。每项 JSON 和 manifest 位于本地 ignored 的 `data/ppl/`，文件名对应表中
配置的 `*-cache-aware-full.{json,manifest.json}`：

| 配置 | mean NLL | PPL | 配对 reference | Δmean NLL | PPL ratio |
|---|---:|---:|---|---:|---:|
| FP16 权重 + FP16 KV | 2.428460 | 11.341404 | — | — | — |
| W8A8 权重 + FP16 KV | 2.423051 | 11.280226 | FP16 + FP16 KV | −0.005409 | 0.994606 |
| W8A8 权重 + INT8 KV | 2.424764 | 11.299559 | W8A8 + FP16 KV | +0.001712 | 1.001714 |
| W8A8 权重 + FP8 KV | 2.425828 | 11.311589 | W8A8 + FP16 KV | +0.002776 | 1.002780 |

同一 FP16 格重跑一次的 Δmean NLL、ΔPPL 均为 0。64K-token profile 保留了 W8A8 的三种 KV
配置排序（FP16 KV < INT8 KV < FP8 KV）；16K profile 将 INT8 KV 排到 W8A8 FP16 KV 之前，未保留
完整 split 排序，故不能作日常 regression profile。当前证据只足以报告指标，尚未校准阻断阈值。

PPL 只测平均 next-token distribution 变化，不能换算 task accuracy，更不能作为 active eviction
质量证据：`forward_logits_chunked()` 不进入 scheduler 的 CRITICAL pressure 状态机，不证明
`evicted_blocks > 0`。真实 active eviction 的质量证据仍是
`tests/benchmarks/eviction_retention.py`，它必须同时报告 reclaim telemetry 与 retention 结果。

### 7.2 按需 task validation（历史）

完整 C-Eval（1,346 题）与 GSM8K（1,319 题）的历史评测使用 CUDA Graph、seed 0；它们保留为
按需 task validation，不再是每次量化回归的默认门禁：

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

## 8. 结论边界

- 仅覆盖 Qwen3-4B 与一张 RTX 4070 SUPER 12 GB，不能外推到其它 GPU 或模型；
- 开环 goodput 的驱动线程与 `engine.step()` 同线程，请求只能在 scheduler 迭代边界入场；
  这段延迟已计入 TTFT（与 vLLM async engine 同口径），但驱动本身的开销未与引擎分离；
- serving workload 以固定长度 synthetic 请求为主，不代表真实在线到达分布；
- 「SLO 最大并发」是否等于 KV 容量取决于哪种资源先饱和，必须对照瓶颈遥测判读；本报告
  §3 两条 workload 的上限都由 TTFT 决定，不是 KV 容量的度量；
- kernel 加速、KV 容量和端到端吞吐是三个不同层级，不应互相替代；
- 不同 `max_num_seqs`、`max_num_batched_tokens`、CUDA graph 状态、KV block size 或运行批次的
  绝对容量不可横向拼表——后两个旋钮会经启动 profiling 的 activation 峰值改变 KV 池大小；
- 部分微基准只有少量重复，个位数百分比差异应按噪声读取；
- §3.2/§3.3/§3.5 三张表的全部九行来自 §4.5 之后的同一批运行，每格 2 次重复（§3.1 口径是
  2–3 次）。跨轮可信度的依据是对照线逐格复现：短请求 W8A8 上限 21、c=21 输出 1,163.7 对
  1,161.7 tok/s；长请求 W8A8 上限 7、失败格 8（2,143.0 对 2,143 ms）；开环 FP16 基线
  1..<2、2 req/s 达成率 96.9% 对 96.9%。长请求的"最大抢占/最大重算 token"两列是沿阶梯累积的
  峰值，本轮阶梯只扫到并发 12，与扫得更高的历史运行不可直接比；
- §4.2 的 kernel 表整表为修复前数据，不与 §4.1 并列；
- §5.2 的 8K 主实验只覆盖单波闭环 workload，尚未验证持续到达/open-loop 压力或更长 decode；
- 当前实现没有可报告的 long-context quality-loss 样本，不能用旧固定预算实现的 GSM8K 或 needle
  结果替代；
- 驱逐与 CUDA graph decode 的组合没有测试覆盖；当前 8K 结论在 eager 下取得；
- §6 的原始 JSON 与 manifest 在本地 `data/prefix_cache/`（按 `.gitignore` 不入库）。
  **移植后**（§6.2 起）的产物：CPU 全矩阵 `cpu_matrix_p4.json`、用于分离模拟器效应的
  「旧算法 + 新模拟器」对照 `cpu_matrix_p4_oldarc.json`、QuALITY 的当前 AB/BA 两轮
  `paper_reproduction/paper_quality_stable_{ab,ba}.json`。
  **移植前**（§6.3、§6.7）的产物：`cpu_matrix.json`、4B 三次配对 `phase5_4b_run{1,2,3}.json`、
  探路运行 `scout_4b_lru.json`、Qwen3-0.6B 27 格扫描 `gate2_arc_qwen3_0.6b.json`。后者的
  scan/2× 一格三档策略 KV 容量分别为 1,589 / 1,584 / 2,099 块，跑的不是同一条 trace，
  **该格作废**（指纹校验会自动判出这种格）。两批产物由**不同的 ARC 实现**产生，不可混读；
- 历史原始 JSON、manifest、日志和旧入口已经清理，本报告保留数字与方法边界，但不构成当前
  工作树的可复现 benchmark 声明。本轮（§4.5 之后）的原始 JSON、manifest 与日志在本地
  `logs/bench-2026-09-03/`，历史 task validation 在 `data/quality-eval-local/`，§7.1 的 PPL
  JSON 与 manifest 在 `data/ppl/`；三个目录均按 `.gitignore` 不入库。

## 9. 验证

当前实现可通过以下命令验证：

```bash
uv sync --extra dev
uv run python -m compileall -q myvllm operators tests/benchmarks/ppl_eval.py
uv run pytest tests/benchmarks/test_ppl_eval.py -q
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```
