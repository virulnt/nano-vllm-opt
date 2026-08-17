# nano-vllm-opt 优化报告

> **结论：** 本项目在 RTX 4070 SUPER 12 GB 上围绕 Qwen3-4B 完成 W8A8 推理、
> scale-only INT8/FP8 KV Cache、融合 paged attention 与页级 KV 驱逐。W8A8 在实测的两条
> workload 上都是净赢（SLO 并发上限 8→21 与 3→7，开环 goodput 至少 3×）；8-bit KV 的**并发
> 上限**收益只在开环压测下兑现（goodput 6..<8 → 10..<11 req/s，靠消掉 W8A8 在阵发下的抢占），
> 闭环两条 workload 的 SLO 上限只与 W8A8 持平——那里的约束是单步 token 预算和预填充延迟，
> 不是 KV 容量；但闭环的**吞吐**是动的，同一上限并发下 INT8 KV 反超 W8A8（短 1,347.7 对
> 1,163.7、长 293.5 对 232.6 tok/s）。**同一份代码在不同压测方式、不同指标上给出不同结论，
> 这本身就是结果的一部分。** 不能把容量倍数直接当作 serving 收益，也不能只报一个指标。
> 这些数字都建立在 §4.1–§4.5 的 kernel 修复之上：§4.1 修复前 8-bit KV 在三套压测里都是净损。
> Prefix Cache 侧（§6，Qwen3-0.6B 上的独立实验）是同一个模式的又一例：把隐式 FIFO 换成
> 「纯空块优先 + 严格 LRU」在 4× cache pressure 下把重复 prefill 从 50,624 token 清零，
> 再换成 ARC 又在 LRU 真正失效的中压档收回 35%–41%——但**这些收益一个都没有传导到 TTFT**，
> 因为隔离前缀淘汰所需的低负载恰恰消掉了排队。因果链的前半段成立、后半段在本配置下
> 不可观测，两件事必须一起报。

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
给定预算内。驱逐是有损的，保留哪一页由评分策略决定，其精度代价见 §5.3。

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

### 3.5 开环 goodput（512+256，Interactive 档，泊松到达）

上面两节是闭环定并发压测，没有"请求速率"这一维。这里用 `tests/benchmarks/bench_goodput.py`
按泊松到达率开环加压：每格提交 160 个请求、按到达顺序裁掉前 32 个爬坡样本，逐请求判定
TTFT ≤ 500 ms 且平均 ITL ≤ 30 ms，goodput 取达成率仍不低于 99% 的最高有效到达率。TTFT 的
起点是**计划到达时刻**，因此包含等待 scheduler 迭代边界的入场排队——那是迭代级调度的固有
性质，不是测量误差。

| 配置 | Goodput（达成率 ≥99%） | 首个失败到达率的达成率 | 该点 TTFT p99 | 该点 ITL p50 | 该点抢占 | 该点判定 |
|---|---|---:|---:|---:|---:|---|
| FP16 权重 + FP16 KV | **1..<2 req/s** | 2 req/s → 96.9% | 851.4 ms | 24.1 ms | 6 | `kv_bound` |
| W8A8-INT8 权重 + FP16 KV | **6..<8 req/s** | 8 req/s → 96.1% | 760.4 ms | 25.1 ms | 5 | `kv_bound` |
| W8A8-INT8 权重 + INT8 KV | **10..<11 req/s** | 11 req/s → 88.3% | 816.7 ms | 24.7 ms | 0 | `unsaturated` |

三行全部来自 §4.5 之后的同一次运行（阶梯 1,2,3,4,6,8,9,10,11,12 req/s）。前两行逐格复现了
§4.1 之后那次运行：FP16 基线仍是 1..<2、2 req/s 达成率 96.9%；W8A8 对照线仍是 6..<8、
8 req/s 达成率 96.1% 对 95.3%、判定同为 `kv_bound`。**对照线不动而 INT8 KV 那行从 8..<9 移到
10..<11**，因此这次移动来自 §4.2–§4.5 的 decode 修复，不是机器漂移。

完成速率的封顶随之抬高：FP16 基线约 2.2 req/s，W8A8 + FP16 KV 约 6.4 req/s，
W8A8 + INT8 KV 约 7.8 req/s（§4.1 之后那次是 6.3–6.8）。INT8 KV 的首个 `queue_unbounded`
格推到 12 req/s；11 req/s 那格判定仍是 `unsaturated`、零抢占，失败原因是入场排队推高 TTFT，
**不是 KV**。

开环揭示了两件闭环看不到的事：

**一、FP16 基线在开环下是真正的 KV-bound。** 闭环里它的 SLO 上限那格判定为 `unsaturated`
（§3.2），因为整波请求在 t=0 一次提交、KV 占用只到 57%。开环下泊松到达的阵发让驻留请求数
超过池容量：2 req/s 即出现 5 次抢占，3 req/s 起 60 次抢占、TTFT p99 涨到 10.7 s、完成速率
封顶 2.2 req/s。**同一套权重与 KV 配置，压测方式换掉之后瓶颈判定就变了**——这正是不能拿闭环
读数外推线上行为的直接证据。

**二、开环是三套压测里唯一让 8-bit KV 的容量兑现的一套。** 8 req/s 那格两级同样完成约
5.88 req/s，但 W8A8 的 fp16 KV 池已经被阵发挤爆：6 次抢占、判定 `kv_bound`、TTFT p99
715.6 ms，达成率跌到 95.3%；INT8 KV 在同一格零抢占、判定 `unsaturated`、TTFT p99 只有
104.6 ms，达成率 100%。它的失败点在 9 req/s，且失败原因**仍不是 KV**（那一格也是零抢占、
`unsaturated`）——到那里 offered 负载已超过系统约 6.2 req/s 的完成上限，队列本身在增长。

也就是说：闭环里 8-bit KV 的容量优势被 token 预算和预填充挡在门外（§3.2/§3.3 上限都与
W8A8 持平），开环里它换来了 W8A8 拿不到的那一格。

**三、§4.2–§4.5 之后，"8-bit KV 用解码变慢换容量"这条不再成立。** §4.1 之后那次运行里
8 req/s 的 ITL p50 是 26.1（INT8 KV）对 25.0 ms（W8A8 + FP16 KV），解码略慢是当时的定论。
本次同口径重测下 INT8 KV 在**每一个到达率上 ITL 都更低**：

| 到达率 req/s | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| W8A8 + INT8 KV | 11.5 | 12.2 | 13.8 | 16.1 | **18.9** |
| W8A8 + FP16 KV | 13.0 | 13.7 | 16.5 | 20.3 | 25.1 |

1–6 req/s 两条线都是零抢占，所以这个差是纯解码速度而不是 KV 容量的间接效果，与 §4.5 末尾
按唯一 KV 字节折算的 0.545–0.564 比值一致。8 req/s 那格 FP16 KV 已有 5 次抢占，其 ITL 还含
重算成本，不宜单独引用。

闭环同向：§3.2/§3.3 已按同一轮代码重跑，短请求 c=21 的稳态 TPOT 是 13.7（INT8 KV）对
16.2 ms（W8A8 + FP16 KV），长请求 c=7 是 16.5 对 23.0 ms，输出吞吐也分别反超
（1,347.7 对 1,163.7、293.5 对 232.6 tok/s）。三套压测在这一点上给出同一个方向。

### 3.6 可支持的结论

- W8A8 是三套压测下都成立的净赢项：闭环 SLO 并发上限 8→21（短）与 3→7（长），开环 goodput
  <2 → 6..<8 req/s（至少 3 倍），KV 容量同时扩大约 3.3 倍。
- 8-bit KV 的**并发上限**收益只在开环下兑现：goodput 6..<8 → 10..<11 req/s，靠的是在
  8 req/s 那格把 W8A8 的 5 次抢占消到 0，并把完成速率上限从约 6.4 抬到约 7.8 req/s。闭环两条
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
- §3.2/§3.3 是闭环定并发读数，不是 goodput；开环 goodput 见 §3.5。两者对同一配置可能给出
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

## 5. 页级驱逐

### 5.1 决策开销

`kvcache_block_size=16` 时，融合评分只 gather `score_sum` 并排序；rescan 对照需要回读、
反量化并重算候选 KV。

| 候选页数 | Fused | Rescan | 加速比 |
|---:|---:|---:|---:|
| 4 | 29.2 µs | 198.6 µs | 6.8× |
| 12 | 29.6 µs | 996.3 µs | 33.7× |
| 28 | 28.9 µs | 2,436.4 µs | 84.4× |

### 5.2 长上下文 serving 的饱和点

§3 两条 workload 的上限都由 TTFT 决定，测不到驱逐。8K 输入才让 KV 重新成为约束资源：
W8A8 + INT8 KV 下 KV 池 4,350 块，单序列 8,448 token 占 528 块，理论只装得下 8 条。

闭环定并发，8192 输入 + 256 输出，eager，每格 1 次：

| 并发 | 关驱逐 KV | 并行 seq | 输出 tok/s | TTFT p99 | +Score KV | 并行 seq | 输出 tok/s | TTFT p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.49 | 4 | 138.8 | 3.03 s | 0.21 | 4 | 167.4 | 2.95 s |
| 8 | 0.97 | 8 | 169.1 | 6.23 s | 0.33 | 8 | 214.5 | 6.00 s |
| 12 | 0.97 | 8 | 157.4 | 15.16 s | 0.44 | 12 | 235.6 | 9.10 s |
| 16 | 0.97 | 8 | 168.8 | 18.39 s | 0.56 | 16 | 247.3 | 12.27 s |
| 20 | 0.97 | 8 | 161.8 | 27.28 s | 0.68 | 20 | 252.9 | 15.57 s |

驱逐预算 2,048 token、recent window 32，单序列常驻从 528 块降到 129 块（预算 128 块加一个
未封闭尾块）。关驱逐时 KV 在并发 8 打满，此后并行 seq 数钉死在 8，多出的请求只能排队，吞吐
在 169 tok/s 封顶而 TTFT p99 一路涨到 27.3 s；开驱逐后并发 20 时 20 条仍全部常驻、KV 利用率
只有 0.68，本轮阶梯没有扫到新的饱和点。并发 20 上吞吐 +56%、TTFT p99 −43%。

两点必须分开读：

- 同并发 8 的 TPOT 从 43.9 ms 降到 34.1 ms，此时两档并行度相同，收益来自 attention 读长度
  从 8,448 token 缩到约 2,100；并发 12 以上 TPOT 回升是并行度从 8 涨到 20 的结果，不是驱逐
  让单个 decode token 更贵。
- 全程 `preemptions = 0`。该调度器的 KV 饱和表现为入场阻塞——`can_allocate` 直接拒绝装不下的
  新序列，代价转成排队 TTFT，而不是抢占后重算。用抢占或重算 token 计数衡量驱逐收益，在这条
  workload 上测不到任何东西。

在这个固定输出长度（256 token）的 serving workload 中，`oldest` 与 `score` 每格的
`evicted_blocks` 完全相同（1,596 / 3,192 / 4,788 / 6,384 / 7,980）：驱逐**数量**由预算决定，
策略只决定驱逐**哪一块**。这个结论不外推到会因策略改变生成长度的质量 workload。

### 5.3 驱逐的精度代价与策略差异

GSM8K 全量 1,319 题，W8A8 + INT8 KV，eager，seed 0，同一批次。GSM8K 单条序列约 1,200 token，
用 §5.2 的 2,048 预算一次都不会触发驱逐，因此按**保留比例**而非绝对预算对齐：预算 256 token、
recent window 8，保留约 20%，与 §5.2 的 129/528 = 24% 同量级。

| 档 | exact match | 逐出块 | 回收块 | 撞 `max_tokens` 的题数 |
|---|---:|---:|---:|---:|
| 关驱逐 | 88.9% | — | — | 0 |
| Oldest（滑动窗口） | 2.2% | 84,099 | 76,811 | 569 |
| Score（融合打分） | 67.7% | 82,193 | 77,882 | 456 |

两档的累计驱逐/回收块数不同，是因为保留策略改变了生成长度：滑动窗口在解码期把题干本身滑出
保留窗，模型失去问题后更多请求持续生成到上限（1,319 题中 569 题撞 `max_tokens`），准确率塌到
2.2%；按注意力累计分数保留则守住 67.7%。因此这张质量表不能据累计块数宣称两种策略系统层等价；
只有在 §5.2 的固定输出长度 workload 中，驱逐数量才由预算单独决定。

同时，驱逐不是无损的：即使用打分策略，20% 保留率仍比不驱逐低 21.2 个百分点。

边界：GSM8K 的上下文全部相关且题干位于 prompt 末尾，对驱逐是较苛刻的形状；8K 长文档场景的
真实精度代价没有测，不能用这张表外推。三档为单次运行，未做重复；关驱逐档的 88.9% 与 §6 历史
表中同配置的 89.2%（Triton backend、CUDA graph）相差 0.3 个百分点，作为跨轮一致性的旁证。

## 6. Prefix Cache 替换策略

`BlockManager` 原本的空闲块复用是隐式 FIFO（`legacy`）。本节把它抽成可插拔策略并加了两档：
`lru`（严格 last-access，**现为默认**）与 `arc`（Adaptive Replacement Cache，Megiddo & Modha,
FAST'03）。三档都是 **label-free** 的——只看 block 元数据与访问历史，不需要上游按请求打
workload 标签。实现与两类淘汰的边界见 `myvllm/engine/prefix_cache.py`：它只管
`ref_count == 0` 的空闲块（无损，丢的是重算机会），与 §5 的 PagedEviction（active KV，有损）
不共享 victim 分数。

### 6.1 测量口径

模型 Qwen3-0.6B、FP16 KV、`gpu_memory_utilization=0.5`（实测 KV 池约 2,119 块 × 16
token）、`enforce_eager`、关 PagedEviction、关投机。**不是 Qwen3-4B**：被测对象是主机侧的块
生命周期与替换顺序，与模型无关，小模型让同一压力档下的 trace 能在可接受时间内跑完；绝对
延迟数字因此不能与 §3 横向拼读。

自变量是 **cache pressure = 前缀工作集块数 / 可用 KV 块数**，通过**提高同一 60 s 窗口内不同
前缀的到达密度**实现，不靠拉高并发——每条请求 `ignore_eos` + 16 个输出 token，写完即结束。
27 格全部 `preemptions = 0`、`recomputed_prefill_tokens = 0`，最大入场延迟未超单步最长墙钟的
2 倍，即测到的是 prefix replacement 而不是 active memory pressure。

trace 只构造**访问模式**，不带任何算法可见的标签：`scan`（热点 + 大量一次性前缀污染）、
`session`（多轮会话，复用间隔 8 s）、`shift`（前半段会话主导、后半段结构复用主导）。

只报命中率无法区分「天生第一次出现、永不可能命中」和「本可命中却被淘汰」，因此每格都带离线
oracle 对照（`tests/benchmarks/prefix_trace.py`，块对齐 + 链式哈希 + 尾块不共享 + 首次失配
断链，并由 CPU 用例钉住它与 `BlockManager` 的命中判定逐条一致）：

```
LostReuseTokens = Σ (OracleReuse - ActualHit)     # 因淘汰导致的重复 prefill
EvictionPolicy → LostReuseTokens → 额外 prefill token → TTFT
```

### 6.2 legacy → lru：纯空块优先

`lru` 相对 `legacy` 的第一条行为差异不是排序键，而是「`hash == -1` 的纯空块永远优先被分配」
——覆盖一个从没进过缓存的空块没有任何 miss 代价。丢失 token（越低越好）：

| trace | pressure | legacy | lru | 降幅 |
|---|---:|---:|---:|---:|
| scan | 4 | 50,624 | **0** | +100% |
| shift | 4 | 61,072 | 53,488 | +12.4% |
| session | 4 | 206,176 | 198,688 | +3.6% |
| scan / session / shift | 8 | 169,216 / 477,568 / 170,688 | 165,904 / 475,520 / 166,976 | +0.4%–+2.2% |

pressure ≤ 2 三档都是 100% 捕获，无差别。**默认策略因此从 `legacy` 改为 `lru`**：它在有差异
的格上从不劣化，且 scan/4x 一格就把重复 prefill 清零。

### 6.3 lru → arc

| trace | pressure | LRU 捕获率 | ARC 捕获率 | LRU 丢失tok | ARC 丢失tok | 丢失量降幅 |
|---|---:|---:|---:|---:|---:|---:|
| session | 4 | 18.6% | **52.3%** | 198,688 | 116,432 | **+41.4%** |
| shift | 4 | 82.8% | **88.8%** | 53,488 | 34,720 | **+35.1%** |
| session | 8 | 2.6% | 7.5% | 475,520 | 451,648 | +5.0% |
| scan | 8 | 68.2% | 66.1% | 165,904 | 177,232 | −6.8% |
| shift | 8 | 73.1% | 67.9% | 166,976 | 199,424 | −19.4% |
| scan | 2 / 4 | 100% | 96.1% / 94.7% | 0 | 4,992 / 13,808 | 让步 |
| session / shift | 2 | 100% | 92.8% / 97.0% | 0 | 8,816 / 4,608 | 让步 |

形态是一个**有方向的取舍**，不是普遍改进：

- LRU 真正失效的中压档（4x），ARC 收回 35%–41% 的重复 prefill。session/4x 的捕获率从 18.6%
  抬到 52.3%，是本节最大的单点收益；
- LRU 已经满分的低压档，ARC 让出 4,608–13,808 token（捕获率 92.8%–97.0%）。这是分区替换的
  固有代价：T2 保护了已经不会再被复用的内容，而 `p` 的负反馈只有在被淘汰的 T2 内容重新出现
  时才触发，这些 trace 里它很少发生；
- 8x 高压档 scan 与 shift 反而劣化 6.8%/19.4%：池小到谁都留不住时，分区本身成了额外约束。

机制指标佐证收益来源而不只是结果（`FreeBlockQueue.stats()`）：

| trace | pressure | target_t1 | T1 / T2 | B1命中 / B2命中 |
|---|---:|---:|---:|---:|
| session | 4 | 468 | 463 / 1,654 | 5,345 / 1,932 |
| shift | 4 | 683 | 658 / 1,459 | 1,606 / 564 |
| session | 8 | 0 | 177 / 1,939 | 1,768 / 2,315 |
| scan / session / shift | 2 | 288–599 | — | 288–551 / **0** |

2x 档 B2 命中恒为 0，自适应只有「推高 recency 份额」一个方向；4x/8x 双向都在动。这与「低压
让步、中压获益」的结果一致。

### 6.4 收益没有传导到 TTFT

同一批格次的 TTFT p50 全部落在 15–18 ms，策略间差异 ±10% 且**不跟随丢失量变化**：
session/4x 的重复 prefill 降了 41.4%，TTFT p50 是 16.7 ms 对 16.5 ms；三档策略的输出吞吐在
每一格上都相同到 0.1 tok/s（如 session/4x 均为 322.9）。

原因是实验设计本身：为了把 prefix replacement 与 active memory pressure 分开，负载被刻意压
到不触发抢占的水平，于是**没有排队可以被缩短**；而 Qwen3-0.6B 上一条 200–320 token 的
prefill 只有毫秒量级，每请求省下的约 50 个 prefill token 撼不动 16 ms 的 TTFT。

因果链的**前半段（策略 → LostReuseTokens → 实际 prefill token）是实测成立的**，后半段在本
配置下不可观测。要看到 TTFT 收益需要系统接近饱和，但那会引入抢占并污染前缀实验——这两个目标
在同一次运行里冲突，本轮选择了前者。

### 6.5 结论边界

- **全部格次为单次运行**，未做重复。同一 trace 的复用结构与 seed 无关（seed 只换 token 取值），
  但引擎侧的时序不是确定性的；个位数百分比差异应按噪声读；
- 模型是 Qwen3-0.6B 而非 §1–§5 的 Qwen3-4B，绝对延迟与吞吐不可与前文横向拼读；
- workload 是合成 trace（多轮回复由离线预生成的 token 拼成，不用模型真实输出），不代表真实
  在线到达分布；复用的时间尺度（0.5 s / 8 s）是人为设定的；
- 性能表固定关 PagedEviction 与投机解码，组合路径只有正确性用例，没有组合性能数据；
- ARC 把论文的 capacity `c` 取作物理块总数，其前提是淘汰时刻绝大多数块都在缓存里。本轮实测
  淘汰时刻的在用块数均值 38–200、峰值 224–338，相对 2,119 块的池只占 2%–9%，**前提成立**；
  active KV 更深的部署下该前提要重新验证，不能外推；
- ARC 的 ghost 命中在 insert 时检测（块带着 hash 回到空闲池时），反馈滞后一整个
  「miss → 重算 → 请求结束」周期；lookup-time 检测未实现，其影响未测；
- 纯 CPU 重放（`tests/benchmarks/prefix_sim.py`）方向与 GPU 一致但幅度偏保守：它预测
  session/4x +26.2%、shift/4x +16.6%，实测为 +41.4%/+35.1%；对高压劣化的预测也偏轻
  （scan/8x 预测 +0.3%，实测 −6.8%）。它可用于筛选，不能替代端到端测量。

## 7. 质量与正确性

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
- §5.2 的 8K 阶梯每格只跑 1 次，个位数百分比差异按噪声读取；开驱逐档在本轮最高并发 20 仍未
  饱和，其新的饱和点没有测；
- §5.2 与 §5.3 是两套驱逐参数（2,048/窗口 32 对 256/窗口 8），只有保留比例可比，绝对预算不可
  横向拼读；§5.3 用 GSM8K 作长上下文代价的代用测试，长文档场景未测；
- 驱逐与 CUDA graph decode 的组合没有测试覆盖，本报告全部驱逐数据在 eager 下取得；
- §6 的 Prefix Cache 数据来自单次 27 格扫描，原始 JSON 与 manifest 在本地
  `data/prefix_cache/gate2_arc_qwen3_0.6b.json`（按 `.gitignore` 不入库）；
- 历史原始 JSON、manifest、日志和旧入口已经清理，本报告保留数字与方法边界，但不构成当前
  工作树的可复现 benchmark 声明。本轮（§4.5 之后）的原始 JSON、manifest 与日志在本地
  `logs/bench-2026-09-03/`，§5.3 的三档质量结果在本地 `data/quality-eval-local/`；两个目录
  按 `.gitignore` 均不入库。

## 9. 验证

当前实现可通过以下命令验证：

```bash
uv sync --extra dev
uv run python -m compileall -q myvllm operators
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```
