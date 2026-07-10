# nano-vllm-opt 优化报告

> **结论：** 本项目在 RTX 4070 SUPER 12 GB 上围绕 Qwen3-4B 完成 W8A8 推理、
> scale-only INT8/FP8 KV Cache、融合 paged attention 与页级 KV 驱逐。Serving 已切换至
> open-loop 的 request-level 协议，旧 serving 数字和由它们导出的端到端结论均已删除，待按新
> 多-seed 协议重测。KV 容量倍数、kernel microbenchmark 与 serving 收益是不同层级，不能互换。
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

### 2.4 Qwen3.5 混合状态抢占恢复

Qwen3.5 是 hybrid 模型（8 层 full-attention + 24 层 Gated DeltaNet），被抢占的请求需要同时
保住分页 KV 与 GDN 的 conv/recurrent state。`preemption_recovery="hybrid_swap"` 把两者作为
同一个 generation、同一个 token boundary 的 checkpoint 异步换出到 pinned host memory，恢复
时两个分量的 H2D completion 都到达后才重新可调度。KV 与 GDN 共用显式字节预算内的 pinned
页池，不再按 checkpoint 上限额外预留 GDN 副本。它是 Level 2 抢占的另一条恢复路径，与
§2.3 的 active eviction 不是同一条线；实测与边界见 §7。

同一个「GDN state 无法从中途起算」的约束也决定了 Qwen3.5 的前缀复用形态：跳过的 token 必须
有一份覆盖到该位置的 state 快照，因此前缀命中被夹在「KV 全命中」与「检查点边界」之间。契约
与容量算术见 §6.9；该条线本轮只有主机侧记账证据，没有真机数字。

## 3. Serving 测量协议（待重测）

旧的 closed-loop 并发阶梯与有限请求 goodput 结果已随指标协议删除。本节不保留旧表、旧数字或由它们推导的端到端结论；历史证据由版本控制与实施计划保存，不能换名写入新 schema。

### 3.1 当前契约

唯一入口是 `tests/benchmarks/bench_serving.py`。每个 `(stage, offered rate, seed)` 在独立子进程中运行连续的 engine warmup → traffic warmup → measurement → drain 会话。traffic warmup 和 measurement 从同一个泊松到达过程采样，measurement cohort 由计划到达时刻归属；drain 停止新到达，但继续追踪该 cohort 至完成或 timeout。

- TTFT 从计划到达到首 token 可见时刻计时；request TPOT 是同一请求首末 token 的平均间隔；E2E/TTLT 从计划到达至完成。
- token-level ITL 只取真实交付事件的相邻时刻。同一步的多 token 记录同一可见时刻与 burst/chunk size，绝不均匀插值。
- offered、admitted、completed、request goodput 与 output throughput 使用各自的事件计数，measurement duration 是共同分母。completed 与 output 只统计 measurement window 内的真实事件；drain 的完成仍参与 E2E 和 SLO，不混入窗口吞吐。
- 联合 SLO 逐请求判定：短 workload（512+256）为 TTFT ≤500 ms、request TPOT ≤30 ms，长 workload（4096+256）为 2000 ms、100 ms，目标达成率为 99%。单 token 请求只判 TTFT；timeout、未首 token 与未完成请求留在分母并失败。
- 每个 rate 保存 request records、nearest-rank p50/p95/p99、Wilson 95% interval，以及 queue、KV utilization、preemption、recomputed prefill token 与 step 时长时间序列。

### 3.2 结果发布门槛

当前没有可引用的 serving headline。quick scan 只用于定位边界；正式 confirmation 至少 3 个 seed、每个 seed 至少 100 条 measurement 请求、聚合至少 1,000 条且每 seed measurement duration 不少于 120 s。满足门槛后才报告“有限测量窗口内最高确认 SLO 通过到达率”；若未测到失败点，只能报告最高已测通过 rate，不能外推右边界。

完整结果必须随 JSON 与 manifest 落盘，并列出 duration、seed、样本数、TTFT/request TPOT/E2E/ITL 的 p50/p95/p99、五种速率、timeout、SLO attainment/Wilson interval 及 queue/KV/preemption/recompute 压力证据。它是单卡有限窗口 benchmark，不是生产长期稳定性承诺或 MLPerf 合规声明。

## 4. 融合 decode 的算子归因

### 4.1 混批步里的量化 paged prefill kernel（已修复）

一次混批异常的 kernel 归因（`torch.profiler`，Qwen3-4B、36 层、12 条驻留序列、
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
`num_splits=1` 的单核入口，口径更保守，可比的是同表内的前后比值；它不替代新的 serving 重测。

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
后者已由 §4.5 的 ncu 实测否定。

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
否定了它**。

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

### 4.7 Qwen3.5 GDN decode frontend 融合

把 GDN decode 的前半段——按 slot 读 persistent conv state、W=4 移位、depthwise 卷积、SiLU、
切成连续 grouped Q/K/V——收进一个 CUDA kernel（`gdn_decode_frontend_backend="cuda"`，默认关闭）。
FLA recurrence、Q/K L2Norm、beta/decay 与既有 FP8 producer fusion 都不在这条改动里。
结果与 manifest 落 `data/gdn-decode-frontend/`。

**先修一个既有缺陷。** `ModelRunner.run_model` 原本按最近 bucket 取图，只覆盖 `graph_vars`
的前 `bs` 行；GDN 层随后对**全部** bucket 行 `index_copy_` 写回 conv/recurrent state，于是
`[bs, bucket)` 这些 padding 行把用陈旧 token 算出的结果写进它们携带的旧 slot。真实单层 +
真实 `HybridStatePool` 的多步回放复现（batch 3 → bucket 4，padding 行携带受害请求的 slot 5）
显示该 slot 的两份 state 双双被改写；`graph_vars["state_slots"]` 初值是 `arange(max_bs)`，
首轮 padding 行天然指向活跃 slot。修法是所有 hybrid decode 只回放精确 bucket，没有就 eager；
非 hybrid 模型的 padded graph 语义不变。**下面所有对照都建立在这个修复之后**，收益不含它。

**数值不是近似替换。** BF16 与 BF16 的乘积在 FP32 内精确，因此 kernel 的 FMA 链与独立
oracle 的「先乘后加」只在单个乘积溢出 FP32（|x·w| > 3.4e38，超出 BF16 activation 的动态范围）
时才分歧，实测该分歧集合被溢出通道严格包含。删掉 Q/K 的 `repeat_interleave` 同样不引入变化：
FLA 的 grouped-head 路径与显式复制在 B≤32、256 步 rollout 下逐位相同。实际对拍结果：

| 比较 | 结果 |
|---|---|
| kernel 输出 vs 独立 oracle（B=1..64，shuffled + contiguous slots，含非 128 倍数尾块） | 逐位一致，conv state 逐位一致，未参与 slot 不变 |
| kernel 的 NaN/Inf/极小/极大输入 vs oracle | 位置分类与符号逐元素一致 |
| 整层输出 + conv state + recurrent state，cuda vs unfused（eager） | 逐位一致（B=1/2/4） |
| 整层**精确 bucket CUDA graph replay** vs unfused eager（三轮换 slot） | 逐位一致 |
| 256 步 rollout（batch 2/3/4 交替、slot 每步重排） | 每一步最大绝对误差 **0** |
| 真实 Qwen3.5-4B 贪心解码，BF16 / W8A8-FP8 / W8A8-INT8 | 逐 token 相同 |
| host 检查点层与 `hybrid_swap` 恢复配置（均 eager） | 逐 token 相同 |

`compute-sanitizer` 的 memcheck 与 racecheck 各 `0 errors`。profiler 证实非空 batch 恰好
**1 次 kernel launch**、之后没有 QKV 拷贝，空 batch 不 launch 也不写 state。

**frontend 微基准。** 四条臂消费同一份 history/projection/weight/slots，计时起点在 raw
projection 之后、终点在 conv state 已更新且 Q/K/V 已连续化之后，FLA 的隐藏 contiguous copy
计入臂内。一次采样顺序跑 24 层各自的 conv pool，下表是**每层**中位数（µs，shuffled slots，
20 warmup / 200 samples）：

| B | A0 现生产 eager | B 强 baseline eager | C 本实现 eager | A0 graph | A1 grouped graph | B graph | C graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.8 | 86.3 | 6.20 | 11.90 | 9.64 | 7.04 | **1.09** |
| 2 | 95.5 | 103.8 | 6.23 | 18.26 | 18.43 | 11.52 | **1.15** |
| 4 | 144.6 | 99.8 | 5.94 | 28.84 | 28.71 | 12.50 | **1.32** |
| 8 | 235.0 | 98.5 | 6.05 | 50.39 | 49.49 | 14.59 | **1.58** |
| 16 | 421.5 | 99.7 | 6.27 | 100.14 | 91.56 | 19.11 | **2.22** |
| 32 | 818.3 | 105.8 | 7.28 | 176.77 | 177.24 | 22.40 | **7.51** |
| 64 | 1575.3 | 102.9 | 19.37 | 345.09 | 345.37 | 36.74 | **19.54** |

强 baseline B 是 FLA 的 Triton `causal_conv1d_update(activation=None)` 加本仓库口径的 SiLU，
含 pool gather/scatter；用 `activation=None` 是因为 FLA 内置的 SiLU 直接吃掉一次中间舍入，
让 baseline 靠改数学变快，比出来的就不是同一个函数。A1 只去掉 `repeat_interleave`，与 A0
基本重合——**收益不来自去掉复制，来自 conv 的结构改写**。全矩阵（两种 slot pattern）C 相对
A0 降 90.9%–97.8%（graph）/ 90.6%–99.2%（eager），相对强 baseline B 降 46.3%–90.0%（graph）/
81.2%–94.3%（eager）。

**这张表的 L2 口径有偏。** 轮换 24 层是为了不让同一层的 state 与权重在采样之间一直驻留
L2，但真正被触碰的字节是 `层数 × (64 KiB 权重 + B × 160 KiB)`：B=1 约 5.4 MiB、B=8 约
31 MiB，都在 48 MiB L2 之内，只有 B≥16 才真正溢出。所以**小 B 档仍是 L2 驻留口径、绝对值
偏乐观**；四条臂同口径，跨臂比值不受影响，绝对带宽结论只在大 B 档成立。B=64 的 19.5 µs 与
该批次访存量（≈10 MiB）在 ~500 GB/s 下的 ~20 µs 下界同量级。

**整层口径。** 24 层各持独立权重与 state（单层四个 projection 约 84 MiB，共用一份会让权重
留在缓存热区、把 frontend 占比夸大）。整层的**轮间**方差大于轮内，故跑 3 轮并交替 backend
顺序，下表是轮间中位数与极差（µs / 层）：

| B | unfused eager | cuda eager | 降幅 | unfused graph | cuda graph | 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 544.6 [541.8–550.3] | 384.3 [378.0–390.4] | 29.4% | 240.0 [239.9–240.3] | 229.0 [228.6–238.2] | 4.6% |
| 2 | 625.4 [619.7–630.1] | 417.2 [414.5–419.1] | 33.3% | 330.1 [324.8–331.0] | 307.1 [299.8–310.6] | 7.0% |
| 4 | 698.4 [692.6–700.3] | 407.3 [394.3–410.4] | 41.7% | 378.1 [364.4–386.9] | 345.1 [340.3–360.5] | 8.7% |
| 8 | 854.9 [846.7–857.2] | 436.5 [424.3–463.3] | 48.9% | 464.8 [450.1–492.1] | 447.6 [418.8–450.2] | 3.7% |

graph 档降幅明显小于 eager，原因就在微基准表：graph 已经消掉 host launch 开销，A0 的
frontend 在整层里只剩个位数百分比。**kernel 加速不等于端到端加速**——B≥16 起 recurrent
state 的 gather/scatter 与 FLA 三者共同主导（每 slot 2 MiB，B=64 时单层逻辑读写 256 MiB），
indexed recurrent state 是另一条尚未做的分支。

**端到端。** Qwen3.5-4B BF16、原精度 KV + flash_attn + block 256、prompt 128 / output 256、
贪心采样；5 组成对运行、每组交替 A0/C 顺序；每格一个独立进程（同进程串行建引擎会命中下面
说的既有缺陷，且独占进程本来就消除跨引擎的 allocator 与 graph pool 污染）。TPOT 与 ITL 取
`steploop` 的稳态口径（含 prefill 的步不计入），**ITL 报的是 P99**——既有 harness 算的就是
P99，比 P90 更严，不为对齐字面另造一套分位数。

`enforce_eager=True` 档，59/60 格成功：

| 并发 | unfused TPOT (ms) | cuda TPOT (ms) | ΔTPOT | ΔITL P99 | 配对样本 |
|---|---:|---:|---:|---:|---|
| 1 | 24.962 | 23.255 | **−6.8%** | −4.5% | 5v5 |
| 2 | 26.436 | 25.249 | **−4.5%** | −6.4% | 5v5 |
| 3 | 27.550 | 25.390 | **−7.8%** | −10.7% | 5v5 |
| 4 | 28.187 | 26.505 | **−6.0%** | −2.9% | 5v5 |
| 7 | 31.165 | 27.154 | **−12.9%** | −15.8% | 5v4 |
| 8 | 31.596 | 27.675 | **−12.4%** | −17.2% | 5v5 |

`enforce_eager=False` 档只有 29/60 格成功（原因见下），配对严重不齐，**只有并发 1 是完整
5v5**，其余按样本数打折看：

| 并发 | 实际执行路径（测量窗口 255 步） | ΔTPOT | ΔITL P99 | 配对样本 |
|---|---|---:|---:|---|
| 1 | 全 graph | −2.1% | −6.2% | 5v5 |
| 2 | 全 graph | −2.6% | −2.0% | 2v5 |
| 3 | 全 eager（非精确 bucket 路由） | −8.4% | −12.8% | 1v5 |
| 4 | 全 graph | −2.7% | −3.4% | 1v5 |
| 7 / 8 | — | 未采集 | 未采集 | 0v0 / 0v0 |

「实际执行路径」一列取自引擎观测的逐步计数，不是从 `enforce_eager` 推断：并发 3 的 255 步
全部 eager、0 步 graph，正是精确 bucket 策略的直接证据。

**第二个既有缺陷，未修复，它决定了 graph 档的覆盖面。** Qwen3.5-4B + `enforce_eager=False`
时，回放 hybrid decode 的 CUDA graph 会触发 illegal memory access；`CUDA_LAUNCH_BLOCKING=1`
下同样确定复现。判定它与本条工作线无关的证据：`gdn_decode_frontend_backend="unfused"`
（默认、未改动的执行路径）复现，把精确 bucket 路由还原成修复前的最近 bucket 也复现（且更早
——修复前 batch 7 就挂，修复后 batch 7 走 eager 而不挂），`enforce_eager=True` 不复现。
上表 60 格里 31 格因此失败，两种 frontend 都中招（unfused 挂在并发 2/3/4/7/8，cuda 挂在
7/8）；失败格已按原样保留在结果文件里。`compute-sanitizer` 在该模型规模下自身 OOM，未取到
出错 kernel，**根因未定**。

**结论边界。** 数值与状态生命周期上，这是逐位等价替换，可以按等价对待。性能上：frontend
本身在精确 batch graph 下相对现生产降 90.9%–97.8%、相对成熟 Triton baseline 降
46.3%–90.0%；整层 eager 降 29.4%–48.9%、graph 降 3.7%–8.7%；端到端 eager 档 TPOT 稳定降
4.5%–12.9%。**graph 档的端到端结论未定**——覆盖不全、配对不齐，且受上述既有缺陷限制，
现有数字（−2.1%~−8.4%）不足以支撑一个稳定结论。§6.2 冻结矩阵里的 2048/256 prompt 档、
W8A8-FP8 权重档与 FP8 KV + Triton 兼容档均**未采集**。register/occupancy/spill 未用
profiler 采集，同样未覆盖。默认仍是 `unfused`。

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

### 6.9 Hybrid（GDN）前缀复用：契约与容量算术

§6.1–6.8 的三档替换策略只管 KV block。Qwen3.5 的 24 层 Gated DeltaNet 还持有 per-sequence
的 conv 与 FP32 recurrent state，而 recurrent state **无法从序列中途起算**：跳过前 L 个
token 就必须有一份覆盖到第 L 个 token 的 state 快照。这条线补上那份快照，使
`enable_prefix_cache=True` 在 Qwen3.5 上从「配置期直接拒绝」变为可用。

**为什么检查点间隔不是 block size。** 一份 GDN 快照的字节数与它覆盖多少 token 无关，
恒为 `layers × (conv + recurrent)`：

| 量 | Qwen3.5-4B 取值 |
|---|--:|
| conv（24 层 × 8192 × 4，BF16） | 1.50 MiB |
| recurrent（24 层 × 32 × 128 × 128，FP32） | 48.00 MiB |
| **一份快照合计** | **49.50 MiB** |
| 一个 KV block（256 token、8 层 full-attention、FP16） | 8.00 MiB |
| 一份快照 ≡ | 6.19 个 KV block ≈ 1584 token 的 KV |

按 KV block 逐块存快照要付 619% 于 KV 本身的显存，容量上不可行。检查点间隔因此是 recurrent
geometry 自己的属性（`hybrid_state_cache_interval`），只要求是 `kvcache_block_size` 的整数倍
——这样边界恰好落在一个封闭块的末尾，可以直接复用 `BlockManager` 的链式块哈希作为身份，
不引入第二套内容寻址。默认 4096 token / 8 槽位 ≈ 396 MiB，快照开销占该段 KV 的 38.7%。

**上游血缘。** 结构取自 vLLM 的 Mamba prefix caching，分两层：

1. **块对齐调度 + chunk 粒度缓存 state**——PR #28176（"Lighter Mamba Prefix Cache"，
   closed）提出，PR #30877（"align mode"，2026-01-23 合入 `5206e5e`）改用与 FullAttention
   相同的内存布局后合入。两者出于同一个容量原因都不做 block 粒度快照。
2. **稀疏保留 + 内容驱动放置**——`prefix_cache_retention_interval`（env
   `VLLM_PREFIX_CACHE_RETENTION_INTERVAL`，PR #43447）与 `MambaManager.reachable_block_mask`
   把保留位置稀疏化；PR #37898（Marconi 式 admission）在**检测到的公共前缀边界**处切 chunk
   并落 checkpoint，而不是只按几何间隔放。相关的失败模式记在 issue #45238，形式化的放置
   问题见 arXiv 2605.05219（把 checkpoint 放置写成 overlap 分布下的 DP）。

需要说明的是，vLLM **并未**放弃页大小对齐：hybrid allocator 至今仍把 attention 的
`block_size` 调大到 `block_size × kv_hidden_size_att ≥ state_size` 再 padding mamba page
（`mamba_block_size`、`mamba_page_size_padded`），align 模式下两者相等；稀疏的是「哪些边界
拿到真 block 并被注册」。本实现在这一点上走得更远：检查点池完全独立于 KV block 池，不做
padding 也不做页大小对齐——按 256-token block 对齐要付 619% 开销，在 12 GB 上不成立。
GDN kernel 未作任何改动。

**生产契约**（`Config.__post_init__` 校验）：

| 字段 | 取值 | 语义 |
|---|---|---|
| `hybrid_state_cache_slots` | 正整数（默认 8） | GDN 检查点槽位数；与 active pool 一起从 cache budget 里扣，KV block 数用剩余部分推导 |
| `hybrid_state_cache_interval` | `kvcache_block_size` 的正整数倍（默认 4096） | 相邻检查点的 token 间隔 |

**检查点放在哪：两类停靠点。** 只有固定间隔是不够的。间隔位置由几何决定，共享前缀短于
`interval` 时前缀里一份检查点都没有，KV 明明全命中却整段作废——这正是 vLLM issue #45238
报的失败模式。因此除固定间隔外，还在**检测到的 KV 前缀边界**落一份：

| 停靠点 | 位置来源 | 检测延迟 | 作用 |
|---|---|---|---|
| 固定 `interval` | 几何 | 无，第一条请求即播种 | 覆盖长 prompt，保证长前缀总有落点 |
| KV 前缀边界 | workload（本请求可复用的已缓存内容到此为止） | 一次（第二条请求负责播种） | 补上短于 `interval` 的共享前缀 |

KV 前缀边界就是 `can_allocate` 里链式哈希停止匹配的那个块边界（字段
`Sequence.hybrid_state_kv_frontier_tokens`，统计 `kv_frontier_reserved`）。两者都保留：
上游自己的实测也显示 Marconi 与无条件间隔检查点互补（issue #45238 线程中 40/64 vs 48/64）。

**它不是 content divergence boundary，本报告也不这样声称。** 匹配停下来有三种原因——真的
内容分叉、该块已被前缀缓存淘汰、该内容从未被播种（例如上一条请求的尾块没写满，从不注册
哈希）——在 `can_allocate` 里分辨不出来，所以位置取决于**当下的缓存驻留状态**，不只取决于
内容。`test_kv_frontier_is_cache_residency_not_content_divergence` 锁住这个区分：两条请求
内容一直到 1500 都相同，边界却落在 1280。

作为**停靠点**它对三种原因都成立：这一段接下来由本请求自己 prefill 并注册 KV 块，前向后
该位置必定存在完整 KV 前缀，检查点可兑现。真正 workload 驱动的放置需要请求级标签，此处
拿不到，未实现。

因为这个边界不落在 `interval` 的整数倍上，**查找必须逐块从右往左回扫**，不能假设固定
stride；`interval` 因此只是放置策略，不再是查找约束。

必须成立的不变式：

- **可复用前缀 = KV 全命中 ∩ 已有检查点位置**，取下确界。KV 命中更长的部分用不上，是这条
  设计的真实代价，不是缺陷（`test_pure_kv_prefix_reaches_further_than_hybrid_clamp` 锁住
  差值），差额记进 `clamped_blocks`——它把「本来就没有共享前缀」与「有共享前缀却因稀疏保留
  用不上」分开，二者在 `hits` 上无法分辨；
- prefill chunk 被截断到下一个停靠点（间隔边界与 KV 前缀边界取更近者），否则 chunk 末尾几乎不会
  落在想要的位置上，目录永远填不满。代价是长 prompt 多几次前向，且被截断的那一步会空掉
  剩余 token budget；
- **短于 `interval` 的 prompt 需要一次未命中才开始复用**：第一条请求没有可命中的已缓存
  内容，第二条检测到 KV 前缀边界并播种，第三条起命中。这一次延迟是内容驱动放置的固有代价；
- 检查点身份只在**前向完成后**才发布（scheduler `postprocess`），与 `hash_blocks` 只在
  postprocess 注册 KV 块哈希同理。发布前槽位对 lookup 不可见，中途失败由 `abort` 回收；
- 载入是逐位还原，不做 dtype 转换或近似：命中前缀的输出必须与未命中时一致；
- 与 `preemption_recovery="hybrid_swap"` **互斥**（配置期报错）：swap restore 要求独占物理页；
- 与投机解码互斥（Qwen3.5 capability matrix 本就拒绝）：前向覆盖全部 draft，提交的只有被接受
  的前缀，两者不一致时槽位内容不对应任何已提交前缀。`_reserve_hybrid_checkpoint` 对带 draft
  的序列显式拒绝预留，而不是赌接受长度。

**可观测量。** 检查点目录的统计（`HybridStateIndexStats`）目前只经属性链
`scheduler.hybrid_state_index.stats` 供脚本读取，**没有接进 serving 指标**；下面三个是为
回答「检查点花的显存值不值」而加的，本身不改变任何行为：

| 观测量 | 位置 | 回答的问题 |
|---|---|---|
| `lookups_with_kv_prefix` | `HybridStateIndexStats` | `hits / lookups` 的分母混进了「本来就没有共享前缀」的请求；有可复用内容时的真实命中率是 `hits / lookups_with_kv_prefix` |
| `reused_blocks` | `HybridStateIndexStats` | 被检查点兑现、真正跳过前向的块数。与检查点池字节数相除即「每复用一个 token 摊多少 checkpoint 显存」 |
| `orphan_checkpoint_slots` | `BlockManager` 属性 | 已发布但 KV 前缀已被回收的槽位数——占着 49.5 MiB 却永不可命中的死资产 |

`orphan_checkpoint_slots` 是**下界**：哈希自己不在 `hash_to_block_id` 里可证明不可命中，但
哈希在、链上某个祖先块已被淘汰的情形同样不可命中，目录不持有 token，查不出来。这类槽位有
自清理倾向——不会被 `acquire` 触碰，因此沉到 LRU 最左端，是 `_evict_one` 的第一顺位；是否
需要 KV-aware 的联合淘汰要看实测比例，当前**没有做联合淘汰**。
`test_evicting_kv_blocks_orphans_their_gdn_checkpoints` 构造了一次真实回收并锁住计数。

**真机数值一致性（已测）。** RTX 4070 SUPER 12 GB、`Qwen/Qwen3.5-4B` BF16，
`enforce_eager=True`、`tensor_parallel_size=1`、`kvcache_block_size=256`、`kvcache_dtype=fp16`、
`attention_backend=flash_attn`、`max_num_seqs=2`、`gpu_memory_utilization=0.85`、
`hybrid_state_cache_slots=8`，串行提交，greedy（`temperature=0`、48 个 token）。两档只差
`hybrid_state_cache_interval` 与请求数：

**（甲）长前缀档**：`hybrid_state_cache_interval=512`，2 条 prompt 共享 2341 token 前缀、
后缀不同，`max_num_batched_tokens=512`：

| 档 | published | kv_frontier | hits | clamped | 复用 KV block | 输出 |
|---|--:|--:|--:|--:|--:|---|
| `enable_prefix_cache=False` | — | — | — | — | 0 | 基线 |
| `enable_prefix_cache=True` | 5 | 1 | 1 | 1 | 8 | **与基线逐 token 相同** |

`published=5` = 512/1024/1536/2048 四个间隔边界 + KV 前缀边界 1280 一个；`hits=1` 是第二条
请求，它复用 8 个 block = 2048 token（自己的 KV 命中到 2304，被夹回最近的检查点 2048，差额
记进 `clamped=1`）。它落下的 1280 边界检查点供后续请求使用。

**（乙）短前缀档**：`hybrid_state_cache_interval=4096`（**出厂默认**），共享前缀 2341 token
**短于 interval**，3 条后缀不同的请求，两档都用 `max_num_batched_tokens=256`——等于
`kvcache_block_size`，对齐截断因此永不生效，两档逐块边界完全一致，输出差异只可能来自
检查点内容本身：

| 档 | published | kv_frontier | hits | clamped | 复用 KV block | 输出 |
|---|--:|--:|--:|--:|--:|---|
| `enable_prefix_cache=False` | — | — | — | — | 0 | 基线 |
| `enable_prefix_cache=True` | 1 | 1 | 1 | 9 | 9 | **与基线逐 token 相同** |

读法：`published=1` 且 `kv_frontier=1`，**唯一那份检查点完全来自 KV 前缀边界**。prompt 最长
2351 token 而 interval 是 4096——没有任何间隔边界可达，仅靠固定间隔时 `published` 必为 0、
复用必为 0（这是算术，不是推测），即 issue #45238 的归零失败模式。`clamped=9` 是第二条
请求的检测延迟代价：KV 命中 9 个块但当时还没有检查点。第三条起 `hits=1`，复用 9 个
block = 2304 token。

复现：`hybrid_prefix_ab.py`（会话脚本，未入库；`off` / `on` 两个独立进程 + `diff`，
`AB_INTERVAL` / `AB_PROMPTS` / `AB_BATCH` 控制上述两档）。

**一个必须记录的副作用：对齐本身会改变 chunked prefill 的数值。** 首次对照时 off 档用
`max_num_batched_tokens=4096`（首条 prompt 一个 chunk 跑完），on 档被对齐切成 5 个 chunk，
**没有命中缓存的那条请求**也在第 37 个 token 后分叉。把 off 档的 budget 也设为 512、令两档
分块边界一致后，两条 prompt 都逐 token 相同。这是 chunked prefill 固有的浮点归约顺序差异，
不是检查点内容有误；但它意味着**在 hybrid 路径上打开 prefix cache 会改变未命中请求的输出**，
凡是做 token 级 golden 对照的评测都必须把这一项算进去。

**仍未实测：**

- **没有性能数字**：TTFT 收益、块对齐截断的吞吐代价、被截断步空掉的 token budget 的影响都
  未测量，不得引用。上表只证明正确性，不证明收益；
- `hybrid_state_cache_interval` / `slots` 的默认值是按上表算术选的，**没有做过扫描**；
- 上表是单格单次（一套 prompt、一个共享前缀长度、串行到达），不是命中率或收益的分布；
- **orphan 比例没有实测**：`orphan_checkpoint_slots` 只有单元与集成用例的构造证据，真实
  workload 下有多少槽位变成死资产未知，因此不能据此判断要不要做 KV-aware 联合淘汰；
- 主机侧记账证据见 `tests/engine/kv_cache/test_hybrid_state_index.py` 与
  `tests/engine/kv_cache/test_hybrid_prefix_scheduling.py`，设备侧逐位往返见
  `test_hybrid_state_checkpoint_round_trip_is_bitwise_identical`；
- **KV 前缀边界放置只在单一 workload 形状上测过**：一个共享前缀长度、串行到达、2–3 条
  请求。多前缀组、并发到达、以及这类检查点相互挤占容量时的行为未测；边界位置随缓存驻留
  变化，因此该结果不外推到有 KV 淘汰压力的 workload；
- **未做放置策略对照**。arXiv 2605.05219 的 DP-optimal / √L / Balanced 都没实现，也没有
  与本实现的「固定间隔 + KV 前缀边界」比过。因此只能说当前策略消除了 issue #45238 的归零失败
  模式，不能说它是好的放置策略。

### 6.10 Hybrid 前缀复用的 CPU 检查点层

§6.9 的检查点池在 HBM 里，容量是 `hybrid_state_cache_slots` 份 × 49.50 MiB。这一节记录
它在回访型 workload 下的失效方式，以及加一层容量便宜得多的 CPU 存储之后的实测结果。

**先量失效，再谈收益。** 合成 trace：6 篇互不相同的 8 块（2048 token）文档，`seed` 阶段
各跑一遍，`revisit` 阶段用「同一篇文档 + 各自不同的一个尾块」回访。KV block 池有数百块而
检查点池只有几份，所以回访时 KV 前缀几乎必然还在。RTX 4070 SUPER 12 GB、Qwen3.5-4B BF16、
原精度 KV、`enforce_eager=True`、block 256、`hybrid_state_cache_interval=512`，
下表是 **revisit 阶段的增量**：

| 配置 | 有 KV 前缀的请求 | GDN 兑现块 | 被夹掉的块 |
|---|--:|--:|--:|
| 6 篇 / 2 槽位 | 6 / 6 | 0 | 48 |
| 6 篇 / 8 槽位（出厂默认容量档） | 6 / 6 | 0 | 48 |
| **2 篇 / 8 槽位（正对照）** | 2 / 2 | **16** | 0 |

第三行是必需的正对照：没有它，前两行的「0 兑现」无法与「trace 根本测不出命中」区分开。
两档槽位给出**相同**结果，因为回访流自身一轮就发布 24 份检查点，足以把 8 个槽位整体冲刷
一遍——**调大 HBM 槽位数解决不了这个场景**，容量竞争来自回访流本身。48 块 = 12,288 token
的重算，是这条 trace 上可回收量的上界。

**方案：两层查找，只搬 GDN。** 在 KV 连续命中范围内取 GPU / CPU 两层中最深的有效检查点，
同边界优先 GPU（同样深度不值得多付一趟 H2D）。CPU 命中时只搬完整的 GDN conv + recurrent，
**不搬 Full Attention KV**——KV 已经在 GPU 上命中着，重复搬运没有意义。写入是 write-through：
在选定的精确落点主动 capture，不等 GPU 淘汰时才 write-back。

**生产契约**（`Config.__post_init__` 校验，默认全关）：

| 字段 | 取值 | 语义 |
|---|---|---|
| `hybrid_state_host_bytes` | 非负整数（默认 **0 = 关闭**） | pinned GDN 张量的总字节预算；份数 = `floor(预算 / 49.50 MiB)`，装不下一份直接启动失败 |
| `hybrid_state_host_staging_slots` | 正整数（默认 2） | 同时在飞的 capture/restore 份数；每份约一份检查点的显存，**在推导 KV block 数之前**扣除 |
| `hybrid_state_host_lookup` | bool（默认 True） | **测量对照开关**：False 时照常 capture 但查找侧看不见，用来单独量化写入税 |
| `hybrid_state_host_sync_restore` | bool（默认 False） | **测量对照开关**：True 时命中后在准入点阻塞等待 H2D；只用于 C 臂，生产不要开 |

启用要求 `enforce_eager=True`、`enable_prefix_cache=True`、`preemption_recovery="recompute"`、
Qwen3.5 text-only、TP=1；与 `hybrid_swap` 互斥（两者是两个互不借用的 pinned 池，语义不同）。

**两份 staging 是流水线需要，不是 `max_num_seqs` 的镜像。** capture 在本步
postprocess 发起，到下一步 schedule 的 `poll_host_captures` 才回收；一份会让相邻边界撞上
仍在飞的传输而跳过写入。Qwen3.5-4B、6 篇 2048-token 文档的 seed 阶段实测：

| interval | staging=1 | staging=2 |
|---|---:|---:|
| 512 | 12 / 24（50%） | 24 / 24（100%） |
| 1024 | 11 / 12（92%） | 12 / 12（100%） |
| 2048 | 6 / 6（100%） | 6 / 6（100%） |

该单缓冲损失在 `max_num_seqs=1/2/4` 的同一 trace 上均为 50%，所以不能靠降低并发或调大
interval 修复；后者只会减少检查点密度。默认值因此为 2。staging 不足时是可观测的
best-effort 写入跳过，不影响既有可用 checkpoint 的正确性。

**容量必须覆盖工作集的边界数。** 同一条 trace 只改预算：

| 配置 | 兑现块 | 被夹掉的块 |
|---|--:|--:|
| 仅 GPU（基线） | 0 | 48 |
| CPU 层 1 GiB（20 份） | 0 | 48 |
| CPU 层 2 GiB（41 份） | **48** | **0** |

1 GiB 一份也没兑现：20 份装不下每阶段 24 个边界，LRU 在顺序扫描下级联失效，与 HBM 层
同一个病。**容量不足时 CPU 层只是多付了一趟 D2H。**

**性能（实测）。** 三臂，同一条 trace、同一份 prompt 指纹、`max_num_seqs=2`、staging 2、
CPU 层 2 GiB，1 次 warmup + 3 次计入统计的完整重放（每次重放前清空前缀缓存），取中位数：

| 臂 | seed 中位（min–max） | revisit 中位（min–max） | revisit 兑现块 |
|---|--:|--:|--:|
| A 仅 GPU | 2.198 s (2.195–2.201) | 2.482 s (2.481–2.485) | 0 |
| B 只 capture、不回填 | 2.218 s (2.217–2.220) | 2.493 s (2.486–2.499) | 0 |
| **D 完整两层** | 2.215 s (2.214–2.225) | **0.541 s** (0.536–0.543) | 48 |

- **写入税**（B − A）：seed **+0.020 s（+0.9%）**、revisit +0.011 s。seed 一档的两臂
  min/max 区间不重叠，因此这个差值是可分辨的，不是噪声。seed 阶段搬了
  24 × 49.50 MiB = 1.16 GiB 到 host，D2H 走独立 copy stream 与计算重叠，
  因此可见成本远小于 PCIe 时间（1.16 GiB / 0.020 s 折合 58 GB/s，超过 PCIe 4.0 x16
  的单向带宽——说明大部分传输时间确实被计算掩盖了，0.020 s 是**未被掩盖的残差**）。
- **回填收益**（D vs A 的 revisit）：2.482 s → 0.541 s，**4.6×**。
- B 与 D 的 seed 相位在统计上一致（2.218 / 2.215），符合预期——两臂在 seed 阶段做的事
  完全相同，差别只在查找侧是否可见。

其他权重/KV 组合，同 trace、同重放协议：

| 组合 | A revisit | D revisit | 比值 |
|---|--:|--:|--:|
| BF16 权重 + 原精度 KV | 2.482 s | 0.541 s | 4.6× |
| BF16 权重 + FP8 KV | 2.543 s | 0.583 s | 4.4× |
| W8A8 INT8 权重 + 原精度 KV | 1.732 s | 0.533 s | 3.25× |

W8A8 的 A 臂本身比 BF16 快（INT8 GEMM 加速 prefill），可回收的绝对时间因此更少，比值随之
下降；D 臂三档接近，因为恢复之后只剩 300 token 的尾部要算。**这三档 W8A8 数字必须带
warmup**：同一对照在 warmup=0 时测出 4.107 s / 3.013 s（1.36×），差异全部来自 INT8 GEMM
首次遇到新 M 的 autotune 落进了计时。

**数值一致性（实测）。** 正确的 oracle 是**固定 chunk 边界**下比较 GPU 恢复与 CPU 恢复：
两者都在 B8 恢复、都只 prefill 300 token 的尾巴，差异因此只可能来自搬运内容本身。
`max_num_seqs=1`（固定 batch 组成）、32 个输出 token：

| 权重 | GPU 在 B8 恢复 vs CPU 在 B8 恢复 |
|---|---|
| BF16 | **逐 token 相同** |
| W8A8 INT8 | **逐 token 相同** |

跨臂（A vs D）在 BF16 + 原精度 KV 与 BF16 + FP8 KV 下也逐 token 相同；**W8A8 下不同**。
这不是搬运错误，而是 §6.9 末尾已经记过的那条：A 臂整段重算 2348 token、D 臂只算 300 token，
chunk 分割不同，INT8 路径对归约顺序更敏感。做 token 级 golden 对照的评测必须固定 chunk 分割。
用来判断 oracle 是否有区分度的对照：同一 trace 换 FP8 KV 会给出不同指纹，说明它不是恒等函数。

设备侧逐字节往返、producer 在快照排队后立即改写 source 仍拿到旧内容、传输不触碰 KV
payload/scale 的哨兵，见 `tests/engine/hybrid_prefix/test_offload_transfer.py`。

**C 臂、请求级延迟与分阶段扫描（实测）。** `hybrid_state_host_sync_restore=True`
是只服务于测量的同步 H2D 控制：它与 D 臂复用相同的 host entry、KV 命中、GDN 内容和
staging 配置，唯一差别是 C 在 admission 处阻塞等 H2D，D 进入 `PREFIX_RESTORING` 后让出
当前 scheduler step。它默认关闭，生产配置不得开启。

同一 6 篇 × 8 块 closed-batch revisit trace、`max_num_seqs=2`、staging=2、CPU=4 GiB、
1 次 warmup + **5** 次重放（请求级延迟样本 `n=30`）得到：

| 臂 | revisit 墙钟中位 | TTFT p50 / p95 | request TPOT p50 / p95 | 兑现块 |
|---|---:|---:|---:|---:|
| A 仅 GPU | 2.818 s | 1.498 / 2.635 s | 70 / 71 ms | 0 |
| C 同步 host restore | **0.834 s** | **0.363 / 0.645 s** | 28 / 29 ms | 48 |
| D 异步 host restore | 0.865 s | 0.376 / 0.679 s | **27 / 32 ms** | 48 |

三臂的 greedy 输出指纹相同。C/D 直接对照显示：在这个**闭环批量** trace 上，异步没有
降低端到端恢复延迟，反而多等一个 scheduler step；C 比 D 墙钟低约 4%。这不是“同步一定更好”
的结论：它只量化当前 scheduler 交织下异步机制的净值，不能外推到有并发 decode 可与 H2D
重叠的 serving workload。

`hybrid_prefix_sweep.py` 的 28 格、5-repeat 分阶段网格覆盖 interval 512/1024/2048/4096、
GPU slots 1/2/8、host 0.5/1/2/4 GiB、staging 1/2/4、256/2K/4K/8K 共享前缀及
`max_num_seqs=1/2`。稳定的机制结论是：512/1024/2048 的 4 GiB 档都兑现 48 块；4096 没有
可用 checkpoint；0.5/1 GiB 覆盖不住工作集而兑现 0 块，2 GiB 开始兑现全部 48 块；slots=1/2/8
都无法替代 CPU 容量。在该网格的 trace 上，staging=1 只兑现 36/48 块，staging=2/4 都兑现 48 块；2K/4K/8K 形状分别
兑现 16/32/64 块，256-token（短于 interval）负对照兑现 0。所有格仍是该 synthetic trace，
不是默认参数推荐。

**仍未覆盖 / 不可外推：**

- `bench_serving.py --traffic-pattern revisit` 已接入 V3-A serving workload：先在统计窗口外
  播种循环共享文档，再在 Poisson open-loop 中用「共享前缀 + 唯一尾部」请求回访；JSON 分开
  记录 seed 与 measurement 的 host `published/hits/admitted/completed/restored_blocks`。
  **confirmation 实测**为 RTX 4070 SUPER、Qwen3.5-4B、6×2K prefix、512 interval、2 HBM
  slots、2 GiB host、staging=2、3 req/s、10 s traffic warmup、120 s measurement、120 s drain、
  3 seeds（共 1,072 条请求；commit `bb0367e1`）：

  | 臂 | TTFT p50 / p95 / p99 | request TPOT p50 / p95 | request goodput | 联合 SLO 达成 |
  |---|---:|---:|---:|---:|
  | A GPU-only | 29.1 / 49.5 / 56.7 s | 71 / 72 ms | 0.00 req/s | 0.0% |
  | B capture-only | 27.6 / 46.2 / 53.0 s | 70 / 71 ms | 0.00 req/s | 0.0% |
  | C sync restore | **65 / 284 / 432 ms** | 31 / 33 ms | 1.41 req/s | 47.5% |
  | D async restore | 76 / 307 / **422 ms** | **29 / 32 ms** | **1.54 req/s** | **51.8%** |

  C/D 两臂各有 967 次 `hits=admitted=completed`、累计恢复 7,736 blocks、零 transfer failure；
  B/C/D seed 合计各发布 72 个 host checkpoint。A/B 的队列 p95 约 103/98，请求显著积压；
  C/D 分别为 0.7/0.4。rate=3 是一个已测压力点，而非容量或最高 SLO 通过率：D 的联合 SLO
  仍只有 51.8%，不能标为稳定服务上限；
- **queueing confirmation（6 req/s）**：同一 120 s × 3 seeds 的 A/B/C/D 压力格中，A/B
  的 queue p95 为 477/478、TTFT p95 约 151 s，且各有 723/724 条 timeout；C/D 的 queue p95
  为 7.2/7.1、无 timeout，TTFT p95 为 1.165/1.300 s，goodput 为 0.68/1.16 req/s，联合 SLO
  为 11.2%/19.1%。这证明 V3-A 消除了大部分 prefix-recompute 排队，但 6 req/s 下 D 仍未
  达到联合 SLO；
- **producer fusion microbenchmark**：Qwen3.5-4B BF16 实际 geometry（GDN `H=32,K=128`，
  attention `H=16,D=256`），CUDA Event、100 warmup + 1,000 repeats、独立 eager pipeline 对照。
  decode `M=1`：GDN Gated RMSNorm + SiLU + FP8 quant 为 129.9 → 11.3 us（11.53×），attention
  sigmoid gate + FP8 quant 为 82.9 → 11.5 us（7.24×）；prefill `M=1024` 分别为 704.6 → 39.9 us
  （17.64×）及 411.6 → 36.9 us（11.17×）。这些仅量化 producer，不包含下游 FP8 GEMM；
- 扩展形状扫描（短于 interval、2K/4K/8K 共享前缀）与串行/并发扫描的 5-repeat 运行因
  独立子进程启动时 GDN pool 预算波动而存在失败格；失败 JSON 保留在
  `.pi/work/v3a-sweep-v2.json`，不能删掉后只报告成功格；
- **默认仍为关闭**。收益依赖回访型 workload 与足够覆盖工作集的 CPU 容量，两者都不是
  通用假设；
- same-step preempt→重入、destination 侧在飞传输的生命周期压力、长跑饥饿只做过代码走查
  或单点验证，没有压力测试。

## 7. Qwen3.5 混合状态抢占恢复

Qwen3.5 是 hybrid 模型：8 层 full-attention 持有分页 KV，24 层 Gated DeltaNet 持有
per-sequence 的 conv 与 FP32 recurrent state。请求被抢占时只处理其中一半是不成立的，
因此这条线把**完整可执行状态**作为一个 checkpoint 搬运：

```text
RequestExecutionState = AttentionPagedKV + GDNConvState + GDNRecurrentState
ResumeReady           = KVReady AND GDNReady
```

本节只描述 Qwen3.5 的三级链路。它的 Level 3 是 hybrid-state swap，**不是** §5 的 active KV
eviction——Qwen3.5 的 capability matrix 显式拒绝 active eviction，两者不共享 victim 选择，
数字也不可互相引用。

### 7.1 生产契约

`Config` 是执行路径的事实源，本轮新增五个字段并在 `__post_init__` 校验：

| 字段 | 取值 | 语义 |
|---|---|---|
| `preemption_recovery` | `"recompute"`（默认）/ `"hybrid_swap"` | Level 2 抢占后的恢复方式 |
| `hybrid_swap_max_checkpoints` | 正整数 | 同时在飞的 checkpoint 上限 |
| `hybrid_swap_overflow` | `"recompute"` / `"reject"` | checkpoint 资源耗尽时的显式出口，没有 silent fallback |
| `hybrid_swap_chunk_bytes` | 不小于单个 KV block 的字节数（默认 16 MiB） | KV checkpoint 的搬运与 host 驻留粒度；块数由它除以单块字节推导，因此不随 `kvcache_block_size` 漂移。装不下一个 block 时在启动期报错，不向上取整——取整会让实际 staging 超出该预算 |
| `hybrid_swap_host_bytes` | 显式正整数 | KV 与 GDN 共用的 pinned host 页池总字节预算；`index_host` 也从中扣除 |

host 页大小沿用一个 KV chunk 的真实 payload + scale 字节数。一份 GDN 按 `[conv | recurrent]`
逻辑字节流跨 `ceil(gdn_bytes / page_bytes)` 个同规格页，页不要求连续；KV 与 GDN 从同一个 free
list 领取并可在释放后互换用途。`hybrid_swap_max_checkpoints` 仍限制同时持有数，但不再据此
预留完整 GDN host 副本。构造期先核算 `index + 满长度 KV 页 + GDN 页` 的最小预算，过小则在
分配 pinned arena 前失败；启动日志 `HYBRID_SWAP_HOST_POOL` 记录预算、arena/index、页几何与
单份 GDN 实际/占页字节。这里约束 manager 显式分配的 pinned tensor storage，不是进程 RSS 或
PyTorch allocator reserved bytes。

`hybrid_swap` 仅在 `Qwen3_5ForCausalLM` text-only + `enforce_eager=True` + `tensor_parallel_size=1`
+ `enable_prefix_cache=False` 下可选，其它模型直接在配置期报错。必须成立的所有权契约：

- 一个 checkpoint 绑定唯一 `(seq_id, generation)`；旧 generation 的 event 或 completion
  不能改变重新使用同一 `seq_id` 的请求；
- KV payload、量化 KV 的 scale 页、GDN conv、FP32 recurrent 属于同一个 token boundary，
  不单独发布也不单独恢复；
- `SWAPPING_OUT` 期间 source KV block 与 GDN slot 仍归该请求所有，D2H completion 之后才
  一起释放；restore 先租用新的物理页与新 slot，H2D completion 之前它们既不可执行也不可被
  别的请求夺走；
- 搬的是 raw stored bytes：BF16/FP8/INT8 payload 与对应 FP32 scale 原样往返，swap 不引入
  任何量化、反量化或数值近似；
- copy stream 与 compute stream 之间用 CUDA event 串联，正常路径不做 `torch.cuda.synchronize()`；
  transfer 失败先让已排队的 copy 汇入同一个 event 再回收资源，连 stream 同步都无法确认停止时
  隔离 scheduler 并把相关 storage 留到 engine teardown。

### 7.2 指标定义

`recomputed_prefill_tokens` 只统计 recompute 路径，与 swap 计数严格分开。swap 侧的字段为
`swap_preemptions`、`swap_out_bytes`、`swapped_requests_peak`、`swap_overflow_recompute`、
`swap_failures`。benchmark 另外记录三个时间量，含义不同、不可互相替代：

- **resume ready**——从抢占发生到该请求重新处于 `RUNNING` 且缓存回到 checkpoint 边界的
  墙钟时间。`prefill_mid` 边界的这个量包含未缓存 prompt 后缀的正常 prefill，四档都要付；
  只有 `decode_mid` 边界才是纯恢复代价的对比；
- **blocking wait**——同步档里 checkpoint + restore 全程占用关键路径的时间，等于
  D2H + 资源交接 + H2D + scatter 的实测成本；
- **trace wall**——整条 trace 的完成时间，即恢复策略对端到端的净影响。

### 7.3 固定 trace 与四档对照

四档跑的是**同一条 trace**：两条请求同时到达，prompt token ids 由固定 seed 生成并记入
manifest 指纹；两个抢占边界按逻辑 token 状态定义，而不是 step 序号——

1. `prefill_mid`：请求 1 缓存了首个 prefill chunk、尚未 prefill 完时抢占；
2. `decode_mid`：请求 0 产出第 `max_tokens/2` 个 token 后抢占。

只有按语义边界定义，B 的重新 prefill 步数与 C/D 的恢复步数不同才不会让 trace 失配。两个边界
必须错开：同时把两条请求都移出可执行集合会让异步档无计算可重叠，测到的就只是空转轮询。

| 档 | 配置 | 含义 |
|---|---|---|
| A no-preempt | `recompute`，不触发事件 | 无抢占上界 |
| B recompute | `recompute` | 既有 destructive preempt → 重新 prefill |
| C sync-swap | `hybrid_swap`，harness 阻塞到恢复完成 | 只作 transfer-path 对照 |
| D async-swap | `hybrid_swap`，只在 scheduler 边界轮询 | 候选实现 |

`preemption_recovery` 是构建期配置，A/B 与 C/D 各建一次引擎；组内两档只差 harness 是否阻塞。
每一档在测量前先把整条 trace 空跑一遍：chunked prefill 的分块 M 与恢复后未缓存后缀的 M 都
不等于 prompt 长度，W8A8 的 int8 GEMM 每遇到新 M 要跑约两秒自动调优，不预热会整段落进某一次
抢占恢复里。

复现入口与原始数据：

```bash
uv run python -m tests.benchmarks.hybrid_swap_bench \
  --contexts 1024,4096,8192 --kv fp16 --weights bf16 --arms A,B,C,D \
  --hybrid-swap-host-bytes 8589934592 \
  --json data/hybrid_swap/context-sweep.json

uv run python -m tests.benchmarks.hybrid_swap_bench \
  --contexts 1024 --kv fp16,fp8_per_token_head \
  --weights bf16,int8_w8a8,fp8_w8a8 --arms A,B,C,D \
  --hybrid-swap-host-bytes 8589934592 \
  --json data/hybrid_swap/supported-matrix.json
```

结果与 manifest 在本地 `data/hybrid_swap/`（按 `.gitignore` 不入库）；`--render-json` 可以
在不跑引擎的情况下重新渲染本节的全部表格。

### 7.4 context 扫描实测（BF16 权重 + BF16 KV）

环境：RTX 4070 SUPER 12 GB、driver 610.57.04、torch 2.10.0+cu128、Triton 3.6.0、CUDA 12.8，
`Qwen/Qwen3.5-4B` BF16，`enforce_eager=True`、`tensor_parallel_size=1`、`enable_prefix_cache=False`、
`max_num_seqs=2`、`kvcache_block_size=256`、`hybrid_swap_max_checkpoints=2`、
`hybrid_swap_overflow="reject"`、每条请求 32 个 greedy token。以下性能数字来自 V2.5 统一页池
之前的存储实现；V2.5 保留传输字节与时序，但尚未重跑真实模型 benchmark，因此这些数字只作
历史基线，不表示新页池已复现相同耗时。

**整条 trace 的完成时间（ms）**

| 档 | 1024 | 4096 | 8192 |
|---|--:|--:|--:|
| A no-preempt | 1227.7 | 2199.9 | 3768.7 |
| B recompute | 1433.9 | 3166.7 | 5859.7 |
| C sync-swap | 1306.5 | 2295.1 | 3886.3 |
| D async-swap | 1296.6 | 2335.9 | 3908.7 |

两次抢占让 recompute 在 8K 上把整条 trace 拉长到无抢占上界的 1.56×，两档 swap 都在 1.04×
以内。

**decode 中段抢占的恢复耗时（ms，恢复到同一逻辑边界）**

| 档 | 1024 | 4096 | 8192 |
|---|--:|--:|--:|
| B recompute | 203.7 | 705.5 | 1484.4 |
| C sync-swap | 36.0 | 47.6 | 57.1 |
| D async-swap | 87.1 | 83.0 | 84.3 |

**prefill 中段抢占的恢复耗时（ms）**

| 档 | 1024 | 4096 | 8192 |
|---|--:|--:|--:|
| B recompute | 208.2 | 705.8 | 1486.1 |
| C sync-swap | 141.8 | 423.3 | 865.0 |
| D async-swap | 201.1 | 474.2 | 912.6 |

这一列含未缓存 prompt 后缀的正常 prefill（四档都要付），所以差距远小于 decode 一列，
不能当作恢复代价本身。

**checkpoint 字节数与同步档的阻塞时间**

| context | KV payload (decode_mid) | KV scale | GDN conv | GDN recurrent | 合计 | C 阻塞 |
|--:|--:|--:|--:|--:|--:|--:|
| 1024 | 41,943,040 | 0 | 1,572,864 | 50,331,648 | 93,847,552 | 8.4 ms |
| 4096 | 142,606,336 | 0 | 1,572,864 | 50,331,648 | 194,510,848 | 17.3 ms |
| 8192 | 276,824,064 | 0 | 1,572,864 | 50,331,648 | 328,728,576 | 29.2 ms |

checkpoint 里 GDN 部分是常数 51,904,512 B（1.5 MiB conv + 48 MiB FP32 recurrent），KV 部分
随 context 线性增长。把往返字节数（D2H + H2D）除以阻塞时间得到 22.3 / 22.5 / 22.5 GB/s，
三个长度点完全一致——`T_swap(L) = T_kv(L) + T_gdn + pack/unpack + event_wait` 的线性模型在
本机成立，pack/unpack 与 event join 没有在这三个点上引入可见的额外项。

**异步档在本轮没有胜过同步档。** C 只在 checkpoint/restore 期间阻塞 8–43 ms 的纯 CUDA 等待，
而 D 要多等 2–3 个 scheduler step 才轮询到 completion，所以 D 的 `decode_mid` 恢复反而慢
27–51 ms；两档的 trace 完成时间在 8K 上分别是 3886.3 / 3908.7 ms，差异落在噪声内。本轮只有
两条请求、每次只有一条被抢占，异步能重叠的计算量本来就等于另一条请求的一个 step，所以
overlap 的上限就是这个量级。这是如实记录的中性结果，不据此追加 proactive/预测性 swap 策略。

同一方法独立跑两轮的复现性：8K 的 `decode_mid` 恢复耗时两轮分别为 B 1486.4 / 1484.4 ms、
C 60.1 / 57.1 ms、D 84.9 / 84.3 ms，同步档阻塞时间为 29.5 / 29.2 ms。个位数百分比的差异按
噪声读取；表中给出的是后一轮（落盘产物对应的那一轮）。

对照 recompute：B 每恢复一个 token 需要约 0.18 ms（三个长度点为 0.196 / 0.172 / 0.181），
而 swap 的 KV 部分折合每 token 约 0.0036 ms。**常数项决定 crossover**：单独搬 GDN state 的
往返约 4.7 ms，等价于重算约 26 个 token。因此在本机、本配置下，只有缓存不足几十个 token 的
请求才可能让 recompute 更便宜；1K–8K 三个长度点上 swap 全面更优，没有观察到 crossover。

### 7.5 支持组合矩阵与输出一致性（context = 1024）

三档权重 × 两档 KV 的六格全部跑完 A/B/C/D 四档，同一条 trace、同一组 prompt 指纹。权重血缘
记入 manifest 的 `weight_lineage`：BF16 为原精度（无 `quantization_config`），INT8 W8A8 为
`compressed-tensors / int-quantized / 0.14.1.a20260325`，FP8 W8A8 为
`compressed-tensors / float-quantized / 0.16.0`——两者是不同产物，不可混读。

| 权重 | KV | KV 池（块） | decode_mid 恢复：B / C / D（ms） | C 阻塞（ms） | checkpoint 合计（B） |
|---|---|--:|--:|--:|--:|
| BF16 | BF16 | 141 | 201.3 / 36.0 / 79.5 | 8.4 | 179,306,496 |
| BF16 | FP8 per-token-head | 4,450 | 211.8 / 40.9 / 96.0 | 7.2 | 138,153,984 |
| INT8 W8A8 | BF16 | 416 | 182.5 / 51.9 / 124.1 | 8.4 | 179,306,496 |
| INT8 W8A8 | FP8 per-token-head | 13,137 | 187.3 / 58.1 / 143.8 | 6.6 | 138,153,984 |
| FP8 W8A8 | BF16 | 536 | 218.9 / 62.0 / 146.8 | 8.4 | 179,306,496 |
| FP8 W8A8 | FP8 per-token-head | 16,918 | 233.4 / 64.1 / 161.0 | 6.5 | 138,153,984 |

「checkpoint 合计」是本条 trace 两次抢占的 `swap_out_bytes` 之和，只随 KV 精度变化，与权重
量化无关——weight 量化不进 checkpoint。FP8 KV 把 payload 减半，scale 页随 payload 一起搬运
（1024 context 的 decode 边界为 17,039,360 B payload + 266,240 B scale），因此阻塞时间从
约 8.4 ms 降到约 6.5–7.2 ms；GDN 的 51,904,512 B 常数项在两档 KV 下相同，是 FP8 KV 收益打折的
原因。KV 池块数不可跨 KV 精度横比：FP8 KV 用 16-token page，BF16 KV 用 256-token page。

**输出一致性：18 组对比（6 格 × B/C/D）全部与各自的 A no-preempt 基线逐 token 相同**，
输出 SHA256 一致。六格的 `swap_failures`、`swap_overflow_recompute` 均为 0，C/D 的
`recomputed_prefill_tokens` 为 0，B 的为 1,550（两次抢占的重算量，六格相同，证明 trace 对齐）。

### 7.6 搬运路径微基准：staging vs 直接 DMA

`hybrid_swap_chunk_bytes` 的 staging 中转带来的是**有界显存**；它是否也更快，此前没有测过，
本节补上。几何取真值：8 个 full-attention 层、4 KV head、`head_dim=256`、`block_size=256`、
fp16——单个 KV block 是 **16 段（2 × 8 层）各 512 KiB 的连续内存**，不是碎片，所以「直接
DMA」并不等于小块散拷。三条路径搬同一份 64 block（512 MiB，16384 token）的 checkpoint，
RTX 4070 SUPER + PCIe 4.0 x16，5 次取中位数：

| block table | 路径 | D2H | H2D | CPU enqueue |
|---|---|--:|--:|--:|
| shuffled（64 段） | A 每 (kv, layer, block) memcpy | 21.95 ms | 23.00 ms | 6.4 ms |
| shuffled | **B `index_select`→staging（当前）** | **22.48 ms** | **24.35 ms** | **0.33 ms** |
| shuffled | C 合并连续段 memcpy | 21.82 ms | 23.07 ms | 6.5 ms |
| contiguous（1 段） | A 每 (kv, layer, block) memcpy | 22.00 ms | 22.91 ms | 6.3 ms |
| contiguous | **B `index_select`→staging（当前）** | **22.70 ms** | **24.36 ms** | **0.34 ms** |
| contiguous | C 合并连续段 memcpy | 20.45 ms | 21.67 ms | 0.11 ms |

三条路径的有效带宽都落在 **20.5–24.5 GB/s**，即 PCIe 4.0 x16 的实用上限附近——**搬运是线速
受限的，不是路径受限的**。差异只有两处：

1. B 在线上始终**不是最快**：gather/scatter 的额外 HBM 往返使 D2H 慢 2.4–3.2%、H2D 慢
   5.9–12.4%（`index_copy_` 的 scatter 比 `index_select` 的 gather 更贵）;
2. B 的 CPU enqueue 是 **O(chunk 数)**，A 与 C 是 O(2 × 层数 × 段数)。碎片 block table 下
   A/C 要在调度线程上同步花 6.4–6.5 ms 提交 1024 次 memcpy，B 只花 0.33 ms。

**结论：保留 B。** 它用线上 3–12% 换掉调度线程上约 6 ms 的同步开销，同时是三者中唯一显存
有界的。C 只在 block table **完全连续**时更好（D2H 快 10%、H2D 快 11% 且 CPU 最低），而抢占
恢复面对的正是碎片化的 block table——碎片段数一多它就退化成 A。「真实抢占场景下 block table
的连续段长分布」是决定 C 是否值得做的唯一变量，本轮没有测。

附带测到 `HybridSwapManager._fill_indexes` 的逐元素 pinned 写：64 block 时 0.108 ms、
512 block（128K 上下文）时 0.870 ms，换成一次性 `copy_` 分别是 0.005 / 0.016 ms。相对 22 ms
的传输不构成瓶颈，**未改**，记录在此备查。

### 7.7 V2.5 统一 host 页池验证（2026-09-08）

V2.5 只改变 host storage 与预算语义，没有改 checkpoint 的传输字节、CUDA event 或 scheduler
状态机。RTX 4070 SUPER 上实际运行完整 `tests/engine/hybrid_swap/`，59 个 CPU/GPU 用例通过；
覆盖 BF16/INT8/FP8 payload、量化 scale、非连续页、partial tail、GDN 跨页、容量不足原子失败、
abort/failure/quarantine/stale generation 与 KV/GDN 释放页互换。

真实模型补跑两格固定 trace：BF16 权重 + BF16 KV（8K）及 BF16 权重 + FP8 per-token-head KV
（1K），A/B/C/D 均与各自 A no-preempt greedy tokens 逐 token 相同，且 swap failure/overflow
为 0。V2.5 benchmark manifest 现在显式记录 host budget，事件另记实际 pool accounting：

| geometry | budget | allocated | page | pages | GDN raw / pages | GDN waste | decode checkpoint leased |
|---|--:|--:|--:|--:|--:|--:|--:|
| BF16 KV, 8K | 1,073,741,824 | 1,056,965,136 | 16,777,216 | 63 | 51,904,512 / 4 | 15,204,352 | 352,321,536 |
| FP8 KV, 1K | 536,870,912 | 536,740,960 | 16,773,120 | 32 | 51,904,512 / 4 | 15,187,968 | 100,638,720 |

其中 `allocated` 是 arena 与 `index_host` 两份 pinned tensor storage 之和，始终不超过预算；
`leased` 包含该 checkpoint 的 KV 与 GDN 占页，padding 不进入 `checkpoint_bytes()`。BF16 8K
的 C sync-swap 独立进程重复 5 次，同一 harness 的 prefill/decode 阻塞时间分别为
28.4–29.2 ms（中位 28.8）和 17.8–18.5 ms（中位 18.0）。该样本未见相对历史路径的明显退化，
但不是吞吐提升证据，也不改写 §7.4–§7.6 的历史性能结论。原始 JSON 与 manifest 位于本地
`data/hybrid_swap/v2.5-*.json`（不入库）。

### 7.8 结论边界

- 仅覆盖 Qwen3.5-4B text-only、单张 RTX 4070 SUPER 12 GB、`tensor_parallel_size=1`、eager、
  `max_num_seqs=2`、两条请求的固定 trace；不能外推到别的模型、卡、并发或 CUDA graph 路径；
- 抢占由 harness 在语义边界强制触发，**不是**自然 KV 压力下的调度决策。自然压力下的
  `RUNNING → SWAPPING_OUT → SWAPPED → RESTORING → RUNNING` 另有独立证据（4 个物理 KV 页、
  两条请求、2 次自动 swap），但那条 trace 不做性能计时；
- 四档中 A/B 与 C/D 分属两个进程，KV 池由启动 profiling 的显存余量决定，跨进程可能有个位数
  块的漂移（先前一轮 8K 格曾出现 88 / 90，本轮四档一致为 90）。该 trace 不触发自然 KV 压力，
  池大小差异不改变调度，但跨轮引用绝对值前要先核对每格记录的 `kv_blocks`；
- `resume ready` 的 `prefill_mid` 一列含未缓存 prompt 后缀的正常 prefill，不是纯恢复代价；
  跨档比较只应使用 `decode_mid` 一列；
- 本轮没有观察到 swap 与 recompute 的 crossover：1K–8K 全部长度点上 swap 都更便宜。
  crossover 只可能出现在 checkpoint 字节数远大于重算成本的更短上下文或更慢的 host 链路上，
  本轮没有测到，不做外推；
- §7.6 的微基准只覆盖一种 checkpoint 大小（64 block / 512 MiB）与两种极端 block table
  形状（全碎片 / 全连续），真实抢占的连续段长分布未测；
- GPU staging 是一个 `hybrid_swap_chunk_bytes` 大小的固定工作区，与 `max_model_len` 无关；
  pinned host 是 KV/GDN 共用的定长页池，一个 checkpoint 按真实 KV block 数和固定 GDN 页数
  一次领齐。页大小沿用 KV chunk；例如 16 MiB 页下 49.5 MiB GDN 占 64 MiB，接受 14.5 MiB
  尾页浪费以换取单 free list。容量不足在启动期或运行期以专用容量异常显式处理；
- 输出一致性只覆盖 greedy（`temperature=0`）解码与本节列出的六格配置，不构成质量结论；
- 未覆盖：prefix cache、active KV eviction、speculative decoding 与 swap 的组合（capability
  matrix 目前显式拒绝），TP>1、CUDA graph、vision/MTP 路径，以及 host checkpoint 的压缩、
  SSD 落盘或 proactive swap 策略。

## 8. 质量与正确性

### 8.1 日常 PPL 质量门禁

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

### 8.2 按需 task validation（历史）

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

## 9. 结论边界

- 仅覆盖 Qwen3-4B（§3–§6、§8）与 Qwen3.5-4B text-only（§7），以及一张 RTX 4070 SUPER 12 GB，
  不能外推到其它 GPU 或模型；两个模型的三级链路不同，§5 的 active eviction 与 §7 的
  hybrid-state swap 不可互相引用；
- open-loop runner 与 `engine.step()` 同线程，请求只能在 scheduler 迭代边界入场；这段延迟已计入 TTFT，驱动开销仍未与引擎分离；
- serving workload 以固定长度 synthetic 请求为主，不代表真实在线到达分布；
- serving 结果须结合 queue、KV、preemption 与 recompute 时间序列判读；没有新的 confirmation 结果前，不对 KV 容量推导 serving 收益；
- kernel 加速、KV 容量和端到端吞吐是三个不同层级，不应互相替代；
- 不同 `max_num_seqs`、`max_num_batched_tokens`、CUDA graph 状态、KV block size 或运行批次的
  绝对容量不可横向拼表——后两个旋钮会经启动 profiling 的 activation 峰值改变 KV 池大小；
- 部分微基准只有少量重复，个位数百分比差异应按噪声读取；
- serving 旧协议的 JSON 与结论不与新 schema 兼容；正式结果必须保留新 JSON 和 manifest，并满足 §3.2 的样本门槛；
- §4.2 的 kernel 表整表为修复前数据，不与 §4.1 并列；
- §5.2 的 8K 主实验只覆盖单波闭环 workload，尚未验证持续到达/open-loop 压力或更长 decode；
- 当前实现没有可报告的 long-context quality-loss 样本，不能用旧固定预算实现的 GSM8K 或 needle
  结果替代；
- 驱逐与 CUDA graph decode 的组合没有测试覆盖；当前 8K 结论在 eager 下取得；
- §7 的抢占由 benchmark 在语义边界强制触发，不是自然 KV 压力下的调度决策；异步相对同步
  swap 没有测到优势，该结论只对本轮的两请求 trace 成立；
- §7 的原始 JSON 与 manifest 在本地 `data/hybrid_swap/`（按 `.gitignore` 不入库）：
  context 扫描 `context-sweep.json`、支持组合矩阵 `supported-matrix.json`；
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
  `logs/bench-2026-09-03/`，历史 task validation 在 `data/quality-eval-local/`，§8.1 的 PPL
  JSON 与 manifest 在 `data/ppl/`；三个目录均按 `.gitignore` 不入库。

## 10. 验证

当前实现可通过以下命令验证：

```bash
uv sync --extra dev
uv run python -m compileall -q myvllm operators tests/benchmarks/ppl_eval.py
uv run pytest tests/benchmarks/test_ppl_eval.py -q
uv run pytest tests/benchmarks/test_hybrid_swap_bench.py -q
uv run pytest tests/engine/hybrid_swap -q
uv run pytest tests -q -m "not gpu"
uv run pytest tests -q
```
