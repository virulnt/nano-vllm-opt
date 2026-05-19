# W8A8-FP8 vs W8A8-INT8 vs BF16：Qwen3-4B 端到端对照（RTX 4070 SUPER）

> 运行日期：2026-08-19。硬件：NVIDIA GeForce RTX 4070 SUPER 12 GB；驱动 610.57.04；
> CUDA 12.8；PyTorch 2.10.0+cu128；Triton 3.6.0；commit `e8901f7d192a`，工作区有未提交的
> benchmark 改动（完整 dirty 列表、命令行、输入指纹见 manifest）。
>
> 本报告有**五个批次**的运行，各自独立落盘（清单见第七节），批次之间不可拼表：
> ①单流矩阵 `data/fp8-perf-matrix.json`；②同两格的重复性核查
> `data/fp8-perf-matrix-recheck.json`；③并发 ladder `data/fp8-serving-*.json`；
> ④冷/暖 `auto_probe` 缓存对照 `data/fp8-probe-cache-*.json`；⑤GSM8K 质量
> （`logs/fp8-gsm8k-recovery.log`，该入口尚未接结构化落盘，没有 run manifest）。
> 前四批的 manifest 均为 `official: true`。

## 〇、结论

三条权重血缘在同一张卡、同一份 KV 配置（FP16 KV、block=16、eager、`util=0.9`）下：

1. **显存侧 FP8 与 INT8 没有区别。** KV 池分配瞬间的运行期权重占用为 4.195 GiB（FP8）
   vs 4.202 GiB（INT8）vs 7.573 GiB（BF16）；2K 格的 KV 池 token 容量 36,864 / 36,688 /
   13,280，FP8 与 INT8 相差 0.5% 以内。选 FP8 还是 INT8 **不是显存问题**，是计算与质量问题。
2. **长 prompt 预填充（TTFT）FP8 更慢，长上下文追平。** 相对 INT8：2K **+37%**
   （暖 `auto_probe` 缓存；冷缓存那一次是 +57%，差别已定位到 probe 后效，见 2.7 节）、
   4K +26%（两次一致）、8K +13.8%、16K −5.2%。两者相对 BF16 都更快：2K/4K/8K 三格
   INT8 为 −56.6% / −49.5% / −37.9%，FP8 为 −40.9%（暖缓存 146.0 ms）/ −36.4% / −29.3%。
3. **解码（TPOT）FP8 稳定略优于 INT8（4~10%）。** 单流矩阵相对 INT8：2K −4.2%、
   4K −3.6%、8K +1.8%、16K +1.4%；并发 ladder 上 FP8 的稳态 TPOT 全程低 4~10%。两条
   W8A8 在 ≤4K 都**慢于 BF16**（2K 时 +38.1% / +32.4%），到 8K 才反超（−16.5% / −15.0%）
   ——这是 W8A8 解码的既有性质，不是 FP8 引入的。
4. **serving 负载（512 prompt + 256 输出）上 FP8 反而全程快于 INT8**：吞吐 +10.5% /
   +9.5% / +4.5%（并发 1/8/32），c=32 的 TTFT p50 低 9.7%。与第 2 条不矛盾——该负载被
   解码主导，第 2 条测的是长 prompt 的预填充（见 2.6 节）。
5. **单序列能跑通的最长格由 KV 池决定**：本网格（2K/4K/8K/16K/32K）里 BF16 止于 8K，
   两条 W8A8 都到 16K，32K 三条全部失败（见 2.8 节：是 KV 容量不足，不是 CUDA OOM）。
   网格是 2 的幂，真实上限落在相邻两格之间，本轮没有细分。
6. **GSM8K 上三条血缘没有可见质量差别。** 200 样本、5-shot：BF16 0.860、INT8 0.890、
   FP8 0.870，差值全在抽样噪声（±2.4 pt）内，不支持精度排序（第四节）。

一句话：在本卡本模型上，FP8 相对 INT8 **买不到显存、质量也测不出差别，性能则取决于
形状**——解码与短 prompt 的 serving 负载上快 4~10%，长 prompt 预填充上慢 14~37%。因此
"选 INT8 还是 FP8"在本项目里是**按负载形状**决定的工程问题，不是一条全局优劣结论。

## 一、Setup

| 项 | 值 |
| --- | --- |
| 模型 | Qwen3-4B（36 层，hidden 2560，qkv N=6144，gate_up N=9728） |
| B0 权重 | `~/huggingface/Qwen3-4B`，无 `quantization_config` |
| B1 权重 | `~/huggingface/w8a8-community/llmc-a0.8`，compressed-tensors `int-quantized` 0.17.1 |
| B4 权重 | `~/huggingface/qwen3-4b-fp8`，compressed-tensors `float-quantized`（FP8_DYNAMIC）0.17.1 |
| KV | 三条统一 FP16 KV，`kvcache_block_size=16` |
| 执行 | `enforce_eager=True`、`tensor_parallel_size=1`、`gpu_memory_utilization=0.9` |
| FP8 后端 | `w8a8_fp8_gemm_backend="auto_probe"`（按 shape × M 区间实测选后端） |
| 负载 | 每格 batch=1，prompt = 长度 − 64 的随机 token，greedy + `ignore_eos`，输出 32 token |
| 配额 | `max_model_len` 与 `max_num_batched_tokens` 都按本格长度给（prompt 单块预填充） |
| 计时 | 每格先 `warmup_shapes` 覆盖本格全部 M，再计时一次；TPOT 取稳态均值 |

血缘分离：B1 与 B4 是两份不同产物文件，`format` 已写进 manifest 的
`benchmark_config.lineage`，不是同一份产物换个开关读出来的。

## 二、Results

2.1–2.4 的表由 `benchmarks/perf_matrix.py:format_matrix` 直接渲染；2.5–2.9 是同几份 JSON
里对应字段的整理，没有任何手工输入的数字。

### 2.1 KV 池容量（token）

| 配置 | 2K | 4K | 8K | 16K | 32K |
|---|--:|--:|--:|--:|--:|
| B0 BF16 + FP16 KV | 13,280 | 12,256 | 9,968 | 失败 | 失败 |
| B1 W8A8-INT8 + FP16 KV | 36,688 | 35,696 | 33,632 | 29,504 | 失败 |
| B4 W8A8-FP8 + FP16 KV | 36,864 | 35,696 | 33,632 | 29,504 | 失败 |

### 2.2 峰值显存（GB）

| 配置 | 2K | 4K | 8K | 16K | 32K |
|---|--:|--:|--:|--:|--:|
| B0 | 10.257 | 10.279 | 10.285 | 失败 | 失败 |
| B1 | 10.075 | 10.087 | 10.098 | 10.119 | 失败 |
| B4 | 10.093 | 10.087 | 10.098 | 10.119 | 失败 |

峰值几乎相等是 `gpu_memory_utilization=0.9` 的直接后果：KV 池按剩余显存填满，权重省下来的
显存立刻变成更多 KV 块。**权重精度的收益应读第一张表（容量），不是这一张。**

### 2.3 首字延迟（ms，batch=1）

| 配置 | 2K | 4K | 8K | 16K | 32K |
|---|--:|--:|--:|--:|--:|
| B0 | 247.0 | 538.9 | 1238.8 | 失败 | 失败 |
| B1 | 107.2 | 271.9 | 769.5 | 2556.7 | 失败 |
| B4 | 168.8\* | 342.8 | 875.8 | 2423.2 | 失败 |

\* 该格是本机第一次对 Qwen3-4B 做 `auto_probe`，含一次性 probe 后效；暖缓存下为
146.0 ms（2.7 节有冷/暖各两次的对照实验）。其余 B4 格均为暖缓存。

### 2.4 逐 token 延迟（稳态均值，ms）

| 配置 | 2K | 4K | 8K | 16K | 32K |
|---|--:|--:|--:|--:|--:|
| B0 | 24.4 | 30.2 | 42.2 | 失败 | 失败 |
| B1 | 33.7 | 34.5 | 35.2 | 58.4 | 失败 |
| B4 | 32.3 | 33.3 | 35.8 | 59.3 | 失败 |

### 2.5 单流输出吞吐（token/s，分母为含预填充的整段墙钟）

| 配置 | 2K | 4K | 8K | 16K |
|---|--:|--:|--:|--:|
| B0 | 31.89 | 21.69 | 12.57 | 失败 |
| B1 | 27.77 | 23.85 | 17.20 | 7.33 |
| B4 | 27.34 | 23.28 | 16.10 | 7.51 |

这是 **batch=1 单流**吞吐，只有 32 个输出 token，因此被 TTFT 主导，不能读成 serving 吞吐；
并发吞吐见 2.6 节。

### 2.6 并发吞吐（concurrency ladder，另一批次）

工作负载与既有 serving 报告同口径：每格同时提交 `concurrency` 条互不相同的 synthetic
请求，每条 512 prompt token + 256 生成 token，greedy + `ignore_eos`，1 次 warmup、3 次正式
重复、逐标量取中位数，`kvcache_block_size=16`、eager、`util=0.9`。三条基线各起独立进程，
各自有 official manifest（`data/fp8-serving-{bf16,w8a8_int8,w8a8_fp8}.json`）。

| 配置 | 并发 | 输出吞吐 tok/s | TTFT p50 | TTFT p99 | 稳态 TPOT | 抢占 | 最大同时 forward | KV 池 token |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| B0 BF16 | 1 | 49.5 | 59.7 ms | 59.7 ms | 20.04 ms | 0 | 1 | 5,776 |
| B0 BF16 | 8 | 294.5 | 457.3 ms | 457.4 ms | 22.91 ms | 1 | 8 | 5,968 |
| B0 BF16 | 32 | 314.9 | 7,162 ms | 20,420 ms | 22.05 ms | **12** | **11** | 5,968 |
| B1 W8A8-INT8 | 1 | 28.9 | 36.4 ms | 36.4 ms | 34.63 ms | 0 | 1 | 29,920 |
| B1 W8A8-INT8 | 8 | 227.6 | 220.2 ms | 220.2 ms | 34.43 ms | 0 | 8 | 29,920 |
| B1 W8A8-INT8 | 32 | 817.3 | 1,315 ms | 1,315 ms | 34.14 ms | 0 | 32 | 29,920 |
| B4 W8A8-FP8 | 1 | **31.9** | 38.8 ms | 38.8 ms | **31.31 ms** | 0 | 1 | 29,920 |
| B4 W8A8-FP8 | 8 | **249.2** | 269.6 ms | 269.6 ms | **31.17 ms** | 0 | 8 | 29,920 |
| B4 W8A8-FP8 | 32 | **854.4** | **1,188 ms** | **1,188 ms** | 32.93 ms | 0 | 32 | 29,920 |

两条独立结论：

1. **W8A8（两条血缘都算）相对 BF16 的并发收益来自驻留边界，不是算得更快。** BF16 的
   KV 池只有 5,968 token，32 并发需要 32×768 = 24,576 token，于是出现 12 次抢占、最多只有
   11 条同时 forward、TTFT p99 涨到 20.4 s；两条 W8A8 的池 29,920 token 能装下全部 32 条，
   零抢占。c=32 吞吐 817 / 854 vs 315 tok/s（2.6× / 2.7×）。
2. **在这个 serving 负载上 FP8 全程快于 INT8**：吞吐 +10.5% / +9.5% / +4.5%（c=1/8/32），
   稳态 TPOT 低 4~10%，c=32 的 TTFT p50 低 9.7%。

**这与上一小节"FP8 预填充更贵"并不矛盾，两者的 M 不同**：本负载每条请求只预填充
512 token，却要解码 256 步，墙钟被解码主导（c=1 时 TTFT 39 ms vs 解码约 8 s）；而
`perf_matrix` 的格是一次 1984~16384 token 的长预填充 + 只有 32 个解码 token。FP8 的优势
区间在小 M（解码、短 prompt），劣势区间在大 M（长 prompt 预填充）——这正是 Commit 6
`auto_probe` 逐区间选后端所描述的形状依赖，在端到端两种负载上各被验证了一次。

顺带一条跨批次一致性证据：本轮 B1 c=32 的 817.3 tok/s 与既有 serving 报告（不同
revision、同工作负载）的 812.3 tok/s 相差 0.6%，说明该 ladder 的吞吐口径可重复。

### 2.7 重复性核查，以及 2K 那一格差异的真正来源

矩阵每格只测一次，所以把 FP8/INT8 差距最大的四格（2K、4K × B1、B4）完整重跑了一遍
（`data/fp8-perf-matrix-recheck.json`，同样是 official manifest）：

| 格 | TTFT run1 | TTFT run2 | TPOT run1 | TPOT run2 |
|---|--:|--:|--:|--:|
| B1 @2K | 107.2 ms | 106.3 ms | 33.71 ms | 33.84 ms |
| B4 @2K | 168.8 ms | **146.0 ms** | 32.30 ms | 31.83 ms |
| B1 @4K | 271.9 ms | 266.2 ms | 34.51 ms | 34.00 ms |
| B4 @4K | 342.8 ms | 335.1 ms | 33.29 ms | 32.03 ms |

INT8 两格都在 2% 内复现，4K 的 FP8/INT8 比值两次为 +26.1% / +25.9%，唯独 **B4@2K 差了
13.5%**。这一格不是随机抖动，而是**冷/暖 `auto_probe` 磁盘缓存的确定性差别**：run 1 里
B4@2K 是这台机器上第一次对 Qwen3-4B 的四类 shape 做 probe（此前缓存里只有 0.6B 探针的
条目），之后的 B4 格都命中磁盘缓存。用 `NANO_VLLM_FP8_AUTO_PROBE_CACHE` 指向临时缓存
文件、交替删/留它做的对照实验（各 official，`data/fp8-probe-cache-{cold1,warm1,cold2,warm2}.json`）：

| 缓存状态 | TTFT | 稳态 TPOT |
|---|--:|--:|
| 冷（本次运行内 probe） | 167.3 ms / 165.8 ms | 31.16 / 31.70 ms |
| 暖（命中磁盘缓存） | 146.0 ms / 146.4 ms | 30.68 / 30.86 ms |

冷暖各两次、组内差 <1%、组间稳定差约 **+20 ms（+14%）**，且顺序是 冷→暖→冷→暖，
排除了单调漂移（热机、显存碎片累积）。结论：

- **B4@2K 该用暖缓存的 146 ms**：那才是稳态部署会看到的数字，对应 FP8/INT8 **+37%**；
  168.8 ms 里含一次性的 probe 后效。矩阵其余 B4 格（4K/8K/16K）本来就是暖缓存。
- probe 本身发生在 `warmup_shapes` 阶段、不在计时区间内，却仍让**紧随其后的第一次
  预填充**慢约 20 ms。机制未定位（候选：probe 跑完 15 个 M 点 × 2 后端 × 4 shape 的重
  GEMM 后的时钟/功耗状态、分配器碎片、L2 与指令缓存状态），本轮只确认了它由"本次运行
  内是否发生 probe"决定，不是随机噪声。
- 运维含义：`auto_probe` 的磁盘缓存冷启动时，第一个请求会多付这 20 ms 量级的代价；
  缓存按运行时签名失效后同理。这不是错误路径，只是首次代价要计入容量规划。
- TPOT 四格两次都在 1.5% 内，FP8 略优于 INT8 的方向两次一致。

### 2.8 失败格的真实原因（不是 CUDA OOM）

| 格 | 实得块数 | 该长度需要 | 失败点 |
|---|--:|--:|---|
| B0 @16K | 331 | 1,024 | `scheduler.py` 的 `assert scheduled_seqs`——池装不下这条序列，永远排不进去 |
| B1/B4 @32K | 1,328 / 1,329 | 2,048 | 同上 |
| B0 @32K | — | 2,048 | `model_runner.py:301` 的 `assert num_kvcache_blocks > 0`——池根本建不起来 |

`op_perf` 有意把 `AssertionError` 一并记进失败集合，但**这些格不是显存耗尽的证据**：
失败时可用显存还剩不少，受限的是"该长度需要的块数 > 池里有的块数"。渲染表因此把真
CUDA OOM 与其它失败分开标（`failure_mark`），历史 JSON 同样按此规则重新渲染。

### 2.9 KV 池预算审计

三条基线的权重路径互不相同，审计的"同组互比"退化为每组一格，**跨配置块数比不由审计
自动担保**。可比性由环境占用给出：三条的 `env_occupied_bytes` 在 854–895 MiB 之间
（差 <5%），预算分子的差异因此主要来自权重大小本身，而不是桌面显存漂移。

| 长度 | 配置 | 实得块数 | 预算 MiB | 环境占用 MiB |
|---|---|--:|--:|--:|
| 2K | B0 / B1 / B4 | 830 / 2,293 / 2,304 | 1,869 / 5,161 / 5,186 | 890 / 854 / 895 |
| 8K | B0 / B1 / B4 | 623 / 2,102 / 2,102 | 1,403 / 4,731 / 4,731 | 890 / 864 / 864 |
| 16K | B0 / B1 / B4 | 331 / 1,844 / 1,844 | 747 / 4,150 / 4,150 | 890 / 884 / 884 |

## 三、Attribution：kernel 级差距解释了解码，没解释预填充

用 Commit 6 的 kernel 级归因（[`data/fp8-gemm-attribution.json`](../../../data/fp8-gemm-attribution.json)，
**另一批次**运行）把四类投影的 GEMM 耗时按 36 层求和，与本轮端到端差值对照：

| 区间 | kernel 级预测（FP8 − INT8） | 端到端实测差 | 是否解释得通 |
|---|--:|--:|---|
| 解码 M=1（每 token 全部 GEMM） | −0.7 ms | TPOT@2K −1.4 ms | 同号同量级，解释得通 |
| 预填充 M=2048（一次 prefill 全部 GEMM） | +9.0 ms | TTFT@2K +39.7 ms（暖缓存口径） | **只解释约 23%** |

2K 格的真实 prefill 是 M=1984（prompt = 2048 − 64），上表取归因网格上最近的 M=2048。

M=1 时 `auto_probe` 给 qkv/o/down 选 `scaled_mm`、gate_up 选 `triton_epilogue`，FP8 每层
GEMM 合计 0.1144 ms vs INT8 0.1344 ms——FP8 在解码区间确实更快，端到端也确实更快。

缺口不是"FP8 没走生产者融合"：本轮用默认 `w8a8_producer_fusion=True`，同一份 FP8 产物在
Commit 6 的端到端验证里三项融合能力位均为 `true`（该验证与本轮是不同批次运行）。

kernel 级在 M ∈ [128, 2048] 上 FP8 GEMM **一致地慢 7%~10%**（每 36 层：128→+1.17 ms、
256→+1.28 ms、512→+2.34 ms、1024→+4.96 ms、2048→+8.98 ms，四类投影全走
`triton_epilogue`）。这解释了 2.6 节 serving ladder 为什么不能靠 GEMM 归因：那里每条请求
只预填充 512 token（GEMM 上 FP8 吃亏约 2.3 ms），却要跑 256 步解码（每步 FP8 占便宜），
**净效果由解码主导**，与端到端观测到的 FP8 更快一致。

M=2048 时四类投影全部选 `triton_epilogue`，FP8 每层 3.550 ms vs INT8 3.301 ms（+7.6%），
×36 层 = +9.0 ms，而实测 TTFT 差 39.7 ms（暖缓存）。**剩下的四分之三本轮没有归因到具体阶段**，且两批
数据的绝对值本身不可直接相减：微基准给出的 INT8 纯 GEMM 合计（118.8 ms/36 层）已经
超过引擎实测的整段 INT8 预填充 TTFT（107.2 ms），说明微基准的绝对耗时偏高（每次调用
的固定开销、L2 状态与引擎内不同）。要闭合它需要在引擎内做同口径的算子级 profile
（`benchmarks/operator_attribution.py` 目前只认 `w8a8_fp16kv`/`w8a8_int8kv` 两个标签，
未扩到 FP8），本轮未做。

## 四、Quality / Correctness

### GSM8K（lm-eval 5-shot，`exact_match,flexible-extract`，limit=200）

同一份 FP16 分母、同一次运行、同一套任务配置，五列一起跑出：

| 配置 | 分数 | Δ vs BF16 | Recovery |
|---|--:|--:|--:|
| B0 BF16 + FP16 KV | 0.860 | — | — |
| B1 W8A8-INT8 + FP16 KV | 0.890 | +3.0 pt | 103.5% |
| B4 W8A8-FP8 + FP16 KV | 0.870 | +1.0 pt | 101.2% |
| B2 BF16 + INT8 KV | 0.850 | −1.0 pt | 98.8% |
| B3 W8A8-INT8 + INT8 KV | 0.875 | +1.5 pt | 101.7% |

**这些差值全部落在抽样噪声内，不支持"谁更准"的排序。** 200 样本、命中率 ≈0.87 时单列
的标准误约 ±2.4 pt（`sqrt(p(1−p)/n)`），而最大列间差是 4.0 pt（0.850 vs 0.890）。可支持的
结论只有一条：**三条权重血缘在 GSM8K 上都没有出现可见的质量塌陷**，FP8 也没有。

补充一条不可忽略的稳定性证据。`README.md`「下游任务 Recovery%」记的是同一入口、同一
`llmc-a0.8` 产物、同一 `limit=200`：FP16 0.860 / W8A8 0.855。本轮 **FP16 复现出完全相同的
0.860，而 W8A8 变成 0.890**。也就是说原精度路径跨 engine revision 逐样本可复现，量化路径
不可——`kvcache_block_size` 与融合核都变过，贪心解码的数值路径随之改变。结论：**量化列的
分数只能在同一次运行内横比，不能跨 revision 相减**，本节五列正是同一次运行。

### 数值正确性

本轮不重复 Commit 3–6 的 kernel 对拍结论：FP8 量化核、FP8 GEMM 两个后端、producer
fusion 的三层判据与容差断言由 `tests/kernels/test_fp8_gemm.py`、
`tests/quantization/test_fp8_backend_resolution.py` 覆盖，全量回归在本轮改动后重跑通过
（第六节）。

## 五、Limitations（本轮明确未覆盖）

1. **质量只测了 GSM8K 一项、200 样本。** ARC-Challenge（既有 W8A8 的最敏感项）与
   HellaSwag 没跑 FP8 列；长上下文质量（needle）没跑 FP8。"没测出差别"不等于"无损"。
2. **CUDA graph 未测。** 全部 eager。W8A8 解码在 ≤4K 慢于 BF16 的结论可能被图捕获改变。
3. **INT8 KV 轴未与 FP8 权重组合。** 本轮三条基线统一 FP16 KV，为的是把权重血缘单独
   隔离出来；FP8 权重 × INT8 KV 这一格没有跑过。
4. **32K 未取得任何成功格**，因此没有 32K 的性能或质量结论。
5. **预填充差距未归因到段**（第三节）。
6. **单流矩阵每格只跑一次**（`repeats=1`）。2.7 节把 2K 那格的 13.5% 差异定位成了冷/暖
   probe 缓存，但矩阵里未重跑的格（8K/16K）没有同类核查，其个位数百分比差异不应当成
   确定结论。并发 ladder 是 3 次重复取中位数，不受此限。
7. **并发 ladder 只有一种请求形状**（512 prompt + 256 输出、一次性同时提交）。长 prompt
   的并发场景（FP8 预填充劣势会被放大）没有测。
7. 质量运行与性能矩阵是两个批次、两套入口，质量运行没有 run manifest（与既有质量报告
   的口径一致），不能与性能表拼成同一张表。

## 六、Reproduction

```bash
# 性能矩阵（约 25 分钟，15 格各起一个子进程）
.venv/bin/python -m benchmarks.perf_matrix \
  --fp ~/huggingface/Qwen3-4B \
  --w8a8 ~/huggingface/w8a8-community/llmc-a0.8 \
  --fp8 ~/huggingface/qwen3-4b-fp8 \
  --labels fp16,w8a8_fp16kv,w8a8_fp8_fp16kv \
  --out data/fp8-perf-matrix.json

# 差距最大的四格重跑（2.7 节）
.venv/bin/python -m benchmarks.perf_matrix \
  --fp ~/huggingface/Qwen3-4B \
  --w8a8 ~/huggingface/w8a8-community/llmc-a0.8 \
  --fp8 ~/huggingface/qwen3-4b-fp8 \
  --labels w8a8_fp16kv,w8a8_fp8_fp16kv --lengths 2048,4096 \
  --out data/fp8-perf-matrix-recheck.json

# 并发 ladder（每条权重一次，约 8 分钟）
.venv/bin/python -m benchmarks.bench_serving --model ~/huggingface/Qwen3-4B \
  --quantization none --kvcache-dtype fp16 --concurrency 1,8,32 \
  --prompt-tokens 512 --output-tokens 256 --warmup-runs 1 --repeats 3 \
  --json data/fp8-serving-bf16.json
# 另两条把 --model/--quantization 换成 llmc-a0.8 + w8a8、qwen3-4b-fp8 + w8a8_fp8

# 冷/暖 auto_probe 缓存对照（2.7 节）：cold 前先删缓存文件，warm 直接复用
NANO_VLLM_FP8_AUTO_PROBE_CACHE=/tmp/probe-cache.json .venv/bin/python -m benchmarks.perf_matrix \
  --fp ~/huggingface/Qwen3-4B --w8a8 ~/huggingface/w8a8-community/llmc-a0.8 \
  --fp8 ~/huggingface/qwen3-4b-fp8 --labels w8a8_fp8_fp16kv --lengths 2048 \
  --out data/fp8-probe-cache-cold1.json

# GSM8K 质量（三条血缘 + 两条 INT8 KV 列）
.venv/bin/python scripts/eval_recovery.py \
  --fp ~/huggingface/Qwen3-4B \
  --w8a8 ~/huggingface/w8a8-community/llmc-a0.8 \
  --fp8 ~/huggingface/qwen3-4b-fp8 \
  --tasks gsm8k --limit 200 --max-model-len 4096

# 回归
uv run pytest tests -q
```

FP8 产物由 `scripts/export_fp8_probe.py --src ~/huggingface/Qwen3-4B --dst ~/huggingface/qwen3-4b-fp8`
导出（llm-compressor `FP8_DYNAMIC` 预设，`ignore=["lm_head"]`）。

## 七、Artifacts

- `data/fp8-perf-matrix.json` + `.manifest.json`：单流矩阵（2.1–2.5、2.8、2.9），official。
- `data/fp8-perf-matrix-recheck.json` + `.manifest.json`：重复性核查（2.7），official。
- `data/fp8-serving-{bf16,w8a8_int8,w8a8_fp8}.json` + 各自 `.manifest.json`：并发 ladder
  （2.6），三份均 official。
- `data/fp8-probe-cache-{cold1,warm1,cold2,warm2}.json` + 各自 `.manifest.json`：冷/暖
  `auto_probe` 缓存对照（2.7），四份均 official。
- `data/fp8-gemm-attribution.json` + `.manifest.json`：Commit 6 的 kernel 级归因，第三节引用。
- `logs/fp8-perf-matrix.log`、`logs/fp8-perf-matrix-recheck.log`、
  `logs/fp8-serving-ladder.log`：三次运行的完整 stdout（含逐格状态与渲染表）。
- `logs/fp8-gsm8k-recovery.log`：GSM8K 运行的完整 stdout（该入口无 run manifest）。

上述 `data/` 与 `logs/` 都是本地生成物（`.gitignore` 锚定），复现命令见第六节。
