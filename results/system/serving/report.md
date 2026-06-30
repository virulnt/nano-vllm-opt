# Qwen3-4B on RTX 4070 SUPER：KV memory pressure performance narrative

> 运行日期：2026-08-17。硬件：NVIDIA GeForce RTX 4070 SUPER 12 GB；驱动
> 610.57.04；CUDA 12.8；PyTorch 2.10.0+cu128；Triton 3.6.0。
>
> 本文只汇总本次真实运行。端到端 serving 的结构化事实源在
> [`data/perf_narrative/`](../../../data/perf_narrative/)；每份文件旁都有 manifest。prefix
> 与 needle 入口尚未接入结构化落盘，它们的完整 stdout/stderr 保留在
> [`logs/perf_narrative/`](../../../logs/perf_narrative/)，不能与 serving JSON 混作同一统计批次。
>
> serving 矩阵均为 commit `94e5c0e7d372`、工作区有未提交 benchmark 改动时运行；完整
> dirty-file 列表、模型/产物身份、命令行和 synthetic workload fingerprint 见各自 manifest。
> kernel 与 eviction 运行在 commit `10b4eafaac4a`；其 manifest 没有 dataset fingerprint，
> 因而作为本轮归因证据，而非可跨运行的 official serving 表。

## 〇、结论边界

本轮支持的因果链是：

```text
INT8 KV
  → 每 token KV 147,456 B → 76,032 B（含 per-token-head scale/zero）
  → 同权重下 KV 池 token 容量约 2×
  → 较高并发时更少抢占/重预填充、更多同时 forward 的请求
  → 同一 synthetic workload 的总 output throughput 提升
```

这不是“INT8 KV 单请求更快”的结论。单请求和低并发下，INT8 反量化有可测开销；收益在
KV 已限制调度器同时驻留请求数时兑现。W8A8 的作用也要独立解释：它主要释放权重显存，
把同卡的 FP16-KV 容量从约 7 条工作负载序列提高到约 38 条；INT8 KV 再把后者提高到约
74 条（本节的主矩阵）。

## 一、Baseline：固定 serving workload 的四组矩阵

**工作负载。** 每格同时提交 `concurrency ∈ {1,4,8,16,32}` 条互不相同的 synthetic
请求；每条 `512 prompt token + 256 generated token`，greedy + `ignore_eos=True`。每格独立
进程，`gpu_memory_utilization=0.9`、`kvcache_block_size=16`、eager、1 次 warmup、3 次正式
重复且逐标量取中位数。普通 serving 表会在每次 run 前清除前缀哈希元数据；prefix reuse
只在第三节的专用 workload 中测量。

`preemptions` 是调度器在本 run 内因 KV block 不足执行的抢占次数。它是容量压力证据：
请求最终能够完成，并不代表它们曾同时驻留；因此“最大完成并发”不能被误写为容量上限。

| 配置 | KV B/token | KV 池 token | 该负载的理论 seq 容量 | 首次出现抢占的提交并发 | 32 并发 output tok/s | 32 并发最大同时 forward seq | 32 并发 TTFT p50 / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0：BF16 + FP16 KV | 147,456 | 5,664 | 7 | 8 | 307.4 | 11 | 7.28 s / 20.67 s |
| B2：BF16 + INT8 KV | 76,032 | 11,056 | 14 | 16 | **482.7** | 21 | 1.21 s / 9.72 s |
| B1：W8A8 + FP16 KV | 147,456 | 29,632 | 38 | 未在 32 内出现 | **812.3** | 32 | 1.32 s / 1.32 s |
| B3：W8A8 + INT8 KV | 76,032 | 57,536 | 74 | 未在 32 内出现 | 725.7 | 32 | 1.33 s / 1.33 s |

来源：[`serving-bf16-fp16kv.json`](../../../data/perf_narrative/serving-bf16-fp16kv.json)、
[`serving-bf16-int8kv.json`](../../../data/perf_narrative/serving-bf16-int8kv.json)、
[`serving-w8a8-fp16kv.json`](../../../data/perf_narrative/serving-w8a8-fp16kv.json)、
[`serving-w8a8-int8kv.json`](../../../data/perf_narrative/serving-w8a8-int8kv.json)。

### 1.1 Diagnosis：同 BF16 权重下，INT8 KV 改变的是并发驻留边界

在 B0/B2 中，权重、模型、prompt/output、调度配置都相同，只换 KV storage dtype：

- KV payload + qparams 后实际字节从 147,456 降到 76,032 B/token（**−48.4%**）；
- 池容量从 5,664 升至 11,056 token（**1.95×**）；
- B0 在提交 8 条请求时已发生抢占，B2 在 8 条时仍为 0；B2 到 16 条才开始抢占；
- 32 并发时，B2 的最大同时 forward 请求为 21（B0 为 11），整段 output throughput
  482.7 tok/s（B0 为 307.4 tok/s，**+57.0%**），TTFT p50 1.21 s（B0 为 7.28 s）。

低并发不把 INT8 写成“免费提速”：1 并发的 B2 为 45.3 tok/s，低于 B0 的 48.4 tok/s；
4 并发也为 172.1 对 176.9 tok/s。此时两者均没有抢占，INT8 KV 的反量化开销没有被容量
收益抵消。8 并发后 B0 已进入抢占而 B2 尚未进入，曲线才反转（309.9 对 263.5 tok/s）。

### 1.2 W8A8 与 INT8 KV 是正交的显存杠杆

B1/B3 的模型权重占用约 4.30 GiB，B0/B2 约 7.76 GiB；因此 FP16 KV 下理论容量已从
7 提升到 38 条工作负载序列。固定 W8A8 权重只换 KV precision，容量再从 38 升到 74
（**1.95×**）。主矩阵在 32 并发仍未触及这两档的驻留边界，不能据此声称 B3 吞吐高于
B1：该 workload 上 B3 的 output tok/s 反而略低（725.7 vs 812.3），符合 INT8 decode
consumer 的额外算术成本。

## 二、Optimization：对齐 `max_num_seqs=64` 的压力格

为了在同一 W8A8 产物和同一 `max_num_seqs=64` 配置下实际触发容量压力，另跑了
48/64 并发。该配置在模型启动时保留更大的 activation warmup 峰值（约 2.56 GiB），故
KV 池绝对值不能和第一节 `max_num_seqs=32` 的表横比；下表内两档的权重、目标并发、
activation reservation 和其它参数一致，只有 KV dtype 不同。

| KV 配置 | 提交并发 | 理论 seq 容量 | 最大同时 forward seq | preemptions | output tok/s | TTFT p50 / p99 |
|---|---:|---:|---:|---:|---:|---:|
| W8A8 + FP16 KV | 48 | 28 | 42 | 14 | 573.4 | 2.46 s / 12.55 s |
| W8A8 + INT8 KV | 48 | 54 | **48** | **0** | **945.7** | 2.96 s / 2.96 s |
| W8A8 + FP16 KV | 64 | 27 | 41 | 14 | 718.3 | 2.49 s / 13.74 s |
| W8A8 + INT8 KV | 64 | 55 | 64 | 9 | 835.4 | 3.88 s / 3.88 s |

来源：[`serving-w8a8-fp16kv-capacity.json`](../../../data/perf_narrative/serving-w8a8-fp16kv-capacity.json)、
[`serving-w8a8-int8kv-capacity.json`](../../../data/perf_narrative/serving-w8a8-int8kv-capacity.json)。

48 并发是最干净的 attribution 点：FP16 KV 已有 14 次抢占，只能最多把 42 条放入一次
forward；INT8 KV 零抢占且 48 条全进入 forward，吞吐 945.7 对 573.4 tok/s（**+64.9%**）。
这条差异不能归给 W8A8 kernel，因为两格使用同一 W8A8 artifact；也不能归给 prefix
cache，因为 ordinary serving run 显式清除了前缀元数据。它支持“KV 容量 → scheduler
batch → system throughput”的主叙事。

64 并发时 INT8 KV 也开始出现 9 次抢占，说明 48 不是可任意外推的“永久容量”；本轮没有
扫描 48 与 64 之间的精确零抢占边界。

## 三、Prefix Cache：热命中减少重复 prefill

独立的冷/热 workload：同引擎串行询问同一文档，第二问使用不同 suffix；doc 分别为
4K/8K/16K，完整块命中数与理论值相等。下面列主打 B3；完整 4 组 stdout 在
[`prefix-ttft-4k8k16k.log`](../../../logs/perf_narrative/prefix-ttft-4k8k16k.log)。

| B3 W8A8 + INT8 KV 文档长度 | 冷 TTFT | 热 TTFT | 命中 / 理论块 | 跳过 prefill token | 冷÷热 |
|---|---:|---:|---:|---:|---:|
| 4K | 267.7 ms | 44.7 ms | 252 / 252 | 4,032 | 6.0× |
| 8K | 755.2 ms | 54.3 ms | 508 / 508 | 8,128 | 13.9× |
| 16K | 2.52 s | 92.7 ms | 1,020 / 1,020 | 16,320 | 27.2× |

这一节证明的是 **prefix hit 避免重复 prefill**，不是 INT8 KV 本身加快 decode。B3 的
热 TTFT 在 16K 下仍高于 B1 W8A8 + FP16 KV（92.7 vs 64.2 ms）：命中路径回读量化 KV，
融合反量化的额外成本仍存在。收益来自跳过 95% 以上的 document prefill，而不是将
INT8 consumer 描述为无条件更快。

## 四、PagedEviction：固定池下压缩单序列块表，换取 batch

场景 C 是 `4K prompt + 1536 output`、INT8 KV、`budget=2048 token`、单次运行；对照仅改
驱逐策略。以下结果为探索性单点（无 repeats，manifest 没有 seed/dataset fingerprint），
不应外推为完整的质量或规模曲线。

| 模式 | batch | 单序列峰值 blocks | 驱逐 / 实际回收 blocks | 稳态 TPOT | output tok/s |
|---|---:|---:|---:|---:|---:|
| full（不驱逐） | 5 | 260 | 0 / 0 | 37.0 ms | 85.6 |
| sliding | 11 | 129 | 1,441 / 1,441 | 38.3 ms | **127.9** |
| sink_recent | 11 | 129 | 1,441 / 1,441 | 38.3 ms | 127.9 |
| paged | 11 | 129 | 1,441 / 1,441 | 38.4 ms | 127.6 |

来源：[`eviction-scenario-c-4k.json`](../../../data/perf_narrative/eviction-scenario-c-4k.json)。

在此单点中，PagedEviction 把单序列块表峰值从 260 降到 129，构造的 batch 从 5 提到
11；paged 的总吞吐 127.6 对 full 85.6 tok/s（**+49.0%**），同时 TPOT 仅从 37.0 到
38.4 ms。该收益是池内多放请求，而非单请求每 token 更快。`full` 与驱逐档实际拿到的
KV pool 分别是 1,514 与 1,543 blocks（运行间环境漂移约 1.9%），不影响约 2× 的
单序列块表差异，但也因此不把这一个单点写成严格的容量倍率。

## 五、Kernel attribution：融合 INT8 decode 避免物化临时 KV

核基准为独立 synthetic paged decode，FP16 KV、`INT8 → materialized FP16 → FP16 kernel`
和 fused INT8 三档；`block_size=256`，5 warmup + 50 repeats。它不等同端到端 serving，
只解释 decode consumer 的局部代价与收益。

| batch / context | FP16 paged decode | materialize + FP16 | fused INT8 decode | fused / FP16 | materialized temporary |
|---|---:|---:|---:|---:|---:|
| 1 / 2K | 0.072 ms | 0.087 ms | 0.074 ms | 1.03× | 8.0 MiB |
| 1 / 8K | 0.277 ms | 0.339 ms | 0.288 ms | 1.04× | 32.0 MiB |
| 1 / 16K | 0.810 ms | 0.972 ms | **0.519 ms** | **0.64×** | 64.0 MiB |
| 8 / 2K | 0.162 ms | 0.368 ms | **0.150 ms** | **0.92×** | 64.1 MiB |
| 8 / 8K | 0.623 ms | 1.554 ms | 0.627 ms | 1.01× | 256.1 MiB |
| 8 / 16K | 1.287 ms | 3.110 ms | **1.257 ms** | **0.98×** | 512.1 MiB |

来源：[`kv-decode-kernel.json`](../../../data/perf_narrative/kv-decode-kernel.json)。

fused kernel 在所有格避免物化临时 KV（峰值约 0.1 MiB 对 8–512 MiB）；相对 FP16 kernel
并不保证每格更快，但 16K / batch=8 基本持平（1.257 vs 1.287 ms），而 materialized
reference 慢 2.42×。这解释了为何 INT8 KV 的端到端收益可以主要来自容量，而不会必然被
“先反量化再 attention”的中间张量和带宽往返吞掉。

## 六、质量探针与未覆盖

passkey needle：4K/8K/16K，depth `{0.1,0.5,0.9}`，每格 3 个样本。B0/B2 在 16K 为
OOM；其余能运行的格均为 retrieval accuracy 1.00，包括 B3 的 16K 三个深度。完整格和
OOM 原因在 [`needle-4k8k16k.log`](../../../logs/perf_narrative/needle-4k8k16k.log)。

该探针只支持：**本样本量、这些长度和三个深度上，INT8 KV 没有观察到 passkey retrieval
退化。** 它不证明通用长上下文质量无损；未覆盖 LongBench、多针检索、GSM8K 本轮复跑，
也没有把 PagedEviction 的 quality 曲线重跑。

其它未覆盖或不能外推的边界：

1. serving 矩阵是 eager，不覆盖 CUDA graph；
2. 请求为同步到达的 deterministic synthetic tokens，不代表 ShareGPT 的到达分布或长度
   分布；
3. `max_num_seqs` 会影响模型启动时 activation reservation，因而会影响实际 KV pool；不同
   `max_num_seqs` 的绝对 capacity 数不得混比；
4. 只测到 64 提交并发，未定位精确 OOM/零抢占 boundary；调度器可抢占而完成请求，不能把
   “未 OOM”误读为“足够同时驻留”；
5. Nsight Systems/Compute trace 未运行，本文没有用 profiler 断言 GPU idle gap 或 source-line
   bottleneck。

## 复现命令

```bash
FP=~/huggingface/Qwen3-4B
W8A8=~/huggingface/w8a8-community/llmc-a0.8
OUT=data/perf_narrative

# 四组 ordinary serving；每格 1 warmup + 3 repeats，写 JSON + manifest。
uv run python -m benchmarks.bench_serving --model "$FP" --quantization none \
  --kvcache-dtype fp16 --concurrency 1,4,8,16,32 --prompt-tokens 512 \
  --output-tokens 256 --warmup-runs 1 --repeats 3 --json "$OUT/serving-bf16-fp16kv.json"
uv run python -m benchmarks.bench_serving --model "$FP" --quantization none \
  --kvcache-dtype int8 --concurrency 1,4,8,16,32 --prompt-tokens 512 \
  --output-tokens 256 --warmup-runs 1 --repeats 3 --json "$OUT/serving-bf16-int8kv.json"
uv run python -m benchmarks.bench_serving --model "$W8A8" --quantization w8a8 \
  --kvcache-dtype fp16 --concurrency 1,4,8,16,32 --prompt-tokens 512 \
  --output-tokens 256 --warmup-runs 1 --repeats 3 --json "$OUT/serving-w8a8-fp16kv.json"
uv run python -m benchmarks.bench_serving --model "$W8A8" --quantization w8a8 \
  --kvcache-dtype int8 --concurrency 1,4,8,16,32 --prompt-tokens 512 \
  --output-tokens 256 --warmup-runs 1 --repeats 3 --json "$OUT/serving-w8a8-int8kv.json"

# 同一 max_num_seqs=64 的容量压力对照。
uv run python -m benchmarks.bench_serving --model "$W8A8" --quantization w8a8 \
  --kvcache-dtype fp16 --concurrency 48,64 --prompt-tokens 512 --output-tokens 256 \
  --warmup-runs 1 --repeats 3 --json "$OUT/serving-w8a8-fp16kv-capacity.json"
uv run python -m benchmarks.bench_serving --model "$W8A8" --quantization w8a8 \
  --kvcache-dtype int8 --concurrency 48,64 --prompt-tokens 512 --output-tokens 256 \
  --warmup-runs 1 --repeats 3 --json "$OUT/serving-w8a8-int8kv-capacity.json"

# 独立 attribution。
uv run python -m benchmarks.prefix_ttft --fp "$FP" --w8a8 "$W8A8" \
  --lengths 4096,8192,16384 --decode-tokens 32
uv run python -m benchmarks.kv_decode_kernel_bench --contexts 2048,8192,16384 \
  --batches 1,8 --json "$OUT/kv-decode-kernel.json"
uv run python -m benchmarks.eviction_matrix --model "$FP" --scenario C --lengths 4096 \
  --budget 2048 --json "$OUT/eviction-scenario-c-4k.json"
uv run python -m benchmarks.needle_probe --fp "$FP" --w8a8 "$W8A8" \
  --lengths 4096,8192,16384 --samples 3
```
