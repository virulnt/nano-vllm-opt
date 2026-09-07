# nano-vllm-opt

基于 nano-vLLM 的 Qwen3.5-4B 单卡推理 Runtime 优化项目，面向 RTX 4070 SUPER 12 GB，重点解决：

- **GDN decode 小算子开销**：重写 direct-state recurrent hot path，并将 GatedNorm 收进其 epilogue；token-wide FP8 producer 保持独立，避免混淆跨 head 归约边界。
- **共享前缀重复计算**：联合复用 Attention KV Cache 与 GDN recurrent state，引入 GPU + CPU 两级 GDN checkpoint。
- **抢占后的状态重算**：将 KV 与 GDN state 绑定到同一 token boundary，通过异步 host swap 恢复完整执行状态。

## Highlights

| 优化                   |  Baseline | Optimized |               改善 |
| ---------------------- | --------: | --------: | -----------------: |
| GDN decode TPOT，C=8   | 17.344 ms | 14.524 ms |         **-16.2%** |
| GDN decode TPOT，C=16  | 24.530 ms | 16.665 ms |         **-32.1%** |
| Prefix reuse 实际 prefill¹ | 5,719 token | 2,769 token | **-51.6%** |
| Host checkpoint 复用捕获率² | 45.1% | 85.3% | **+40.2 pp** |
| Hybrid swap 恢复停顿   |  853.2 ms |   55.7 ms | **-93.5% / 15.3×** |

¹ Mooncake Tool&Agent trace 单卡缩比回放，每请求平均值；同时 TTFT p50 降低 36.1%。

² 同一 trace，GPU checkpoint 缩到 2 个槽位时 `gpu_only` → `host_async`；同时 prefill 再降 27.9%、TTFT p50 再降 25.6%。GPU 槽位充足（8 个）时 host 层没有额外收益，见 §2。

此外，W8A8 + FP8 KV 将权重显存从 **7.83 GiB 降至 4.51 GiB**，KV 容量从 **43,520 提高到 296,464 token（6.81×）**。

---

## 1. GDN Decode Hot Path

Qwen3.5 同时包含 Attention 和 Gated DeltaNet（GDN）层。Decode 阶段 batch 较小时，projection、causal conv state update、recurrent state update、Gated RMSNorm 与 producer quantization 等小 kernel 的固定开销会直接影响 TPOT。

历史 recurrent 路径：

```text
state pool
   ↓ gather
FLA fused_recurrent
   ↓ scatter
state pool
```

当前 CUDA 路径：

```text
in_proj_qkvz / in_proj_ba
   ↓
causal_conv_update_packed（原地更新 conv state）
   ↓
gdn_decode_core_gated_norm_packed（原地更新 recurrent state）
   ↓
BF16 gated output → W8A8 时 per-token producer → A8 + scale → out_proj.forward_quantized()
```

主要改动：

- 将 q/k/v/z 和 b/a projection 收口为 packed projection。
- 共享一次 FP8 activation quantization，避免多个 GEMM 重复量化输入。
- decode conv 直接按 `state_slots` 原地更新 conv state。
- 自定义 CUDA recurrent core 直接寻址 state pool，移除 gather / scatter。
- `gdn_decode_core_gated_norm_packed` 在 recurrent core epilogue 完成 Gated RMSNorm 与 `SiLU(z)` gate，返回 BF16 gated output；producer 再跨全部 value heads 归约 per-token scale，生成 `out_proj.forward_quantized()` 消费的 A8。
- CUDA Graph 对 hybrid decode 使用精确 batch bucket，避免 padding row 修改可变 GDN state。

### 1.1 GDN Decode Operator Path

当前生产优化单元不是“GDN recurrent 段”，而是 **direct-state recurrence + Gated RMSNorm / SiLU epilogue**。CUDA microbenchmark 固定输入 / 输出边界为：

```text
mixed_qkv, ba, z, recurrent state pool, state_slots, norm weight
    ↓
BF16 gated output + updated recurrent state
```

因此三条路径完成完全相同的 recurrence、state 更新与 GatedNorm 工作；每个样本在精确 batch CUDA Graph 中顺序回放 24 个独立 recurrent pool，以下为每层 3 轮中位数（每轮 100 次 replay）。

| Decode path | B=1 | B=8 | B=16 | 相对 FLA（B=1 / 8 / 16） |
| --- | ---: | ---: | ---: | ---: |
| FLA recurrent + state gather/scatter + standalone GatedNorm | 39.4 µs | 176.1 µs | 461.5 µs | — |
| CUDA Raw core + standalone GatedNorm | 24.9 µs | 89.5 µs | 166.1 µs | -36.9% / -49.2% / -64.0% |
| **CUDA core + GatedNorm epilogue（production）** | **9.9 µs** | **77.7 µs** | **155.8 µs** | **-75.3% / -56.0% / -66.2%** |

Baseline → Raw CUDA 隔离了直接访问 persistent state 与自定义 recurrence 的收益；Raw CUDA → production 隔离了 GatedNorm epilogue fusion 的增量。后者在 B=1 节省 60.2%，而 B=16 的主要成本已是 recurrence/state traffic，因此增量为 6.2%。

`fp8_quant_per_token` 刻意不并入这张表：scale 必须跨同一 token 的全部 value heads 归约，而 recurrent CTA 的映射是一个 `(sequence, value_head)`。它保留为 BF16 gated output 的独立 producer：B=1 / 8 / 16 分别为 **2.09 / 2.13 / 2.18 µs / 层**。这比强行在 recurrent CTA 内做跨 head 归约更清楚地保留了职责边界。

| Kernel | Registers / thread | Shared memory | Local memory |
| --- | ---: | ---: | ---: |
| Raw core | 88 | 6,152 B | **0 B** |
| GatedNorm core | 87 | 6,152 B | **0 B** |

两条 core 都满足 runtime 的 zero-spill invariant；融合没有以 local-memory spill 交换一次 launch。

### 1.2 GDN Layer → Model

完整 GDN layer 包含 input projection、packed conv、recurrence、GatedNorm、FP8 producer 和 `out_proj`。精确 batch CUDA Graph replay 的 3 轮中位数证明 operator 收益能传递到 layer：

| Scope | B/C=1 | B/C=8 | B/C=16 |
| --- | ---: | ---: | ---: |
| GDN layer graph baseline（FLA） | 135.4 µs | 272.0 µs | 555.8 µs |
| GDN layer graph production | **117.5 µs** | **183.6 µs** | **255.6 µs** |
| Layer reduction | **13.2%** | **32.4%** | **54.1%** |

模型端固定 FP8 W8A8 + FP8 KV、CUDA attention，关闭 Prefix Cache；使用 1024 input / 256 output token、精确 CUDA Graph batch bucket 与 5 组成对测量。runtime ablation 的 core 轴实际是 **CUDA GDN Core + GatedNorm**，不是只替换 recurrence。

| CUDA GDN Core + GatedNorm | Producer Fusion | TPOT C=1 | TPOT C=8 | TPOT C=16 |
| --- | --- | ---: | ---: | ---: |
| ❌ | ❌ | 13.731 ms | 17.344 ms | 24.530 ms |
| ✅ | ❌ | 12.840 ms | 15.118 ms | 17.279 ms |
| ❌ | ✅ | 12.925 ms | 16.624 ms | 23.733 ms |
| ✅ | ✅ | **12.320 ms** | **14.524 ms** | **16.665 ms** |

相对 baseline，core only / producer only / 全路径的成对 TPOT 降幅在 C=1 为 **6.46% / 5.80% / 10.33%**，在 C=8 为 **12.77% / 4.16% / 16.19%**，在 C=16 为 **29.67% / 3.15% / 32.14%**。两轴有重叠，不能直接相加。

---

## 2. Hybrid Prefix Reuse

普通 Attention 模型复用共享前缀只需要 KV Cache；Qwen3.5 的 GDN 层还包含 recurrent / conv state。

因此可恢复边界必须同时满足：

```text
KV prefix exists
        +
GDN checkpoint exists
```

实现上：

```text
GPU
├── KV Prefix Cache       ← ARC
└── GDN Checkpoint Pool   ← ARC（可回退 LRU）、快、小

CPU pinned memory
└── GDN Checkpoint Pool   ← LRU、慢、大
```

GPU checkpoint 被淘汰后，如果 KV prefix 仍存在，可以从 host 恢复对应 GDN state，而不是重新执行整个 prefix。host 层只在 GPU 槽位装不下热点时才有收益，槽位充足时只增加搬运（见下文 2 个槽位与「已知局限」）。

测试负载采用 [Mooncake FAST'25](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 公开的 Tool&Agent trace，在单卡上缩比回放：

- 取 trace 开头 60 秒（313 条请求），前 10 秒作为缓存预热，其余计入测量。
- trace 只提供长度与 512 token 粒度的前缀哈希，prompt 按哈希确定性合成：相同哈希得到相同内容；输出长度保持原值。
- 输入超过 8192 token 的请求在 512 边界截断，影响 27% 的请求、移除 38% 的输入 token。截断会抬高复用比例：窗口的理论复用率从 31% 升至 51%（trace 口径）。
- 到达时间整体放慢 6 倍；最大并发 16；KV 块数三种配置固定为同一值。
- GDN checkpoint 间隔 512 token、GPU 槽位 8 个（约 396 MiB），host 预算 2 GiB。
- 三种配置：不开前缀缓存（`no_prefix`）、只用 GPU checkpoint（`gpu_only`）、GPU + host 两级（`host_async`）；每种 3 组重复，共 729 条测量请求。3 组只改变哈希到 token 的合成内容，到达时刻与长度相同，是同一批 243 条请求的重复测量。

混合模型上只命中 KV 前缀跳不过任何 token（GDN 层必须从头推进 state），因此 `no_prefix` 同时也是「只有 KV Prefix Cache、没有 GDN checkpoint」的等价基线。

捕获率 = 实际复用的 token / 无限缓存下可复用的 token（按引擎的块规则计算，本窗口为输入的 52.8%）。

下表数字测于「跳过中间 prefill chunk 的 logits 与采样」之前。加入该优化后按同一配置复测 1 组（seed 20260913）：三种配置的实际 prefill 逐 token 相同，TTFT p50 / p95 / p99 变化均在 ±2.6% 以内，因此未重跑全表。

### Prefix Reuse 结果

| 配置         | 前缀复用捕获率 ↑ | 实际 Prefill Token / 请求 ↓ | TTFT p50 / p95 ↓        | 请求级 TPOT p50 / p99 ↓   |
| ------------ | ---------------: | --------------------------: | ----------------------: | ------------------------: |
| `no_prefix`  |               0% |                     5,719.2 | 4,309 / 9,982 ms        | 79.7 / 422.3 ms/token     |
| `gpu_only`   |        **97.8%** |                 **2,769.4** | **2,755 / 9,608 ms**    | **47.6 / 95.7 ms/token**  |
| `host_async` |            97.8% |                     2,769.4 | 2,830 / 9,791 ms        | 46.5 / 97.7 ms/token      |

结论：

- 前缀复用把实际 prefill 减少 **51.6%**，TTFT p50 降低 **36.1%**，请求级 TPOT p99 同时降低 **77.3%**（推测来自混批 prefill 变少，未单独归因）。
- 只用 8 个 GPU 槽位已经捕获 97.8% 的复用机会：每次 KV 前缀命中都找到了对应的 GDN checkpoint，GDN 侧损失为 0，剩余 2.2% 发生在 KV 侧。这个捕获率偏乐观：trace 的前缀粒度（512）与 checkpoint 间隔（512）对齐，分叉点恰好落在 checkpoint 边界；任意位置分叉的真实文本每次命中最多多损失一个间隔。
- 在这个 trace 上 host 层没有额外收益：`gpu_only` 的 247 次查找已全部在 GPU 命中，host 层没有 miss 可补；`host_async` 中有 114 次命中改由 host 恢复（原因见下文「已知局限」），复用量不变，TTFT p95 成对变慢约 1.85%（3 组一致）。
- TTFT p95 在三种配置下都约 10 秒，前缀复用只改善约 4%：trace 的到达时间按 3 秒量化，测量段 16 个时刻平均每个约 15 条请求同时到达，放慢只拉长批间空闲、不改变批内并发。放慢 12 倍重跑，各项结果与 6 倍相差在 3% 以内。

### GPU 槽位缩到 2 个时的 host 层（同一 trace）

同一窗口、同一到达计划，只把 GPU checkpoint 从 8 个槽位缩到 2 个（约 99 MiB）；KV 块数不变，省下的显存不补给 KV。

| 配置 | 前缀复用捕获率 ↑ | GDN checkpoint 不可用 / 可复用 ↓ | 实际 Prefill Token / 请求 ↓ | TTFT p50 / p95 ↓ | 请求级 TPOT p50 / p99 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_prefix` | 0% | — | 5,719.2 | 4,334 / 9,981 ms | 71.2 / 421.7 ms/token |
| `gpu_only` | 45.1% | 55.2% | 4,359.5 | 4,467 / 11,778 ms | 55.2 / 94.8 ms/token |
| `host_async` | **85.3%** | **12.4%** | **3,144.5** | **3,323 / 10,691 ms** | 51.8 / 101.4 ms/token |

- 2 个槽位装不下热点：`gpu_only` 有 55% 的可复用 token 因为缺 GDN checkpoint 而重算。host 层把 684/753 次查找接住（其中 513 次从 host 恢复），捕获率从 45.1% 提到 85.3%，prefill 再降 27.9%，TTFT p50 降低 25.6%，p95 成对降低 9.2%（3 组分别为 9.34% / 9.23% / 9.10%）。
- 代价是 3 组合计约 203 GiB D2H 与 25 GiB H2D（见「已知局限」）。
- **2 个槽位下尾延迟比不复用更差**：`gpu_only` 的 prefill 比 `no_prefix` 少 24%，TTFT p50 / p95 却分别高 3% / 18%；`host_async` 的 p95 也比 `no_prefix` 高 7%。按到达批次核算，开启 checkpoint 的两种配置 prefill 吞吐约 7.0k token/s，`no_prefix` 约 10.1k（见「已知局限」的串行化一条）：省下的 prefill 少于约 30% 时抵不过吞吐损失。8 个槽位省下 52%，所以净收益为正。吞吐数字是实测，因果链条未经单独实验。
- 跨批次比较需谨慎：`no_prefix` 配置与 8 个槽位那批完全相同，TTFT 相差 1% 以内，但请求级 TPOT p50 相差约 11%（79.7 vs 71.2 ms），这是批次间的波动。上表只做批内比较。

### GPU 容量不足时的 host 层（受控负载）

另用构造负载在可控条件下验证 host 层的机制：6 份 2,048 token 共享前缀文档被随机回访（每条请求 2,304 input / 128 output，Poisson 1 req/s，测量 360 秒 × 3 组，共 1,098 条请求），8 个 GPU 槽位装不下全部 checkpoint 边界；checkpoint 间隔、GPU 槽位、host 预算与 KV 块数与上表相同。**这是机制验证，不代表真实流量。**

| 配置 | 实际 Prefill Token / 请求 ↓ | TTFT p50 / p95 / p99 ↓ | 前缀命中 / 查找 |
| --- | ---: | ---: | ---: |
| `no_prefix` | 2,304.0 | 201.5 / 377.2 / 565.3 ms | — |
| `gpu_only` | 302.6 | 49.6 / 71.9 / 269.3 ms | 1,073 / 1,098 |
| `host_async` | **256.0** | 50.8 / **60.6** / **83.5** ms | **1,098 / 1,098** |

- GDN checkpoint 本身把 prefill 从 2,304 降到 302.6 token/请求（-86.9%），TTFT p50 降低 75.4%。
- GPU 槽位不足时，host 层补回了全部 25 次 GPU miss，prefill 再降 15.4%，降到共享前缀之外的独有后缀（256 token）这一下限。
- 延迟收益集中在尾部且组间不稳：p95 的大幅改善只出现在 1 组（`gpu_only` 248 → `host_async` 58.5 ms），3 组成对 p95 降幅中位数只有 5.0%；p99 在 2 组明显下降（264 → 84、287 → 85 ms），另 1 组基本持平（86 → 80 ms）。p50 没有改善（49.6 → 50.8 ms）。

### 已知局限

- **host 命中不回填 GPU**：GPU checkpoint 只在前向经过间隔边界时写入。`gpu_only` 遇到 miss 会从更浅的边界重算、顺带把边界写回 GPU；`host_async` 从 host 恢复后直接从该边界往后算，这份 checkpoint 不会回到 GPU，此后同一前缀的命中都要再走一次 H2D。受控负载中 `host_async` 测量期内 GPU 发布数为 0，1,098 次命中有 727 次来自 host；Mooncake 中每组 114 次命中改由 host 恢复。
- **write-through 的 D2H 开销**：每个新边界都会写一份到 host，开销随新边界的产生速率增长。受控负载的边界在预热期就已写完，测量期 D2H 为 0；Mooncake 中每条请求的续写都产生新边界，3 组合计 D2H 约 178 GiB，绝大多数写入没有被复用。
- **checkpoint 对齐让 prefill 串行化**：prefill 在每个 checkpoint 间隔处截断，截断后本步不再排其它 prefill，因此同一时刻只有一条请求在推进 prefill，每步约 512 token。开启 checkpoint 的两种配置的批内 prefill 吞吐比 `no_prefix` 低约 30%（约 6.9k 对 10.1k token/s），这也是 TTFT p95 改善有限的主要原因。放开这个限制（剩余预算继续分给后面的请求）在单 seed 上试过：
  - 并发 prefill 各自 pin 住一个待写回槽位，8 槽 GPU checkpoint 池只剩少数可淘汰槽位，命中从 247/247 掉到 162/243，prefill 反而增加 39%。用真实 Scheduler 的 CPU 回放逐事件复现：92 次深层未命中全部是「发布后、被查之前即被淘汰」，淘汰时被 pin 槽位数中位为 6。
  - 槽位加到 16（多约 250 MiB）后复用完全恢复，TTFT p50 / p95 从 2,751 / 9,608 ms 降到 1,326 / 7,366 ms，但请求级 TPOT p50 / p99 从 47.6 / 102 ms 升到 97.9 / 410 ms：大 prefill step 拖慢同批 decode。
  - 这是 TTFT 与 TPOT 之间的取舍，而不是免费收益，当前实现保留串行化；上表数字均来自串行化版本。

---

## 3. Hybrid-State Preemption Recovery

Qwen3.5 被抢占时，只保存 Attention KV 不足以恢复执行，因为 GDN recurrent / conv state 同样属于请求状态。

因此将两类状态绑定到相同 token boundary：

```text
Attention KV
     +
GDN recurrent / conv state
     ↓
Hybrid checkpoint
```

抢占恢复流程：

```text
RUNNING
   ↓ preempt
async D2H
   ↓
SWAPPED
   ↓ schedule
async H2D
   ↓ CUDA event
RESTORING
   ↓
RUNNING
```

传输使用 pinned host memory、staging buffer 和 CUDA event，将 DMA 生命周期与 active state slot 生命周期分离。

测试使用两个 8192 input / 32 output token 请求，并在 prefill 与 decode 阶段分别注入一次固定抢占。三种配置保持相同 KV capacity，避免显存容量差异干扰结果。

### Preemption Recovery 结果

| 恢复策略      | 抢占恢复停顿 ↓ | 额外重算 Token ↓ | Trace 总耗时 ↓ |
| ------------- | -------------: | ---------------: | -------------: |
| `no_preempt`  |              — |                0 |    **2.062 s** |
| `recompute`   |       0.8532 s |           12,302 |        3.218 s |
| `hybrid_swap` |   **0.0557 s** |            **0** |    **2.118 s** |

相对 recompute：

- 恢复停顿从 **850.5 ms → 55.8 ms**。
- 降幅 **93.4%**。
- 逐组恢复速度比中位数 **15.2×**。
- 额外 recompute 从 **12,302 token → 0**。
- Trace 总耗时从 **3.213 s → 2.117 s**。

Hybrid swap 的核心收益不是提高正常 decode 速度，而是把抢占恢复从 **重新执行历史 token** 转换成 **状态传输与恢复**。

---

## 4. Quantization

项目使用 compressed-tensors FP8 W8A8 权重，并支持运行时 FP8 KV Cache。

量化测试同时观察：

- 权重显存；
- 可容纳 KV token 数；
- 模型级稳态 TPOT；
- WikiText-2 perplexity。

### Memory / Performance / Quality Trade-off

| 精度配置      |           权重显存 ↓ |           KV 容量 ↑ |            TPOT C=1 ↓ |            TPOT C=8 ↓ |   WikiText-2 PPL ↓ |
| ------------- | -------------------: | ------------------: | --------------------: | --------------------: | -----------------: |
| `bf16_fp16kv` |             7.83 GiB |              60,160 |             20.400 ms |             23.974 ms |         **8.5072** |
| `w8a8_fp16kv` | 4.51 GiB **(0.58×)** | 167,680 **(2.79×)** | 12.366 ms **(0.61×)** | 14.830 ms **(0.62×)** | 8.5476 **(1.00×)** |
| `w8a8_fp8kv`  | 4.51 GiB **(0.58×)** | 330,496 **(5.49×)** | 12.314 ms **(0.60×)** | 14.527 ms **(0.61×)** | 8.5595 **(1.01×)** |

从 BF16 切换到 W8A8 + FP16 KV 后，主要收益来自 compute path：

- 权重显存降低约 **42%**。
- KV capacity 提升到 **3.46×**。
- C=8 TPOT 从 **24.214 → 16.139 ms/token**。

进一步切换 FP8 KV：

- KV capacity 从 **150,528 → 296,464 token**。
- 相对 BF16 达到 **6.81×**。
- C=8 TPOT 仅进一步从 **16.139 → 15.830 ms/token**。

因此 FP8 KV 的主要收益是 **扩大 KV capacity**，而不是显著降低单 token decode latency；主要 TPOT 收益来自 W8A8 compute path。

---

## Environment

主要测试环境：

```text
GPU       RTX 4070 SUPER 12 GB
CUDA      12.8
PyTorch   2.10.0 + cu128
Triton    3.6.0
Model     Qwen3.5-4B
```

GDN CUDA fast path 当前针对 TP=1、BF16 state、Ada `sm_89`；不满足条件时由 runtime 选择 fallback backend。

指标口径：

- **TTFT**：请求到达到首个输出 token 的时间。
- **稳态 TPOT**：所有序列输出首 token 后，decode 阶段 token interval 的均值。
- **请求级 TPOT**：单请求首末输出 token 之间的平均 token interval。
- 表中的成对降幅先在每组 baseline / optimized 内计算，再取组间中位数。

---

## Run

```bash
uv sync --extra dev

# FP8 W8A8 + FP8 KV
uv run python main.py

# BF16 baseline
uv run python main.py \
  --model "$HOME/huggingface/Qwen3.5-4B" \
  --no-fp8-kv
```

---

## Reproduce Benchmarks

```bash
# 表 2 的 Mooncake trace 不入库；下载后由 readme-full.json 的 trace_sha256 校验
mkdir -p data/mooncake && curl -L -o data/mooncake/toolagent_trace.jsonl \
  https://raw.githubusercontent.com/kvcache-ai/Mooncake/16b7ba3c7364eb8d36d04378bc7d28013bea1a1e/FAST25-release/traces/toolagent_trace.jsonl

# 完整跑全部 README 表（固定矩阵见 benchmark/readme-full.json）；中断后加 --resume 续跑
uv run python -m benchmark.experiments pilot --out data/readme-run

# 从落盘结果生成可直接复制的 Markdown 表格
uv run python -m benchmark.experiments render --batch data/readme-run
```

这个求职项目只维护这一套完整 README 测量流程；每次运行覆盖一个新的本地结果目录。

---

## Documentation

系统结构和关键执行路径见 [docs/README.md](docs/README.md)，包括：

- Qwen3.5 hybrid decoder
- continuous batching / packed inputs
- KV + GDN prefix state
- preemption / swap state machine
- GDN recurrence 与 FP8 Linear
- paged KV / gated attention
- GDN checkpoint 生命周期（GPU ARC + host LRU）
- W8A8 producer fusion 全景
- 三条主线：问题 → 机制 → 证据

