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
| Host checkpoint 复用捕获率² | 45.0% | 97.8% | **+52.8 pp** |
| Hybrid swap 恢复停顿   |  853.2 ms |   55.7 ms | **-93.5% / 15.3×** |

¹ Mooncake Tool&Agent trace 单卡缩比回放，每请求平均值；同时 TTFT p50 降低 49.7%。

² 同一 trace，GPU checkpoint 缩到 2 个槽位时 `gpu_only` → `host_async`；同时 prefill 再降 36.5%、TTFT p50 再降 37.4%。GPU 槽位充足（8 个）时 host 层没有额外收益，见 §2。

此外，W8A8 + FP8 KV 将权重显存从 **7.83 GiB 降至 4.51 GiB**，KV 容量从 **60,160 提高到 330,496 token（5.49×）**。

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
├── KV Prefix Cache       ← LRU（ARC 可选）
└── GDN Checkpoint Pool   ← LRU（ARC 可选）、快、小

CPU pinned memory
└── GDN Checkpoint Pool   ← LRU、慢、大
```

GPU checkpoint 被淘汰后，如果 KV prefix 仍存在，可以从 host 恢复对应 GDN state，而不是重新执行整个 prefix。host 层只在 GPU 槽位装不下热点时才有收益，槽位充足时只增加搬运（见下文 2 个槽位与「已知局限」）。

checkpoint 只能取前向末端的 state，prefill 停在哪里就决定存哪一份。分块方式参照 vLLM 的 `mamba_cache_mode="align"`：

- 预算放不满时，本步末端向下取整到 checkpoint 间隔边界，一步可以跨过多个边界，只在末端存一份；
- 最后一步先停在 prompt 尾部的间隔边界，留给多轮续写复用；
- KV 前缀的分叉点始终是强制停靠点。

host 层只写 KV 分叉点、prompt 尾部边界和 decode 阶段的边界；prefill 中途的间隔边界只进 GPU。

测试负载采用 [Mooncake FAST'25](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 公开的 Tool&Agent trace，在单卡上缩比回放：

- 取 trace 开头 60 秒（313 条请求），前 10 秒作为缓存预热，其余计入测量。
- trace 只提供长度与 512 token 粒度的前缀哈希，prompt 按哈希确定性合成：相同哈希得到相同内容；输出长度保持原值。
- 输入超过 8192 token 的请求在 512 边界截断，影响 27% 的请求、移除 38% 的输入 token。截断会抬高复用比例：窗口的理论复用率从 31% 升至 51%（trace 口径）。
- 到达时间整体放慢 6 倍；最大并发 16；每步 token 预算 2,048（含 decode 行）；KV 块数三种配置固定为同一值。
- GDN checkpoint 间隔 512 token、GPU 槽位 8 个（约 396 MiB），host 预算 2 GiB。
- 三种配置：不开前缀缓存（`no_prefix`）、只用 GPU checkpoint（`gpu_only`）、GPU + host 两级（`host_async`）；每种 3 组重复，共 729 条测量请求。3 组只改变哈希到 token 的合成内容，到达时刻与长度相同，是同一批 243 条请求的重复测量。

混合模型上只命中 KV 前缀跳不过任何 token（GDN 层必须从头推进 state），因此 `no_prefix` 同时也是「只有 KV Prefix Cache、没有 GDN checkpoint」的等价基线。

捕获率 = 实际复用的 token / 无限缓存下可复用的 token（按引擎的块规则计算，本窗口为输入的 52.8%）。

### Prefix Reuse 结果

| 配置         | 前缀复用捕获率 ↑ | 实际 Prefill Token / 请求 ↓ | TTFT p50 / p95 ↓        | 请求级 TPOT p50 / p99 ↓   |
| ------------ | ---------------: | --------------------------: | ----------------------: | ------------------------: |
| `no_prefix`  |               0% |                     5,719.2 | 4,561 / 10,328 ms       | 81.0 / 200.7 ms/token     |
| `gpu_only`   |        **97.8%** |                 **2,769.4** | **2,294 / 7,557 ms**    | **44.4 / 169.9 ms/token** |
| `host_async` |            97.8% |                     2,769.4 | 2,298 / 7,581 ms        | 44.8 / 171.5 ms/token     |

结论：

- 前缀复用把实际 prefill 减少 **51.6%**，TTFT p50 / p95 降低 **49.7% / 26.8%**，请求级 TPOT p50 / p99 降低 45.2% / 15.3%。三种配置的每步预算相同。
- 只用 8 个 GPU 槽位已经捕获 97.8% 的复用机会：每次 KV 前缀命中都找到了对应的 GDN checkpoint，GDN 侧损失为 0，剩余 2.2% 发生在 KV 侧。这个捕获率偏乐观：trace 的前缀粒度（512）与 checkpoint 间隔（512）对齐，分叉点恰好落在间隔边界上。任意位置分叉的真实文本，首次在某处分叉的请求最多多重算一步的 prefill 量（预算 2,048 下约 4 个间隔）。
- 在这个 trace 上 host 层没有额外收益：`gpu_only` 每组 243 次查找已全部在 GPU 命中，host 层没有 miss 可补；`host_async` 每组有 39 次命中改由 host 恢复（原因见下文「已知局限」），复用量不变，TTFT p95 成对变慢 0.33%（3 组一致）。
- TTFT p95 仍约 7.6 秒：trace 的到达时间按 3 秒量化，测量段 16 个时刻平均每个约 15 条请求同时到达，放慢只拉长批间空闲、不改变批内并发。放慢 12 倍重跑，TTFT 与 6 倍相差在 1.2% 以内，`gpu_only` 的 TPOT p50 高 6%。

每步预算决定 TTFT 与 TPOT 的取舍。下表是单 seed（20260913）的诊断批次，不属于上面的正式批次：

| 每步预算 | `no_prefix` TTFT p50 / p95 | `no_prefix` TPOT p50 / p99 | `gpu_only` TTFT p50 / p95 | `gpu_only` TPOT p50 / p99 |
| ---: | ---: | ---: | ---: | ---: |
| 528 | 6,477 / 14,581 ms | 61.0 / 83.0 ms | 2,853 / 9,770 ms | 47.9 / 90.5 ms |
| **2,048** | 4,557 / 10,319 ms | 81.0 / 200.0 ms | 2,296 / 7,576 ms | 44.4 / 170.2 ms |
| 4,096 | 4,297 / 9,740 ms | 69.9 / 420.5 ms | 2,254 / 7,325 ms | 40.3 / 390.0 ms |

- 528（16 行 decode + 512）每步只放得下一个间隔，这一行用的是改动前的分块方式，两种方式在这个预算下等价。
- 预算从 528 放到 2,048，`gpu_only` 的 TTFT p95 降 22%，TPOT p99 从 91 ms 升到 170 ms；再放到 4,096，TTFT p95 只再降 3%，TPOT p99 却升到 390 ms。因此正式批次取 2,048。
- 改动前的分块方式每步只推进到下一个间隔边界，开启 checkpoint 后实际预算约 512，而 `no_prefix` 仍按 4,096 排：旧表里「前缀复用让 TPOT p99 降 77%」主要来自这个差别，不是复用本身。

### GPU 槽位缩到 2 个时的 host 层（同一 trace）

同一窗口、同一到达计划，只把 GPU checkpoint 从 8 个槽位缩到 2 个（约 99 MiB）；KV 块数不变，省下的显存不补给 KV。

| 配置 | 前缀复用捕获率 ↑ | GDN checkpoint 不可用 / 可复用 ↓ | 实际 Prefill Token / 请求 ↓ | TTFT p50 / p95 ↓ | 请求级 TPOT p50 / p99 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_prefix` | 0% | — | 5,719.2 | 4,552 / 10,309 ms | 81.0 / 199.8 ms/token |
| `gpu_only` | 45.0% | 54.1% | 4,362.3 | 3,688 / 9,605 ms | 51.6 / 168.1 ms/token |
| `host_async` | **97.8%** | **0.0%** | **2,769.4** | **2,309 / 7,596 ms** | 44.5 / 172.3 ms/token |

- 2 个槽位装不下热点：`gpu_only` 有 54% 的可复用 token 因为缺 GDN checkpoint 而重算。host 层接住了全部 729 次查找（全部从 host 恢复），捕获率从 45.0% 回到 97.8%，与 8 个槽位相同；prefill 再降 36.5%，TTFT p50 降低 37.4%，p95 成对降低 20.9%（3 组分别为 20.87% / 20.86% / 20.93%）。
- 2 个槽位加 host 层的结果与 8 个槽位的 `gpu_only` 基本一致（TTFT p50 / p95 2,309 / 7,596 对 2,294 / 7,557 ms），省下约 297 MiB 显存。
- 代价是 3 组合计约 27 GiB D2H 与 35 GiB H2D（measurement 窗口）。改为只写部分边界之前，同一配置的 D2H 约 203 GiB，而捕获率只有 85.3%：大量无用写入把有用的 checkpoint 挤出了 41 份容量的 host 池。
- 跨批次比较需谨慎：`no_prefix` 配置与 8 个槽位那批完全相同，两批数字相差在 1% 以内；上表只做批内比较。

### 已知局限

- **一步跨过的间隔边界不存 checkpoint**：每步只在末端、prompt 尾部和 KV 分叉点存 checkpoint。首个在中途某个间隔边界分叉的请求，只能从上一个已存的 checkpoint 起重算，最多多算一步的 prefill 量；它在分叉点命中 KV 后会补存一份，后续请求就能用上。Mooncake 上捕获率不受影响（97.8%）；分叉点任意分布的真实文本上未验证。
- **host 命中不回填 GPU**：`host_async` 从 host 恢复后直接从该边界往后算，这份 checkpoint 不会回到 GPU，此后同一前缀的命中都要再走一次 H2D。`gpu_only` 遇到 miss 则从更浅的边界重算，顺带把边界写回 GPU。Mooncake 中每组 39 次命中因此改由 host 恢复。
- **host 只写部分边界**：只写 KV 分叉点、prompt 尾部和 decode 阶段的边界，3 组合计 D2H 约 33 GiB（measurement 窗口），复用量不变；此前逐边界写入时约 178 GiB，绝大多数没有被复用。代价是 prefill 中途的边界只有 GPU 一份，被淘汰后无法从 host 恢复。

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

调度侧两条规则（`preemption_watermark`，默认开启）：decode 每写满一块才需要新块，块需求可以精确计算，因此换出按下一步的确定需求提前一步发起，块归还时正好赶上使用；准入与换回为每个活动请求预留再长一块的余量，使被换回的请求在再次成为受害者前至少前进一块。准入余量对 recompute 路径同样生效。host checkpoint 份数默认由 host 页池几何推导，容量只受 `hybrid_swap_host_bytes` 约束。这两条目前只有调度器级仿真测试，尚无 GPU 端性能测量；下表数据在它们引入之前冻结。

测试使用两个 8192 input / 32 output token 请求，并在 prefill 与 decode 阶段分别注入一次固定抢占。三种配置保持相同 KV capacity，避免显存容量差异干扰结果。

### Preemption Recovery 结果

| 恢复策略      | 抢占恢复停顿 ↓ | 额外重算 Token ↓ | Trace 总耗时 ↓ |
| ------------- | -------------: | ---------------: | -------------: |
| `no_preempt`  |              — |                0 |    **2.062 s** |
| `recompute`   |       0.8532 s |           12,302 |        3.218 s |
| `hybrid_swap` |   **0.0557 s** |            **0** |    **2.118 s** |

相对 recompute：

- 恢复停顿从 **853.2 ms → 55.7 ms**。
- 降幅 **93.5%**。
- 按上表停顿计算，恢复快约 **15.3×**。
- 额外 recompute 从 **12,302 token → 0**。
- Trace 总耗时从 **3.218 s → 2.118 s**。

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
- KV capacity 提升到 **2.79×**。
- C=8 TPOT 从 **23.974 → 14.830 ms/token**。

进一步切换 FP8 KV：

- KV capacity 从 **167,680 → 330,496 token**。
- 相对 BF16 达到 **5.49×**。
- C=8 TPOT 仅进一步从 **14.830 → 14.527 ms/token**。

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

# 表 2 的「GPU 槽位缩到 2 个」对照单独一份配置
uv run python -m benchmark.experiments pilot --config benchmark/readme-table2-slots2.json --out data/readme-run-slots2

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
- GDN checkpoint 生命周期（GPU + host 两层，默认均为 LRU）
- W8A8 producer fusion 全景
- 三条主线：问题 → 机制 → 证据

