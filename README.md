# nano-vllm-opt

基于 nano-vLLM 的 Qwen3.5-4B 单卡推理 Runtime 优化项目，面向 RTX 4070 SUPER 12 GB，重点解决：

- **GDN decode 小算子开销**：重写 recurrent decode hot path，并融合 FP8 producer，减少 kernel launch 和中间张量读写。
- **共享前缀重复计算**：联合复用 Attention KV Cache 与 GDN recurrent state，引入 GPU + CPU 两级 GDN checkpoint。
- **抢占后的状态重算**：将 KV 与 GDN state 绑定到同一 token boundary，通过异步 host swap 恢复完整执行状态。

## Highlights

| 优化                   |  Baseline | Optimized |               改善 |
| ---------------------- | --------: | --------: | -----------------: |
| GDN decode TPOT，C=8   | 17.273 ms | 14.504 ms |         **-16.0%** |
| GDN decode TPOT，C=16  | 24.460 ms | 16.669 ms |         **-31.9%** |
| Prefix reuse TTFT p95¹ |  438.5 ms |   65.7 ms |         **-86.3%** |
| Hybrid swap 恢复停顿   |  850.5 ms |   55.8 ms | **-93.4% / 15.2×** |

¹ GPU GDN checkpoint 容量不足、6 个共享文档反复访问的场景。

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
qkvz / ba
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

### 1.1 逐层性能归因

固定 FP8 W8A8 + FP8 KV、CUDA attention，关闭 Prefix Cache。Kernel 数据为独立 microbenchmark；模型端使用 1024 input / 256 output token，结果为 5 组成对测量。

| 层级            | 测量对象               | 并发 / Batch |  Baseline | Optimized |       降幅 |
| --------------- | ---------------------- | -----------: | --------: | --------: | ---------: |
| Kernel          | GDN recurrent 段，每层 |          B=8 |  173.1 µs |   76.9 µs |  **55.6%** |
| Kernel          | GDN recurrent 段，每层 |         B=16 |  455.0 µs |  157.3 µs |  **65.4%** |
| 整层 CUDA Graph | 完整 GDN 层            |          B=8 |  287.0 µs |  200.2 µs |  **30.2%** |
| 整层 CUDA Graph | 完整 GDN 层            |         B=16 |  566.0 µs |  274.2 µs |  **51.6%** |
| 模型            | 稳态 TPOT，全融合栈    |          C=1 | 13.701 ms | 12.379 ms |  **9.65%** |
| 模型            | 稳态 TPOT，全融合栈    |          C=8 | 17.273 ms | 14.504 ms | **16.02%** |
| 模型            | 稳态 TPOT，全融合栈    |         C=16 | 24.460 ms | 16.669 ms | **31.86%** |

收益能够从 recurrent kernel 传递到完整 GDN layer，最终反映到模型级 TPOT；并发增加后，小算子和状态搬运开销更加明显，因此 C=16 的端到端收益高于 C=1。

### 1.2 Decode Core × Producer Fusion 消融

GDN decode frontend 固定使用 CUDA 路径，只比较 recurrent decode core 与 producer-side FP8 fusion 两个主要优化轴。

| GDN Decode Core | Producer Fusion |      TPOT C=1 |      TPOT C=8 |     TPOT C=16 |   C=8 降幅 |  C=16 降幅 |
| --------------- | --------------- | ------------: | ------------: | ------------: | ---------: | ---------: |
| ❌               | ❌               |     13.701 ms |     17.273 ms |     24.460 ms |          — |          — |
| ✅               | ❌               |     13.195 ms |     15.388 ms |     17.517 ms | **10.95%** | **28.40%** |
| ❌               | ✅               |     12.901 ms |     16.568 ms |     23.656 ms |  **4.09%** |  **3.28%** |
| ✅               | ✅               | **12.379 ms** | **14.504 ms** | **16.669 ms** | **16.02%** | **31.86%** |

C=1 下，decode core only / producer only / 全融合分别降低 TPOT **3.73% / 5.84% / 9.65%**。

高并发下主要收益来自直接寻址 recurrent state pool 的 decode core。两项收益存在重叠，不能简单相加：decode core 开启后，GDN decode 的 Gated RMSNorm 已在 core epilogue 内完成，其后无论 producer 开关如何都是「独立 per-token 量化 + 同一 W8A8 GEMM」。因此第二行到第四行的稳态 TPOT 增量不能归因到 GDN decode 输出侧融合；该开关同时切换 attention / MLP 侧的 producer（`rmsnorm_qkv`、`o_proj`、`rmsnorm_gate_up`、`silu_mul_down`），各位置的贡献需要逐位置消融确认，本表未拆分。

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

GPU checkpoint 被淘汰后，如果 KV prefix 仍存在，可以从 host 恢复对应 GDN state，而不是重新执行整个 prefix。

测试 workload：

- 共享前缀：2048 token
- 独立后缀：256 token
- 6 份文档随机重复访问
- 请求速率：1 req/s
- GDN checkpoint interval：512 token
- GPU checkpoint slots：8
- Host checkpoint budget：2 GiB
- SLO：TTFT ≤ 500 ms 且请求级 TPOT ≤ 30 ms

其中：

- `exceeds_gpu`：6 份文档，GPU checkpoint 容量不足。
- `fits_gpu`：只访问 1 份文档，GPU checkpoint 始终足够。

### Prefix Reuse 结果

| 场景          | 配置         | 实际 Prefill Token / 请求 ↓ |    TTFT p50 / p95 / p99 ↓ |    请求级 TPOT p50 / p99 ↓ | SLO 达标 / 总请求 ↑ |      达标吞吐 ↑ |
| ------------- | ------------ | --------------------------: | ------------------------: | -------------------------: | ------------------: | --------------: |
| `exceeds_gpu` | `gpu_only`   |                      1535.5 |  261.9 / 438.5 / 603.8 ms |     15.08 / 26.85 ms/token |         1064 / 1098 |     0.985 req/s |
| `exceeds_gpu` | `host_async` |                   **256.0** | **50.3 / 65.7 / 86.5 ms** | **13.52 / 15.87 ms/token** |     **1098 / 1098** | **1.017 req/s** |
| `fits_gpu`    | `gpu_only`   |                       256.0 |     48.3 / 58.7 / 82.5 ms |     13.43 / 15.62 ms/token |         1098 / 1098 |     1.017 req/s |
| `fits_gpu`    | `host_async` |                       256.0 |     48.4 / 60.2 / 83.2 ms |     13.43 / 15.61 ms/token |         1098 / 1098 |     1.017 req/s |

在 `exceeds_gpu` 场景中，引入 host checkpoint 后：

- 实际 prefill 从 **1535.5 → 256 token / 请求**。
- TTFT p95 成对降幅中位数 **86.3%**。
- SLO 达标请求从 **1064 / 1098 → 1098 / 1098**。

而在 `fits_gpu` 场景中，两种路径的实际 prefill 和吞吐基本相同，host 层存在约 3～5% 的轻微 TTFT 开销。

因此 host checkpoint 的价值主要出现在 **GPU recurrent-state checkpoint capacity 不足，但 KV prefix 仍然存在** 的场景，而不是无条件改善延迟。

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
| `no_preempt`  |              — |                0 |    **2.061 s** |
| `recompute`   |       0.8505 s |           12,302 |        3.213 s |
| `hybrid_swap` |   **0.0558 s** |            **0** |    **2.117 s** |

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
| `bf16_fp16kv` |             7.83 GiB |              43,520 |             20.694 ms |             24.214 ms |         **8.5065** |
| `w8a8_fp16kv` | 4.51 GiB **(0.58×)** | 150,528 **(3.46×)** | 13.645 ms **(0.66×)** | 16.139 ms **(0.67×)** | 8.5510 **(1.01×)** |
| `w8a8_fp8kv`  | 4.51 GiB **(0.58×)** | 296,464 **(6.81×)** | 13.603 ms **(0.66×)** | 15.830 ms **(0.65×)** | 8.5586 **(1.01×)** |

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
uv run python -m benchmark.experiments pilot \
  --config benchmark/workload.json \
  --out data/readme-fp8/quick

uv run python -m benchmark.experiments render \
  --batch data/readme-fp8/quick \
  --phase pilot
```

`workload.json` 是快速验证配置，不等同于 README 中完整 confirmation benchmark 的测量规模。

可单独指定实验：

```bash
uv run python -m benchmark.experiments pilot \
  --config benchmark/workload.json \
  --tables table1 \
  --out data/readme-fp8/quick
```

支持：

```text
table1
table2
table3
tableA_tpot
tableA_capacity
tableA_ppl
```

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

---

## Benchmark Notes

GDN decode、Prefix reuse 和 Hybrid swap 数据来自当前 HEAD 的 confirmation 批次；Quantization 表沿用此前冻结批次。

不同 benchmark protocol 的数字不直接交叉计算；README 中的 quick workload 主要用于验证执行流程和结果数量级，不等同于正式 confirmation 测量。