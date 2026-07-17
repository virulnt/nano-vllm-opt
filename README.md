# nano-vllm-opt

基于 nano-vLLM，在 RTX 4070 SUPER 12 GB 单卡上优化 Qwen3.5-4B 纯文本推理，主要解决三个问题：解码时的小算子开销、共享前缀的重复计算，以及请求被抢占后的状态重算。

- **量化与 CUDA 融合**：使用 compressed-tensors FP8 W8A8 权重和运行时 FP8 KV 缓存；融合 GDN decode 前端算子，用直接寻址 recurrent state pool 的 CUDA decode core 替代 gather → FLA → scatter，并将输出量化并入上游算子，减少中间张量读写。
- **混合前缀复用**：用 ARC 管理 KV 前缀缓存，在 GPU 和 CPU 上保存 GDN 状态检查点，让共享前缀的请求跳过已有计算。
- **混合状态抢占恢复**：将 KV 和 GDN 状态一起异步换出到 CPU，恢复请求时一起换回，避免重新计算。

**Highlights**

- GDN decode 全融合栈（decode core + producer fusion）：并发 8 / 16 稳态 TPOT **-16.0% / -31.9%**
- Prefix reuse：GPU 检查点容量不足（`exceeds_gpu`）场景 TTFT p95 **-86.3%**；GPU 容量已够
  （`fits_gpu`）场景无明显收益，见表 2
- Hybrid swap：抢占恢复停顿 **0.850 s → 55.8 ms（-93.4%，15.2×）**，零额外重算
- W8A8 + FP8 KV：KV 容量 **6.81×**（本项未重测，沿用 `20260915-gdn-core-r1` 批次）

## 实测结果

测试环境：RTX 4070 SUPER 12 GB（driver 610.57.04）、CUDA 12.8、PyTorch 2.10.0+cu128、Triton 3.6.0。以下结果只代表各表列出的配置和负载，不同批次的数字不能混算；结果来源见「复现」。表 1/1B/2/3 来自当前 HEAD（`37a0e46d`，含 GDN 投影收口、FLA prefill conv、producer fusion、hybrid dense graph bucket 六个提交）confirmation 级重冻批次 `20260917-hotpath-refreeze-r1`；表 A 未重测，仍是 `20260915-gdn-core-r1` 批次的历史数字。

| 表 | 内容 | 测试负载与次数 |
| --- | --- | --- |
| 表 0 | GDN decode hot path 改了什么 | 结构说明，不含性能数字 |
| 表 1 | GDN decode 优化的逐层性能归因 | kernel 微基准；模型端 1024 输入 / 256 输出 token、并发 1 / 8 / 16，5 组成对 |
| 表 1B | 表 1 模型端的完整 2×2 消融 | 同表 1 模型端负载，decode core × producer fusion 四臂，5 组成对 |
| 表 2 | 混合前缀复用 | 每请求 2304 token（2048 共享前缀 + 256 独立后缀）；1 请求/秒；`exceeds_gpu`/`fits_gpu` 两场景各 3 个 seed，各 360 秒 |
| 表 3 | 混合状态抢占恢复 | 两个请求，各 8192 输入 / 32 输出 token；固定请求与抢占顺序，5 组 |
| 表 A | 量化的 Memory / Quality Trade-off | KV 容量 3 次构建、TPOT 融合栈 5 组成对、完整 WikiText-2 困惑度 |

指标口径：

- **TTFT**：请求到达到首个输出 token 的时间。
- **稳态 TPOT**（表 1、表 1B、表 A）：所有序列都已输出首个 token 后，不含预填充的解码步骤中，token 间隔的均值。
- **请求级 TPOT**（表 2）：单个请求首末输出 token 之间的平均 token 间隔。
- **成对降幅 / 比值**：先在每组内计算优化配置相对同组基线的变化，再取各组中位数；不直接用两列中位数相除。

### 表 0：GDN decode hot path 改了什么

只说明结构变化，不放性能数字（数字见表 1/1B）；对照的是 `gdn_decode_frontend_backend`/`gdn_decode_core_backend` 均为 `unfused`/`fla` 的历史路径。

| 阶段 | 历史路径 | 当前默认实现 |
| --- | --- | --- |
| 输入量化 | `in_proj_qkvz` / `in_proj_ba` 各自量化输入 hidden state | `decode_shared_fp8_quant`：一次 `fp8_quant_per_token` 产出的 FP8 A8，供两个投影的 `forward_quantized` 共享（仅 W8A8_FP8 执行方案） |
| 输入 Projection | q/k/v/z、b/a 六个独立 Linear | 收口为 `in_proj_qkvz`（q\|k\|v\|z）与 `in_proj_ba`（b\|a）两个 packed projection，按执行方案决定 1 次或 segmented 多次 GEMM |
| Conv（prefill / chunked prefill / 混批） | 逐序列 `F.conv1d` + SiLU（`gdn_prefill_conv_backend="torch"`） | FLA packed `causal_conv1d`，按 `cu_seqlens_q` 一次处理所有序列（`"fla"`，默认） |
| Conv（decode） | 同 prefill 路径，逐序列临时缓冲拼接 history | `causal_conv_update_qkv` / `causal_conv_update_packed` 按 `state_slots` 原地更新 conv state，输出为 `in_proj_qkvz` 的行步长视图 |
| Recurrent core | gather state → FLA `fused_recurrent` → scatter 回 pool（`gdn_decode_core_backend="fla"`） | `gdn_decode_core_packed` 按 `state_slots` 直接原地读写 `recurrent_state_cache`，无 gather/scatter（`"cuda"`，默认） |
| 输出 | `Qwen3_5RMSNormGated` 输出 BF16 → `out_proj` 自行量化 | producer fusion 开启时 `forward_quantized` 直接产出 FP8 (`output_q`, `output_scale`) 喂给 `out_proj.forward_quantized`，省去中间 BF16 张量与独立量化 kernel |
| Decode 步 metadata | 每步在 host 上现拼 `input_ids`/`positions`/`block_tables` 等再整体拷入 device | `DecodeMetadataBuffers`：persistent device 缓冲 + 2-slot pinned staging ring，`data_ptr` 恒定；CUDA graph capture 后 replay 不再回填 |
| CUDA Graph | 稀疏 batch bucket（1/2/4/8 + 16 的倍数） | hybrid 模型在 `1..min(max_num_seqs, 32)` 内逐个 batch 精确捕获（dense bucket），之上仍稀疏捕获 |

### 表 1：GDN decode 优化的逐层性能归因

固定 FP8 W8A8 + FP8 KV、CUDA attention，关闭前缀缓存，GPU 显存利用率 0.85。kernel 段用独立微基准（冷 L2，24 个独立 state pool）；kernel 与 CUDA graph 整层这两行的实现（`operators/recurrent/gdn/cuda/kernel.py`）未被本轮涉及的六个提交触碰，沿用 `20260915-gdn-core-r1` 批次数字；模型端已按当前 HEAD 用 confirmation 协议重新测量（4 臂 2×2、并发 1/8/16、5 组成对，完整消融矩阵见表 1B）。

| 层级 | 测量对象 | 并发/Batch | Baseline | Optimized | 降幅 |
| --- | --- | ---: | ---: | ---: | ---: |
| Kernel（未重测，见上） | GDN recurrent 段，每层 | B=8 | 173.1 µs | 76.9 µs | 55.6% |
| Kernel（未重测，见上） | GDN recurrent 段，每层 | B=16 | 455.0 µs | 157.3 µs | 65.4% |
| 整层 CUDA graph（未重测，见上） | 完整 GDN 层 | B=8 | 287.0 µs | 200.2 µs | 30.2% |
| 整层 CUDA graph（未重测，见上） | 完整 GDN 层 | B=16 | 566.0 µs | 274.2 µs | 51.6% |
| 模型（本轮重测） | 稳态 TPOT，全融合栈 | C=1 | 13.701 ms | 12.379 ms | 9.65% |
| 模型（本轮重测） | 稳态 TPOT，全融合栈 | C=8 | 17.273 ms | 14.504 ms | 16.02% |
| 模型（本轮重测） | 稳态 TPOT，全融合栈 | C=16 | 24.460 ms | 16.669 ms | 31.86% |

kernel/整层两行早于本轮六个提交（GDN 投影收口、FLA prefill conv、producer fusion、hybrid dense graph bucket），其中 GDN 投影收口与 producer fusion 会改变整层前向的算子组成，这两行**可能已经随之变化、本轮未验证**，不作为当前实现的确认值，只保留作历史参照；kernel 本身的数学实现未被这些提交触碰，仍然有效。模型端是本轮唯一确认的层级，数字来自表 1B 的 `core_producer` 臂（decode core + producer fusion 全开），对 `baseline`（两者都关）逐组配对降幅中位数。

### 表 1B：GDN decode 优化消融（decode core × producer fusion）

`gdn_decode_frontend_backend` 固定 `cuda`（前端融合与 unfused 逐位一致，已验证过不再作为独立消融轴，见表 0）。评审建议里"共享 FP8 输入量化 / qkvz 合并投影 / dense CUDA graph bucket"分别作为独立消融行——这些在当前实现里都已经收口进 `gdn_decode_frontend_backend="cuda"` 与 CUDA graph 运行时内部，不是可单独开关的旋钮；重新拆出开关意味着在生产代码里恢复已经被有意合并掉的旧路径，本次不做。下表是当前 harness 实际支持、真实跑出的 2×2：

| GDN decode core | producer 融合 | 稳态 TPOT，C=1（ms/token） | 稳态 TPOT，C=8（ms/token） | 稳态 TPOT，C=16（ms/token） | C=8 降幅 | C=16 降幅 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ❌ | ❌ | 13.701 | 17.273 | 24.460 | — | — |
| ✅ | ❌ | 13.195 | 15.388 | 17.517 | 10.95% | 28.40% |
| ❌ | ✅ | 12.901 | 16.568 | 23.656 | 4.09% | 3.28% |
| ✅ | ✅ | 12.379 | 14.504 | 16.669 | 16.02% | 31.86% |

（C=1 降幅：core_only 3.73%、producer_only 5.84%、两者全开 9.65%，中位数皆来自 5 组成对。）收益主要来自 decode core：仅开 producer fusion 在 C=16 只降 3.28%，两者全开也不是两条单独收益的简单相加（16.02%/31.86% < 10.95%+4.09% 与 28.40%+3.28% 的算术和），说明两个融合点存在共享的开销削减而非完全独立可加。decode core 改变 K 向归约顺序、producer 融合尾声从 FP32 累加器量化，两条轴都与 unfused/无融合参照不逐位一致；已知数值效应见 correctness 门禁记录（`benchmark/correctness.py` `fusion` case）。

### 表 2：混合前缀复用

下表展示请求随机重复访问 6 份文档的场景。每份文档作为 2048 token 的前缀，每个请求再附加 256 token 的独立后缀；访问同一文档的请求可以复用前缀计算。两种配置使用相同的请求到达顺序和文档选择序列，每隔 512 token 保存一个 GDN 状态检查点，GPU 检查点池共有 8 个槽位。

- `gpu_only`：只使用 GPU 检查点池。
- `host_async`：增加 2 GiB CPU 检查点池，需要时异步恢复到 GPU。

每份文档沿前缀会产生多个检查点，8 个 GPU 槽位无法同时保留这 6 份文档的全部检查点。请求反复切换文档时，旧检查点会被替换；再次访问时，仅使用 GPU 的配置可能需要重算部分前缀，增加 CPU 检查点池后则可以恢复已保存的状态。下表只展示这种检查点容量不足的情况。两种配置都固定分配 13004 个 KV blocks，GPU 显存利用率设为 0.90，区别不在 KV 缓存容量。

SLO 为 **TTFT ≤ 500 ms 且请求级 TPOT ≤ 30 ms**。超时和未完成的请求也计入总请求数，视为未达标。达标吞吐 = 达标请求数 / 总测量时长（3 × 360 s）。

下表按场景拆分：`exceeds_gpu` 是上面描述的 6 文档、GPU 检查点池不够用的场景；`fits_gpu` 只反复访问 1 份文档，8 个 GPU 槽位始终够用，作为"不需要 host 层时它是否白白拖慢"的对照。

| 场景 | 配置 | 实际预填充 token/请求 ↓ | TTFT p50 / p95 / p99（ms）↓ | 请求级 TPOT p50 / p99（ms/token）↓ | SLO 达标 / 总请求 ↑ | 达标吞吐（请求/秒）↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `exceeds_gpu` | `gpu_only` | 1535.5 | 261.9 / 438.5 / 603.8 | 15.08 / 26.85 | 1064 / 1098 | 0.985 |
| `exceeds_gpu` | `host_async` | 256.0 | 50.3 / 65.7 / 86.5 | 13.52 / 15.87 | 1098 / 1098 | **1.017** |
| `fits_gpu` | `gpu_only` | 256.0 | 48.3 / 58.7 / 82.5 | 13.43 / 15.62 | 1098 / 1098 | 1.017 |
| `fits_gpu` | `host_async` | 256.0 | 48.4 / 60.2 / 83.2 | 13.43 / 15.61 | 1098 / 1098 | 1.017 |

`exceeds_gpu` 场景下，增加 CPU 检查点后每请求实际预填充从 1535.5 降到 256 token，TTFT p95 逐 seed 成对降幅中位数 **86.3%**（3 seed）。`fits_gpu` 场景两种配置的实际预填充和 SLO 达标率相同，TTFT p95 成对变化中位数为 **-3.5%**（即 host 层在不需要时有约 3~5% 的轻微开销，不是收益）；跨两个场景合并统计的 TTFT p95 降幅中位数是 39.3%，但这个合并数字把"帮大忙"和"轻微拖慢"两种效应混在一起，实际决策应该看场景拆分行，不看合并值。

### 表 3：混合状态抢占恢复

固定 FP8 W8A8 + FP8 KV、`attention_backend="cuda"`、`enforce_eager=false`、`TORCH_COMPILE_DISABLE=0`、`max_num_batched_tokens=4096`，GPU 显存利用率设为 0.85，换出主机内存预算为 2 GiB。三种配置均关闭前缀缓存，实际 KV blocks 数固定为 12000，避免缓存容量差异影响对照。

- `no_preempt`：不注入抢占，作为参照。
- `recompute`：抢占后释放状态，恢复时重新预填充。
- `hybrid_swap`：将 KV 和 GDN 状态一起保存到 CPU，恢复时换回 GPU。

测试在预填充期和解码期各注入一次抢占。**恢复停顿**只测解码期这一次：从触发抢占到恢复后输出下一个 token；额外重算量和总耗时则统计整个测试过程。5 组均通过抢占与恢复事件检查；`hybrid_swap` 与 `no_preempt` 的输出 token 逐位一致，`recompute` 与 `no_preempt` 不逐位一致——它重新 prefill 走 chunk kernel，且另一条请求被抢占后本请求的 decode 批结构也随之改变，逐位等价从不是 `recompute` 的设计保证（`benchmark/correctness.py` 门禁只记录这一差异，不作为失败条件）。

| 恢复策略 | 抢占恢复停顿（秒）↓ | 额外重算 token ↓ | trace 总耗时（秒）↓ |
| --- | ---: | ---: | ---: |
| `no_preempt` | — | 0 | 2.061 |
| `recompute` | 0.8505 | 12302 | 3.213 |
| `hybrid_swap` | 0.0558 | 0 | 2.117 |

本组恢复停顿从 850.5 ms 降到 55.8 ms（**-93.4%**，逐组比值中位数 **15.2×**，5 组），额外重算从 12302 token 降到 0。抢占由测试程序主动触发，不代表实际服务中的抢占频率。

### 表 A：量化的 Memory / Quality Trade-off

每个子协议都以该子协议的 BF16 配置为基线，括号内为相对 BF16 的比值。权重显存保留历史测量；困惑度使用完整 WikiText-2 raw test：累计 578 个窗口、297,192 个计分 token 的负对数似然（NLL），再计算 PPL，且经过运行时 KV 缓存。本批次（GDN decode core 默认 `cuda`）重测了三列：KV 容量 3 次冷构建、TPOT 5 组成对（1024 输入 / 256 输出 token、并发 1/8、GPU 显存利用率 0.85、关闭前缀缓存；三条路径都启用 GDN frontend + decode core，两个 W8A8 路径还启用 FP8 producer fusion）、完整 WikiText-2 困惑度；它比较的是完整 serving path，不是只切换量化或 FP8 KV 的单变量消融。

| 精度配置 | 权重显存（GiB）↓ | KV 容量（token）↑ | 稳态 TPOT，并发 1（ms/token） | 稳态 TPOT，并发 8（ms/token） | WikiText-2 PPL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bf16_fp16kv` | 7.83 | 43520 | 20.694 | 24.214 | 8.5065 |
| `w8a8_fp16kv` | 4.51 (0.58×) | 150528 (3.46×) | 13.645 (0.66×) | 16.139 (0.67×) | 8.5510 (1.01×) |
| `w8a8_fp8kv` | 4.51 (0.58×) | 296464 (6.81×) | 13.603 (0.66×) | 15.830 (0.65×) | 8.5586 (1.01×) |

在这个完整路径对照中，BF16 切到 W8A8 + FP16 KV 已带来约 33% 的 TPOT 降低；再切到 FP8 KV 后，单请求仅再低约 0.3%、并发 8 再低约 1.9%，但 KV 容量从 3.46× 提高到 6.81×。因此，观测到的主要延迟收益已出现在 W8A8 路径；FP8 KV 的主要收益是扩大缓存容量，而非显著降低单 token decode latency。

## 环境与运行

```bash
uv sync --extra dev

# FP8 W8A8 权重 + 运行时 FP8 KV（默认）
uv run python main.py

# BF16 权重 + BF16 KV
uv run python main.py --model "$HOME/huggingface/Qwen3.5-4B" --no-fp8-kv
```

CLI 支持官方 BF16 权重和 compressed-tensors INT8/FP8 W8A8 产物，可搭配 BF16 KV 或运行时 FP8 KV。Qwen3.5 的默认配置见下表；vision tower、MTP、KV 驱逐与投机解码未接入该 CLI。

### 配置与支持条件

`Config` 根据模型和执行配置选择默认实现，并记录日志。显式传值优先；不支持的显式配置会报错，不会静默改用其它实现。

| 功能                            | 开关与默认值                                                                                                                                   | 支持条件与行为                                                                                                                                                                                                                                              |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CUDA graph 执行                 | `enforce_eager=None`：Qwen3.5 默认解析为 `False`；显式 `True` 强制 eager                                                                       | 仅在 batch size 与已捕获的大小完全一致时回放 graph，避免填充行改写 GDN 状态；因此 hybrid 模型按 1..min(max_num_seqs, 32) 逐个 batch 捕获（每张图约 12 MiB 显存），之上仍按 16 的倍数稀疏捕获，桶外 batch 使用 eager。capture 使用的 `cu_seqlens_q` 保留至 graph 销毁。CPU 检查点和 `hybrid_swap` 可与 graph 共用：异步传输不在 capture 内发起，计算流通过 event 等待恢复完成 |
| GDN decode 前端融合             | `gdn_decode_frontend_backend="auto"`                                                                                                           | Qwen3.5 纯文本、TP=1、BF16 且张量形状符合要求时选择 `"cuda"`，否则选择 `"unfused"`。CUDA 实现要求 sm_89；显式选择 `"cuda"` 但不满足条件时报错。结果与 unfused 实现逐位一致                                                                                  |
| GDN decode core                 | `gdn_decode_core_backend="auto"`                                                            | `gdn_decode_frontend_backend` 解析为 `"cuda"` 且 K=V=128、BF16、TP=1 时选择 `"cuda"`（sm_89），否则 `"fla"`；显式 `"cuda"` 不满足条件时报错。CUDA 实现按 `state_slots` 直接原地读写 recurrent state pool，替代 gather → FLA `fused_recurrent` → scatter。改变 K 向归约顺序，与 FLA 路径不逐位一致，数值契约是冻结容差与 teacher-forced decode-NLL（本地报告 §4.8） |
| GDN prefill conv 前端 | `gdn_prefill_conv_backend="fla"` | prefill / chunked prefill / 混批的 causal conv + SiLU 走 FLA `causal_conv1d`（packed `cu_seqlens`，conv state 一次进出）；`"torch"` 为逐序列 `F.conv1d` 对照路径。conv state 与对照逐位一致；输出对 FP64 oracle ≤ 1 BF16 步（对照路径因多一次 BF16 中间舍入为 ≤ 3 步） |
| 输出量化融合（producer fusion） | `w8a8_producer_fusion=True`；`operator_backend="cutlass"`，FP8 producer 默认使用 `"cuda"`                                                      | 需要 `quantization="w8a8_fp8"` 产物。两个 1-centered RMSNorm（含 residual add）直接输出下游 GDN / attention 输入投影与 gate_up 的 FP8 数据，SiLU·mul 直接输出 down_proj 的 FP8 数据；GDN 归一化门控与 attention 输出门控（仅 CUDA producer）直接输出 out_proj / o_proj 的 FP8 数据，省去中间 BF16 张量与独立量化 kernel                                                                                                                            |
| 混合前缀复用                    | `enable_prefix_cache=True`；GPU 检查点数量和间隔由 `hybrid_state_cache_slots` / `hybrid_state_cache_interval` 控制                             | 只能复用同时具有 KV 和 GDN 检查点的前缀。KV 命中边界缺少检查点时，先计算并保存该处状态，后续相同前缀的请求才能复用                                                                                                                                          |
| GDN 检查点的 CPU 存储           | `hybrid_state_host_bytes=None`：Qwen3.5 且启用前缀缓存时为 2 GiB，否则为 0                                                                     | 按内容哈希查找检查点，与抢占恢复的请求快照使用独立内存池。显式设置正数但不满足支持条件时报错                                                                                                                                                                |
| 混合状态抢占恢复                | `preemption_recovery="auto"`：Qwen3.5 默认使用 `"hybrid_swap"`，主机内存预算 `hybrid_swap_host_bytes` 默认为 2 GiB；其它模型使用 `"recompute"` | 仅在抢占时触发，不要求开启前缀缓存。换出时保留内容哈希，共享块也复制；换回时复用 GPU 中仍驻留的相同内容块。整个传输分块都已命中时跳过 CPU → GPU 复制；部分命中时先复制到暂存区，再只写入需要恢复的 KV 块。GDN 状态从快照精确恢复                            |

## 复现

`benchmark/workload.json` 提供四张表的快速检查配置：每表 1 组，表 2 使用单个 seed 跑 120 秒，困惑度只评估前 20000 token，本卡约 20 分钟。它用于检查流程和结果数量级，不等同于上表的测量规模；上表实际组数、seed 数和时长见「实测结果」。样本不足时，`render` 会在表格下方提示。

```bash
# 跑四张表；加 --tables table1 只跑表 1
# 可选表名：table1 table2 table3 tableA_tpot tableA_capacity tableA_ppl
uv run python -m benchmark.experiments pilot --config benchmark/workload.json --out data/readme-fp8/quick

# 从落盘结果生成表格，不加载模型
uv run python -m benchmark.experiments render --batch data/readme-fp8/quick --phase pilot
```

表 1/1B 的四臂由 `benchmark/config.py::FUSION_ARMS` 定义（decode core × producer fusion，GDN 前端固定 `"cuda"`，并发 1/8/16）。表 1（模型端）/1B/2/3 来自当前 HEAD 的 confirmation 批次 `20260917-hotpath-refreeze-r1`（本地）；表 1 的 kernel / 整层两行未随本批次重测，仍是 `20260915-gdn-core-r1` 批次数字（见表 1 正文说明）；表 A 未重测，仍是 `20260915-gdn-core-r1` 批次。

`20260917-hotpath-refreeze-r1` 的 `render` 用的是非 `--strict` 模式：`benchmark/orchestrator.py`（Table 3 correctness 校验器）与 `benchmark/summary.py`（Table 3 门禁）在 confirmation 跑批期间修了一处已知不一致（`recompute` 不该按逐 token 相等校验，`benchmark/correctness.py` 的 `6ebfb56c` 已经放宽过同一条比较，orchestrator/summary 当时没跟着改），这两个文件的改动发生在冻结 correctness 门禁的源码快照之后，`--strict` 的源码逐文件核对会因此拒绝。这两处改动只影响门禁与汇总逻辑本身，不影响任何一次 GPU 测量；完整的 `--strict` 证据封存需要在这两个文件也进入快照后重新走一遍三张表的 confirmation（表 2 约 1h45m），本批次未做，是已知遗留项。
