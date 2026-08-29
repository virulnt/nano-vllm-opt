# nano-vllm-opt

基于 nano-vLLM，在 RTX 4070 SUPER 12 GB 单卡上优化 Qwen3.5-4B 纯文本推理，主要解决三个问题：解码时的小算子开销、共享前缀的重复计算，以及请求被抢占后的状态重算。

- **量化与 CUDA 融合**：使用 compressed-tensors FP8 W8A8 权重和运行时 FP8 KV 缓存；融合 GDN decode 前端算子，用直接寻址 recurrent state pool 的 CUDA decode core 替代 gather → FLA → scatter，并将输出量化并入上游算子，减少中间张量读写。
- **混合前缀复用**：用 ARC 管理 KV 前缀缓存，在 GPU 和 CPU 上保存 GDN 状态检查点，让共享前缀的请求跳过已有计算。
- **混合状态抢占恢复**：将 KV 和 GDN 状态一起异步换出到 CPU，恢复请求时一起换回，避免重新计算。

**Highlights**

- CUDA fusion：并发 8 稳态 TPOT **-7.3%**
- Prefix reuse：TTFT p99 **-88.0%**，SLO 达标吞吐 **+23.4%**
- Hybrid swap：抢占恢复停顿 **1.133 s → 61.4 ms（-94.6%）**，零额外重算
- W8A8 + FP8 KV：KV 容量 **6.74×**

## 实测结果

测试环境：RTX 4070 SUPER 12 GB（driver 610.57.04）、CUDA 12.8、PyTorch 2.10.0+cu128、Triton 3.6.0。以下结果只代表各表列出的配置和负载，不同批次的数字不能混算；结果来源见「复现」。

| 表 | 内容 | 测试负载与次数 |
| --- | --- | --- |
| 表 1 | CUDA 融合：从局部算子到端到端收益 | kernel 微基准；1024 输入 / 256 输出 token、并发 1 / 8 / 16，端到端对照测量 5 组 |
| 表 2 | 混合前缀复用 | 每请求 2304 token（2048 共享前缀 + 256 独立后缀）；1 请求/秒；3 个 seed，各 360 秒 |
| 表 3 | 混合状态抢占恢复 | 两个请求，各 8192 输入 / 32 输出 token；固定请求与抢占顺序，测量 5 组 |
| 表 A | 量化的 Memory / Quality Trade-off | KV 容量 3 次构建、TPOT 融合栈 5 组成对、完整 WikiText-2 困惑度 |

指标口径：

- **TTFT**：请求到达到首个输出 token 的时间。
- **稳态 TPOT**（表 1、表 A）：所有序列都已输出首个 token 后，不含预填充的解码步骤中，token 间隔的均值。
- **请求级 TPOT**（表 2）：单个请求首末输出 token 之间的平均 token 间隔。
- **成对降幅 / 比值**：先在每组内计算优化配置相对同组基线的变化，再取各组中位数；不直接用两列中位数相除。

### 表 1：CUDA 融合——从 kernel 到模型

固定 FP8 W8A8 + FP8 KV、CUDA attention、GDN 前端融合（前端融合与 unfused 逐位一致，已不作消融轴），关闭前缀缓存，GPU 显存利用率设为 0.85。消融两条轴：**GDN decode core**（按 `state_slots` 直接原地读写 recurrent state pool 的 CUDA kernel，替代 gather → FLA recurrent → scatter）与 **producer fusion**。先用独立 kernel 微基准（冷 L2，24 个独立 state pool）测量 decode core 前后的开销，再在相同执行配置下运行并发 1 / 8 / 16 的推理测试。端到端耗时为五组成对中位数。

| 测量范围               | 测量对象                        |                基线 → 优化后 | 结果                                                   |
| ---------------------- | ------------------------------- | ---------------------------: | ------------------------------------------------------ |
| kernel                 | GDN recurrent 段，每层，B=8     |          173.1 → 76.9 µs     | 与移植的 vLLM packed Triton 参照（78.1 µs）持平        |
| kernel                 | GDN recurrent 段，每层，B=16    |          455.0 → 157.3 µs    | **−65%**；参照 156.4 µs                                |
| 整层（CUDA graph）      | GDN 层，B=8 / B=16              | 287.0 → 200.2 / 566.0 → 274.2 µs | −30% / −52%；24 层折算 2.1 / 7.0 ms/step          |
| 模型：仅 decode core   | 并发 8 / 16 稳态 TPOT           | 18.046 → 16.138 / 25.329 → 18.330 ms/token | 成对降幅中位数 **10.57% / 27.59%**       |
| 模型：两种融合均开启   | 并发 8 / 16 稳态 TPOT           | 18.046 → 15.830 / 25.329 → 18.077 ms/token | 成对降幅中位数 **12.25% / 28.57%**       |

并发 1 的 TPOT 为 14.348 → 13.845（core）/ 13.599（两者）ms/token。收益随并发增长：并发 ≤ 8 时 batch-local state 仍留在 48 MB L2，可删的主要是三次 kernel 的 L2 往返与 gate / beta 小 kernel；并发 16 起 recurrent state（每序列 2 MiB）溢出 L2，gather / scatter 各付一次 DRAM 往返，直接寻址把它们整段删掉。整层折算与模型实测对得上（并发 8 节省 1.91 ms/step vs 折算 2.1 ms；并发 16 节省 7.00 ms vs 7.0 ms）。仅开 producer fusion 的一行降幅 0.97% / 0.79%，不据两者全开的一行单独判断它的收益。decode core 改变 K 向归约顺序，与 FLA 路径不逐位一致；数值契约与真实模型 teacher-forced decode-NLL（差 ≤ 0.42%）见本地报告 §4.8。

### 表 2：混合前缀复用

下表展示请求随机重复访问 6 份文档的场景。每份文档作为 2048 token 的前缀，每个请求再附加 256 token 的独立后缀；访问同一文档的请求可以复用前缀计算。两种配置使用相同的请求到达顺序和文档选择序列，每隔 512 token 保存一个 GDN 状态检查点，GPU 检查点池共有 8 个槽位。

- `gpu_only`：只使用 GPU 检查点池。
- `host_async`：增加 2 GiB CPU 检查点池，需要时异步恢复到 GPU。

每份文档沿前缀会产生多个检查点，8 个 GPU 槽位无法同时保留这 6 份文档的全部检查点。请求反复切换文档时，旧检查点会被替换；再次访问时，仅使用 GPU 的配置可能需要重算部分前缀，增加 CPU 检查点池后则可以恢复已保存的状态。下表只展示这种检查点容量不足的情况。两种配置都固定分配 13004 个 KV blocks，GPU 显存利用率设为 0.90，区别不在 KV 缓存容量。

SLO 为 **TTFT ≤ 500 ms 且请求级 TPOT ≤ 30 ms**。超时和未完成的请求也计入总请求数，视为未达标。达标吞吐 = 达标请求数 / 总测量时长（3 × 360 s）。

| 配置 | 实际预填充 token/请求 ↓ | TTFT p99（ms）↓ | 请求级 TPOT p99（ms/token）↓ | SLO 达标 / 总请求 ↑ | 达标吞吐（请求/秒）↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gpu_only` | 1535.5 | 963.2 | 43.35 | 719 / 1098 | 0.666 |
| `host_async` | 256.0 | 116.6 | 27.90 | 1098 / 1098 | **1.017** |

增加 CPU 检查点后，每请求实际预填充从 1535.5 降到 256 token；TTFT p99 从 963.2 降到 116.6 ms（**-87.9%**），达标吞吐从 0.666 升到 1.017 请求/秒（**+52.7%**）。

### 表 3：混合状态抢占恢复

固定 FP8 W8A8 + FP8 KV、`attention_backend="cuda"`、`enforce_eager=false`、`TORCH_COMPILE_DISABLE=0`、`max_num_batched_tokens=4096`，GPU 显存利用率设为 0.85，换出主机内存预算为 2 GiB。三种配置均关闭前缀缓存，实际 KV blocks 数固定为 12000，避免缓存容量差异影响对照。

- `no_preempt`：不注入抢占，作为参照。
- `recompute`：抢占后释放状态，恢复时重新预填充。
- `hybrid_swap`：将 KV 和 GDN 状态一起保存到 CPU，恢复时换回 GPU。

测试在预填充期和解码期各注入一次抢占。**恢复停顿**只测解码期这一次：从触发抢占到恢复后输出下一个 token；额外重算量和总耗时则统计整个测试过程。5 组均通过抢占与恢复事件检查，三种配置的输出 token 完全一致（GDN decode core 默认 `cuda` 下重测）。

| 恢复策略 | 抢占恢复停顿（秒）↓ | 额外重算 token ↓ | 测试总耗时（秒）↓ |
| --- | ---: | ---: | ---: |
| `no_preempt` | — | 0 | 2.728 |
| `recompute` | 1.1550 | 12302 | 4.338 |
| `hybrid_swap` | 0.0604 | 0 | 2.786 |

本组恢复停顿从 1.155 s 降到 60.4 ms（**-94.8%**，逐组比值中位数 **19.12×**，5 组），额外重算从 12302 token 降到 0。抢占由测试程序主动触发，不代表实际服务中的抢占频率。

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

表 1 的四臂由 `benchmark/config.py::FUSION_ARMS` 定义（decode core × producer fusion，GDN 前端固定 `"cuda"`，并发 1/8/16）。表 1/3/A 来自 `gdn_decode_core_backend` 默认 `"cuda"` 的批次 `20260915-gdn-core-r1`（本地）；表 2 仍是 core=`"fla"` 时的历史批次，未重测。
