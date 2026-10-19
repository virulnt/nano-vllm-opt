# nano-vllm-opt 架构图

这组图说明 Qwen3.5 的三条执行路径：量化解码、混合前缀缓存、抢占恢复。维度以 Qwen3.5-9B 为例；当前引擎支持 FP8 W8A8 + FP8 KV，GDN 递归状态固定为 BF16。图中 FP8 GDN 标注对应历史实验配置。性能结果见 [README](../README.md#性能)，实验条件见[实测明细](benchmark-details.md)。

第一次读可以先看图 01，再看图 03、11；CuTe FP8 GEMM 细节见图 15。图 13 说明 benchmark 证据链，图 14 是可选的 ARC 缓存策略。MTP 不在图中，见[补充说明](#保留能力mtp-投机解码)。

![系统总览](01-overview.svg)

| 图 | 内容 | 文件 |
| --- | --- | --- |
| 01 | 系统总览：调度、模型计算与状态存储 | [编辑](01-overview.excalidraw) · [SVG](01-overview.svg) |
| 02 | 一步推理：调度、packed metadata 与 graph 边界 | [编辑](02-engine-step.excalidraw) · [SVG](02-engine-step.svg) |
| 03 | 解码流程：GDN、注意力和 MLP | [编辑](03-decode-flow.excalidraw) · [SVG](03-decode-flow.svg) |
| 04 | GDN 层：CUDA decode 与 FlashInfer prefill | [编辑](04-gdn-layer.excalidraw) · [SVG](04-gdn-layer.svg) |
| 05 | GDN decode kernel：状态更新、融合与同步 | [编辑](05-gdn-decode-kernel.excalidraw) · [SVG](05-gdn-decode-kernel.svg) |
| 06 | Attention：FlashInfer plan/run 与 FP8 KV 页 | [编辑](06-attention-fp8-kv.excalidraw) · [SVG](06-attention-fp8-kv.svg) |
| 07 | FP8 W8A8：五个 producer 融合点与 CuTe GEMM | [编辑](07-w8a8-fusion.excalidraw) · [SVG](07-w8a8-fusion.svg) |
| 08 | 前缀复用：匹配、恢复、FlashInfer 状态导出 | [编辑](08-prefix-flow.excalidraw) · [SVG](08-prefix-flow.svg) |
| 09 | 可复用边界：KV 与 GDN 状态对齐 | [编辑](09-prefix-boundary.excalidraw) · [SVG](09-prefix-boundary.svg) |
| 10 | 状态快照：GPU / CPU 两级缓存 | [编辑](10-checkpoint-lifecycle.excalidraw) · [SVG](10-checkpoint-lifecycle.svg) |
| 11 | 抢占恢复：调度判断与传输顺序 | [编辑](11-preemption-flow.excalidraw) · [SVG](11-preemption-flow.svg) |
| 12 | 换出换回：状态机、资源归属与水位 | [编辑](12-swap-state-machine.excalidraw) · [SVG](12-swap-state-machine.svg) |
| 13 | 性能证据：benchmark 指标、配对与重测边界 | [编辑](13-results.excalidraw) · [SVG](13-results.svg) |
| 14 | 附录：ARC 缓存替换策略 | [编辑](14-arc-appendix.excalidraw) · [SVG](14-arc-appendix.svg) |
| 15 | CuTe FP8 GEMM：分档、TMA 流水、split-K 与 epilogue | [编辑](15-fp8-gemm.excalidraw) · [SVG](15-fp8-gemm.svg) |

## 读图约定

- 蓝色表示 token 和控制流，紫色表示计算和 GDN 状态，青色表示 KV，橙色表示传输或量化 scale。
- 实线箭头表示数据依赖或状态变化，虚线箭头表示条件、恢复或反馈；灰色无箭头虚线连接局部放大图。
- 方格只示意布局，格数不代表元素数。`block_table`、slot 等取值是示例，不是固定配置。
- 文档把 GDN checkpoint 称为“状态快照”，代码仍使用 `GDNCheckpointManager` 等名称。
- 图 01 的容量曲线按张量形状计算，不是延迟测量；性能数据以[实测明细](benchmark-details.md)为准。

## 维度与记号

下表和图中的“符号 ↔ 代码”由 [`symbols.py`](symbols.py) 维护。运行 `python docs/symbols.py` 输出表格，加图编号输出对应页脚；`--check` 检查图中的记号。函数、类和配置字段保留代码原名。

| 简写 | 含义 | 代码名 | Qwen3.5-9B |
| --- | --- | --- | --- |
| `B` | 本步序列数 | `len(seqs)` | — |
| `T` | packed query token 总数；纯单 token decode 时 T=B | `cu_seqlens_q[-1]` | — |
| `q_i` | 第 i 条序列本轮 query 数 | `seq.num_scheduled_tokens` | — |
| `d` | hidden size | `hidden_size` | 4096 |
| `I` | MLP 中间维度 | `intermediate_size` | 12288 |
| `P` | KV 物理块总数 | `num_blocks` | — |
| `S_blk` | 每块 token 数（KV 页长） | `block_size` | 16 |
| `J` | batch 内最长 block table 的块数 | `block_tables.shape[1]` | — |
| `L_A` | full-attention 层数 | `full_attention 层数` | 8 |
| `L_G` | GDN 层数 | `linear_attention 层数` | 24 |
| `R` | 一个 GDN pool 的 slot 容量（各 pool 分别计算） | `HybridStatePool.capacity` | — |
| `H_q` | attention query heads | `num_heads` | 16 |
| `H_kv` | attention KV heads | `num_kv_heads` | 4 |
| `D` | attention head_dim | `head_dim` | 256 |
| `H_k` | GDN key heads | `num_key_heads` | 16 |
| `H_v` | GDN value heads | `num_value_heads` | 32 |
| `D_k` | GDN key head_dim | `key_head_dim` | 128 |
| `D_v` | GDN value head_dim | `value_head_dim` | 128 |
| `C` | GDN conv 通道数 2H_kD_k+H_vD_v | `conv_dim` | 8192 |
| `w` | GDN 卷积窗口宽度 | `conv_kernel_size` | 4 |
| `M / N_in / N_out` | Linear 的行数 / 输入宽度 / 输出宽度 | `GEMM 行数 / input_size / output_size` | — |
| `M / N / K` | GEMM 行数 / 输出宽度 / 归约维度 | `a.shape[0] / b.shape[0] / a.shape[1]` | — |
| `BM / BN / BK` | GEMM CTA tile 的行 / 列 / K 维大小 | `cfg.bm / cfg.bn / cfg.bk` | — |
| `A_q / s_A` | W8A8 量化激活 / per-token scale | `x_q / x_scale` | — |
| `W_q / s_W` | W8A8 量化权重 / per-channel scale | `weight / weight_scale` | — |
| `K_q / V_q` | 8-bit KV payload | `k_cache / v_cache` | — |
| `s_K / s_V` | KV per-token-per-head scale | `k_scales / v_scales` | — |
| `s_min` | KV scale 下限 | `KV_SCALE_MIN` | 1e-6 |
| `N_SM` | SM 数 | `sm_count` | — |
| `gate_out` | attention 输出门 | `attention 的 gate（q_proj 后半）` | — |
| `β` | GDN 写入步长 σ(b) | `beta` | — |
| `g` | GDN 衰减门（log 域，≤0） | `gate（GDN 衰减门）` | — |
| `S_t` | 一个请求一层的 GDN recurrent state | `recurrent_state_cache[state_slots[b]]` | — |
| `q_hat / k_hat` | GDN 中 L2 归一化的 q / k | `L2 归一化后的 query / key` | — |
| `h_i` | 第 i 块的链式 block hash | `hash_blocks 注册的链式 hash` | — |
| `τ_KV` | KV 连续命中的 token 边界 | `KV 连续命中的 token 边界` | — |
| `τ*` | 退到最深可用 GDN 状态快照后的可恢复边界 | `GDNCheckpointManager.clamp 的返回值` | — |
| `T1 / T2` | ARC 驻留分区（recent / reused） | `_t1 / _t2` | — |
| `B1 / B2` | ARC ghost（只存 hash） | `_b1 / _b2` | — |
| `T1_active / T2_active` | 在用块回池后要进入的分区 | `_t1_active / _t2_active` | — |
| `pending_T1 / T2` | GDN 状态快照已预留未发布的归属 | `_pending_t1 / _pending_t2` | — |
| `p` | ARC 的 T1 目标大小 | `target_t1` | — |
| `c` | ARC 容量 | `ARC 容量（capacity）` | — |

三个容易混淆的名字：`S_t` 是 GDN 递归状态，`S_blk` 是 KV 页长；GDN 衰减门写作 `g`，注意力输出门写作 `gate_out`；MLP 的 gate / up 则是 `gate_up_proj` 输出的前后两半。

## 执行路径说明

源码路径相对仓库根目录。以下说明执行条件、状态布局与取舍。

### 背景

#### 01 系统总览

9B 有 32 层：每 3 层 GDN 后接 1 层 full attention，共重复 8 次。hidden size 为 4096，MLP 中间维度为 12288，取自[模型配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)。代码按 `layer_types` 建层，不写死这个比例。

GDN 的状态大小与序列长度无关，注意力 KV 则随长度增长。W8A8 下，输入 RMSNorm 产生的同一份量化激活可供 GDN 的两个投影或注意力的 q/k/v 投影使用；GEMM 和量化后端在启动时确定。

CUDA graph 默认开启。非投机模式只对纯 decode 批回放，GDN 要求 batch 大小与已捕获的 bucket 完全相同，不能补空行。

#### 一步是怎么跑的

`Scheduler.schedule` 先检查传输完成情况、尝试启动一条 FIFO 换回、按水位提前换出，再安排 decode 和 prefill，最后预留快照槽。

本步只有第一个 prefill 请求能被 token 预算截断，后续请求必须完整放入剩余预算。GDN 快照还会影响分块位置：

- 候选位置包括间隔边界（默认 512 token）、prompt 尾部和 KV 分叉点。prompt 尾部为 `(L - 1) // S_blk * S_blk`，重放同一 prompt 最多只能共享到这里。
- 默认 `in_kernel` 在前向中途保存快照。保存位置须对齐 KV 块，且距本步起点为 64 token 的整数倍；没有合法位置时，调度步停在候选位置并保存末态。
- 间隔边界和分叉点会停止本步后续 prefill 准入。仅到达 prompt 尾部时不停止：该请求只剩最多一块待计算，不必为它阻塞后面的短请求。

前缀匹配和快照边界检查在 `BlockManager.allocation_plan` 内完成，调度器据此检查容量与增长余量。

### 主线 1 · 量化与解码

#### 03 解码流程

A 栏是一步推理，B 栏是一层 decoder 的 GDN、注意力和 MLP。橙框标出激活量化融合位置。

在 RTX 5090、CUDA W8A8 量化配置下，GDN 的卷积、递归、门控归一化和量化输出属于同一个 CUDA kernel，不是图中每个框各启动一次 kernel。其他配置见图 05 与下文 GDN 解码 kernel。

#### GDN 层

CUDA 单 token core 用于已有状态的纯 decode 批，没有其他 decode 实现，不支持的配置在 preflight 直接报错。prefill、分块 prefill 和混批的分块递归只走 FlashInfer `chunk_gated_delta_rule`（`gdn_prefill_core_backend="flashinfer"`），状态按行直接读写活动池与检查点池，8-bit 编解码与 `[V,K]` 转置由 `checkpoint_quant.cu` 的 gather / scatter kernel 完成；卷积默认自研 CUDA 变长 kernel（`gdn_prefill_conv_backend="cuda"`，`torch` 为逐位一致的参考路径）。

sm_90 及以上的单 token core 融合卷积；更早架构先运行独立 `causal_conv_update_packed`。MTP 逐位置验证也使用独立卷积。

#### GDN 解码 kernel

CUDA core 直接按 slot 读写状态池，不需要逐层收集和回填本批状态。投影与 core 是两段，不能把投影优化计入 core 的收益。

- `in_proj_qkvz` 和 `in_proj_ba` 共用一份量化激活，分别输出 `[q|k|v|z]` 和 `[b|a]`。W8A8 下是两个 GEMM；浮点投影按 `segmented` 执行。
- 活动递归状态默认 BF16，可显式选 FP32 或 FP8。FP8 路径每步反量化、更新，再沿 K 维按列量化，保存 FP32 scale。
- epilogue 完成每 head 的 RMSNorm 和输出门控。`out_proj` 开启 W8A8 融合且量化后端为 CUDA 时，最后完成的 CTA 汇总全部 head 的 absmax，生成量化激活及 scale，直接供 `out_proj` 使用；否则输出 BF16，再单独量化。
- 融合卷积时，共享同一 key head 的 CTA 组成 cluster，rank 0 等所有成员读完旧 Q/K 历史后再写回。MTP 验证不走这条融合卷积路径。

##### CTA 内算法与同步

一个 CTA 处理一条序列的一个 value head，共 256 个线程、8 个 warp，`D_k = D_v = 128`。

| Warp | 前处理分工 |
| --- | --- |
| 0 / 1 | Q / K 的卷积、SiLU 和 L2 norm |
| 2 的 lane 0 | decay 和 β；β 先舍入到 BF16 |
| 3 | 本 head 的 `SiLU(z)`，以 FP32 暂存 |
| 4–7 | V 的卷积、SiLU 和历史更新，每 warp 32 个通道 |

随后全部 warp 参与递归：读取状态、计算预测和增量、更新状态、计算输出。三处主要 CTA barrier 分别保护前处理结果、预测部分和、输出部分和及 absmax。8-bit 状态量化后写回，warp 0 完成输出归约和 epilogue。

输出保留原有舍入顺序：`readout -> BF16 -> RMSNorm -> BF16 -> 乘 norm 权重 -> BF16 -> 乘 SiLU(z) -> BF16`。`SiLU(z)` 自身保持 FP32。融合量化另有跨 CTA 的内存同步和计数；融合卷积另有 cluster 同步，不能把上述三处 barrier 当作全部同步。

入口见 `myvllm/models/qwen3_5.py` 的 `_cuda_decode_core`；线程分工见 `operators/recurrent/gdn/cuda/gdn_decode_core.cu`。递归 core 对照的测量口径见[实测明细](benchmark-details.md#gdn-decode-core-与-flashinfer)，不与模型级 TPOT 混用。

#### 注意力与 FP8 分页 KV

新鲜 prefill 直接用本轮算出的原精度 K/V；decode、前缀命中和分块 prefill 需要读取缓存页。

attention 全部由 FlashInfer（fa2）执行。新鲜 prefill 读本轮原精度 K/V；decode、前缀命中与分块 prefill 直接读 FP8 页及其 per-(token, head) FP32 scale，不先反量化成临时页。每步在 host 上规划一次，所有层共享规划结果；decode 的页索引由 persistent device 页表在 GPU 上展开。KV 写入仍是自研 CUDA kernel。

原精度 KV 与 FP8 KV 都只配 `flashinfer`，页长只要求是 ≥16 的 2 次幂。MTP 验证步同样经 FlashInfer 规划，验证 graph 每个 batch 一份 graph 模式规划、replay 前重新规划，因此与 eager 的 attention 舍入可差 1 个 BF16 ulp。`main.py` 默认选择 FP8 KV。

#### W8A8 与生产者融合

“生产者融合”指上游算子直接生成量化激活，省去独立的量化 kernel 和中间 BF16 激活读写。五个配置键是 `rmsnorm_qkv`、`gdn_norm_out_proj`、`o_proj`、`rmsnorm_gate_up`、`silu_mul_down`。

CUDA core 已包含 decode 的门控归一化，因此 `gdn_norm_out_proj` 的独立算子只用于 prefill。core 内量化不另算一个融合点。

权重、激活与 KV 的 8-bit 量化只有 FP8（E4M3，qmax 448）一种格式，所有量化与融合算子都只有 CUDA 实现。GDN 投影是否量化由 compressed-tensors 产物的 `ignore` 列表决定，`lm_head` 不量化。

#### 15 CuTe FP8 GEMM

![CuTe FP8 GEMM：分档、TMA 流水与 split-K](15-fp8-gemm.svg)

`operators/gemm/fp8/cute/kernel.py` 先按 M/N/K 与设备选择 tile，确定 split-K 计划，再复用已编译 kernel。图中展开 RTX 5090 的 sm_120 路径，不表示其它设备也使用同一流水。

- producer warp 通过 TMA 填充共享内存环；MMA warps 等 full 后用 `ldmatrix` 取数并做 FP32 累加。`consumer_release` 晚于最后一次读取，避免 stage 被提前覆盖。
- split-K 部分和先写 FP32 workspace，最后到达的 CTA 按固定 split 顺序求和并复位计数器，再融合 per-token / per-channel scale。
- epilogue 转换为 BF16 / FP16，经 `stmatrix` 写入 shared、完成代理可见性同步后由 warp 0 发出 TMA store。首次编译与计数器分配必须在 capture 外 warmup。

这些是执行机制，不是性能承诺；对应微基准为 `benchmark.gemm_tensorwise_bench`。
4070 SUPER 的 Qwen3.5-4B 投影在 65–80 行另选 BM=80 的 cp.async tile，避免 BM=128
的尾块开销；不改 split-K 策略，其他设备和形状仍用原分档。

#### CuTe 默认后端

下列 `LLM(...)` 字段默认是 `auto`，在启动时解析。兼容的 BF16 Qwen3.5 默认用 CuTe
生产者；MTP 仍需显式开启。可单独指定 `torch` 或 `separate` 做 A/B。

| 选项 | 适用时的默认值 | 作用范围 |
| --- | --- | --- |
| `mtp_draft_head_backend` | `cute_fused` | SM89 / SM120 上的 BF16 MTP + FP8 Draft Head。用 BF16 舍入后的分数归约，屏蔽补齐列，不写完整 logits；未量化 Draft Head 用 `separate`。 |
| `mtp_rejection_backend` | `cute` | 只替换非贪心 MTP 拒绝采样；仍由同一个 Sampler 构造 Target 概率，只采首拒绝或 bonus 行。随机数消费顺序不同，不保证同 seed 逐 token 一致。 |
| `qwen35_qk_norm_rope_backend` | `cute` | 替换 Prefill、Verify、Draft 的 Torch Q/K 路径；普通 Decode 仍按 `decode_qkv_preprocess_backend` 选 CUDA 或 Torch。 |
| `qwen35_final_rmsnorm_backend` | `cute` | Target/MTP 末层 residual + RMSNorm，输出 BF16；不替换 LM Head。 |
| `gdn_prefill_gate_backend` | `cute` | 仅 prefill 路径，包括 Verify 混批的 Prefill 部分。输出交给原 FlashInfer，不改状态池。 |
| `gdn_decode_core_backend` | `cuda` | Qwen3.5 普通单 token GDN decode 默认使用 CUDA 融合 core；旧配置 `auto` 仍等价于 `cuda`。非 GDN 模型不绑定该 core。SM89 / SM120 上可显式选 `cute`（相同 BF16 / 16+32 heads / 128 维约束）：独立 CUDA conv、CuTe SIMT 递归原地更新状态、独立 gated RMSNorm。不改变 MTP verify 选择。 |
| `gdn_verify_core_backend` | `auto` | 启用 MTP 时，SM89 / SM120 上的 BF16 模型和活动态（16 个 Q/K head、32 个 V head、维度 128）默认选 `cute`，其他配置选 `cuda`。`cute_sm120` 是旧别名；RTX 5090 的特化仍由 kernel 按设备和形状选择。显式 `cute` 不满足条件时报错；与原生 CUDA 不保证生成相同 token。 |

Q/K 与 Final RMSNorm 的 CuTe 路径和 Torch 路径有数值差异，贪心输出也可能分叉。显式选择
CuTe 后端时，不满足适用条件会报错。

MTP CLI A/B：给 `--mtp <产物目录>`，分别用 `--mtp-draft-head-backend separate` / `cute_fused`；
两臂用同一个 `--mtp-draft-vocab`（或都不传），保持默认 FP8 Draft。独立 BF16 对照用
`--mtp-draft-head-quantization unquantized`，不与 `cute_fused` 混用。
Target Head 始终保留 BF16；启动时在 graph capture 外预热选中的后端。

MTP 验证与普通解码共用全词表的采样概率计算；即使 top-k 很小，也不缩短 softmax 的归约维度，
以免浮点舍入改变 top-p 边界保留的 token。生成尾部按下步实际剩余预算缩短 Draft 递推，
负责写 MTP KV 的首遍前向不省略。

Draft GEMM+Argmax 的独立入口在 `operators/gemm/fp8/cute/argmax.py`。它沿用
`sm120.py` 的 TMA 或 `sm80.py` 的 cp.async、Tensor Core MMA 和 per-token/per-channel scale，
在 epilogue 按 BF16 舍入后的分数选每行每 tile 的最大值，再归约成 token ID。SM89 在 tile 内
对 BF16 分数和局部列号做整数打包，用 warp `redux.sync.max.u32` 同时比较分数和并列次序；GEMM
和末级归约由一次 TVM-FFI 调用提交，缩短两次 kernel launch 间的 host 空隙。它借鉴
[FlashSampling](https://flashsampling.github.io/FlashSampling/) 不物化完整 logits 的做法，
但 Draft 是确定性 argmax，不加 Gumbel 噪声；同分按词表局部列号取首项，再映射回原 token ID。

```bash
uv run --with ninja python -m benchmark.mtp_fp8_draft_head_bench \
  --hidden-size 4096 --vocab 248320 8192 --batches 1 8 16 \
  --out benchmark/results/mtp-fp8-head.json
```

微基准固定同一份合成 FP8 权重、scale 和 BF16 输入。分别测预量化后的 GEMM+Argmax
与包含激活量化的 Draft Head；CUDA Event 记录交错 Graph replay 的轮均延迟，结果保留
p50、p95 和原始样本。SM89 / SM120 都先检查 ID 一致再计时。融合不减少权重读取量：
9B 整词表 FP8 权重约 970 MiB。不应把小词表热权重的延迟直接外推到真实 Draft Step；
多份轮换权重或端到端生成可以检验 L2 驻留的影响。

真实 MTP 验证可使用本地 `tests.benchmarks.mtp_path_profile_local`（需本地测试文件及
数据），用同一 `--target`、`--mtp`、`--k 4 --batches 1 8 16` 分别运行
`--draft-head-backend separate` 与 `cute_fused`，输出到不同的 `--out`。该脚本分别记录
未插桩的端到端吞吐和插桩的 Draft 阶段延迟；`propose` 包括 Draft Layer、Head、metadata
和同步，`draft_head[M=...]` 按实际 Head 行数归类。

### 主线 2 · 混合前缀缓存

#### 混合前缀流程

KV 命中不等于能直接继续计算：GDN 还需要同一位置的递归状态。流程是先匹配 KV 链式哈希，再退到最深可用快照，从 GPU 或 CPU 恢复后只计算剩余后缀。没有匹配快照就从头计算。

#### 09 前缀对齐与可复用边界

`GDNCheckpointManager.clamp` 在两级目录中找最深可用快照；深度相同时优先 GPU。

GPU 和 CPU 快照共用 `hybrid_state_checkpoint_dtype`。Qwen3.5 开启前缀缓存时，递归状态固定为 BF16，卷积状态保持模型 dtype；不再接受显式 FP8 或 FP32 前缀快照。9B 的 BF16 快照约为 25.5 MiB。

活动态和快照同格式时逐字段拷贝，不再量化。Prefill 中途导出时，FlashInfer 的 FP32 状态直接舍入到 BF16 快照，不经过 FP8。

#### 10 GDN 状态快照：两级缓存与生命周期

![GDN 状态快照：两级缓存与生命周期](10-checkpoint-lifecycle.svg)

默认 GPU 池为 73 槽（9B BF16 约 1.82 GiB）、CPU 池为 2 GiB，均使用 LRU；GPU 可选 ARC。CPU 层使用 pinned 内存。9B 实验中的 32 GiB CPU 层是显式配置，不是默认值。

GPU 快照分两步写入：

1. **预留**：调度末尾用预览哈希申请槽，跳过已被引用的槽；重复内容不重复申请。候选优先级为分叉点、prompt 尾部、decode 边界、间隔边界。
2. **发布**：前向后先注册 KV 哈希，再核对快照的预览哈希。全部一致才发布，不一致则中止并报错。

GPU 淘汰的快照只有仍值得保留、KV 前缀仍驻留且传输资源可用时，才降级到 CPU。值得保留指分叉点、prompt 尾部、decode 边界，或曾被复用过的快照。GPU 槽全部被引用、无法预留时，也可从步末活动态直接保存到 CPU，但不保存普通间隔点。

CPU 快照经历 `FREE -> CAPTURING -> READY`，传输完成前不可命中。CPU 命中后，H2D 在本步前向之前排入，compute stream 通过 CUDA event 等待；有可用槽时再回填 GPU，回填失败不影响恢复。中转槽用尽时最多等待最早的一次恢复；活动状态槽已满则推迟准入，不退到更浅的前缀。

恢复目标会被完整覆盖，因此不先清零。覆盖必须等上一使用者的计算结束，后续前向必须等恢复完成。图 10 A 栏用 ARC 展示分区，默认 LRU 没有 T1 / T2 和 ghost。

### 主线 3 · 抢占恢复

#### 11 抢占恢复流程

调度顺序为：检查传输完成情况、尝试换回、按水位提前换出、安排 decode、接纳 prefill。KV 和 GDN 在同一计算位置保存；换出完成前保留源资源，换回完成后才允许继续计算。

#### 12 KV + GDN 状态换出换回状态机

恢复时优先复用 GPU 上仍驻留且内容一致的 KV 块，只搬运缺失部分。GDN 状态始终从本请求的 swap 快照恢复，不使用前缀快照代替。

host 页和 GPU 中转缓冲按块主序排列，GPU 侧 gather / scatter 负责重排。KV payload、KV scale 和 GDN 各状态字段共用一次传输完成事件。swap host 池与前缀快照 CPU 池独立，预算互不借用。

`preemption_watermark` 默认开启，包含两项检查：

- **准入余量**：接纳新请求或换回时，默认为活动请求再增长一块留余量。这是容量检查，不是预先占住物理块，不能保证恢复后不再被抢占；重算模式也使用这项检查。
- **提前换出**：hybrid swap 在 decode 前检查下一步需求，从运行队列尾部提前换出，但不抢最后一条运行请求。来不及时仍可触发反应式抢占；若在途换出已足以满足需求，则等一步而不是多抢一个请求。

`hybrid_swap_restore_headroom_tokens` 只调整换回侧的增长余量，默认一整块，范围为 `0..kvcache_block_size`，要求 hybrid swap 和水位同时开启。设为 0 仍保护本步缺少的尾页，不改变新请求准入或提前换出规则。

host 空间不足时，`hybrid_swap_overflow='recompute'` 默认退回重算；设为 `reject` 则报错。

### 基准与可选策略

#### 13 性能证据与复现口径

图 13 区分 GEMM 算子、GDN 递归 core 和两类请求级 benchmark。`benchmark.resume render` 仅读取完整落盘结果，不加载模型、不重新测量 GPU。图中不预填当前性能值；记录批次的数字见[实测明细](benchmark-details.md)，当前版本的性能需由 RTX 5090 新批次确认。

#### 14 附录：ARC 替换策略

KV 的 `prefix_cache_eviction_policy` 和 GDN GPU 层的 `hybrid_state_gpu_eviction_policy` 默认均为 `lru`。ARC 只是可选的替换策略，混合前缀缓存不依赖它。

`T1/T2` 保存空闲池中仍有缓存内容的块，分别表示近期加入、已被复用；在用块记入 `T1_active/T2_active`，释放后回到对应分区。`B1/B2` 只保留淘汰内容的哈希，命中 ghost 仍需重算。

B1 命中增大 T1 目标容量 `p`，B2 命中减小它。在用块计入容量，但不能被淘汰。T2 内仍按最近访问时间选淘汰对象，不按命中次数排序。

`myvllm/engine/kv/prefix_cache.py` 针对块分配器作了几项调整：优先使用空白块；尚无哈希的 decode 块先记入 `T1_active`，注册哈希时再检查 ghost；冷 miss 下 T1 满时可直接淘汰而不留 ghost；同批重复块合并和 swap 回滚只改变所有权，不算前缀访问。

### 保留能力：MTP 投机解码

9B 主表未开启 MTP，也没有 9B / 5090 的 MTP 性能结论。当前仅支持 Qwen3.5 text-only，并要求 FP8 KV 和 CUDA GDN decode core。

`mtp_model` 指向 `python -m myvllm.quant.mtp_artifact` 从 BF16 base 抽出的 `mtp.*` 产物；W8A8 产物不含这部分权重。使用 `--mtp` 或 `speculative_method="mtp"` 开启后，CLI 与 `Config` 的默认 `k` 都是 4，即每步最多提议 4 个 draft token。可分别用 `--spec-tokens` 或 `num_speculative_tokens` 覆盖。

MTP 开启时，`mtp_draft_head_quantization="fp8"` 默认生效：启动时从目标输出头生成独立的 FP8 E4M3 权重，draft 使用逐行动态激活量化与 CuTe FP8 GEMM。可设为 `"unquantized"` 恢复原精度。可选的 `mtp_draft_vocab` 对两种模式都生效，只缩小 draft 词表。MTP 层仍为 BF16，目标验证仍使用原精度的全词表输出头；draft 量化可能改变接受率。

Qwen3.5 的 GDN 活动递归状态固定存 BF16。每步在 FP32 中递归更新，写回时舍入 BF16，MTP 验证的下一位置从这个舍入值继续。GPU/CPU 前缀递归快照也固定为 BF16；hybrid swap 按活动态原格式搬运。Attention KV 格式独立。

每条序列持有 `1+k` 个 GDN 状态槽，验证为每个位置保存状态，接受后只移动槽索引，不复制状态。只有已接受 token 才进入 KV 前缀哈希和快照。纯验证批可用 CUDA graph，混批走常规路径。

`mtp_draft_cuda_graph=True`（CLI `--mtp-draft-cuda-graph`）可单独开启 Draft Graph（默认关闭），需要 MTP、`k >= 2`，且不能与 `enforce_eager=True` 并用。首遍 MTP KV 写入仍走 eager；后续逐 token 按实际 batch 大小回放，FlashInfer 仍在图外重规划。没有精确 bucket 的递推步沿用 eager，不补写 KV 页。

验证支持温度、top-p / top-k / min-p 和 presence penalty。由于验证使用 paged prefill，近似平局时可能与非投机路径选出不同 token，不保证整条输出逐 token 一致。实现见 `myvllm/engine/speculative.py`、`myvllm/engine/spec_graph.py` 和 `myvllm/models/qwen3_5_mtp.py`。

## 修改图

编辑 `.excalidraw` 后重新导出 SVG，不直接改 SVG：

```bash
python docs/symbols.py --check
python docs/export_svg.py                         # 全部图
python docs/export_svg.py 02 04 05 06 07 08 12 13 15  # 指定编号
```

需要 PNG 时加 `--png`，依赖 `rsvg-convert` 和 Noto Sans CJK SC 字体。记号先改 `symbols.py`，再更新图中页脚。公式源代码在图片元素的 `customData.latex`，修改后需用 `latex + dvisvgm` 重新生成并替换内嵌图片。
