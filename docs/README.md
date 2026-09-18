# nano-vllm-opt 架构图

14 张图统一按 Qwen3.5-9B / RTX 5090 的主配置绘制：FP8 W8A8 + FP8 KV、FP8 GDN 活动态、73 槽默认 GPU 快照池；图 13 引用 [README 性能](../README.md#性能) 与 [实测明细](benchmark-details.md#0-9b--rtx-5090-重测2026-10-03) 的 2026-10-03 批次。编号就是阅读顺序；每张图有 `.excalidraw`、SVG 两份：`.excalidraw` 是唯一事实源，SVG 由 [`export_svg.py`](export_svg.py) 渲染，PNG 不入库。图 01 的容量曲线按 9B 几何计算；图 06 B 栏是 9B / 5090 的容量实测，不把旧 4B 数据挪用。MTP 投机路径未纳入这三条主线的图示与实测，边界见下方补充。

![系统总览](01-overview.svg)

| 图 | 标题 | 内容 | 文件 |
| --- | --- | --- | --- |
| **背景** | | | |
| 01 | 系统总览 | 调度、前向、GDN state 与 paged KV 的位置，每请求状态随长度的增长 | [编辑](01-overview.excalidraw) · [SVG](01-overview.svg) |
| 02 | 一步是怎么跑的 | 连续批处理、step n 的 packed metadata 与 `prefill_groups`、一个 engine step 的固定顺序 | [编辑](02-engine-step.excalidraw) · [SVG](02-engine-step.svg) |
| **主线 1 · 量化与解码** | | | |
| 03 | 解码流程 | 一步的外层流程，一层 decoder 的 FP8 decode 算子链与融合点 | [编辑](03-decode-flow.excalidraw) · [SVG](03-decode-flow.svg) |
| 04 | GDN 层 | 张量形状、delta rule、prefill / decode 执行路径 | [编辑](04-gdn-layer.excalidraw) · [SVG](04-gdn-layer.svg) |
| 05 | GDN 解码 kernel | FLA 对照、原地更新状态、融合 conv / 量化、CTA cluster、独立 conv 备选路径 | [编辑](05-gdn-decode-kernel.excalidraw) · [SVG](05-gdn-decode-kernel.svg) |
| 06 | 注意力与 FP8 分页 KV | FP8 paged KV 布局与字节数、按 group 的读取语义、decode CTA 映射与 split-K | [编辑](06-attention-fp8-kv.excalidraw) · [SVG](06-attention-fp8-kv.svg) |
| 07 | W8A8 与生产者融合 | 5 个融合点、量化协议与 epilogue 反量化、backend preset、量化产物决定的边界 | [编辑](07-w8a8-fusion.excalidraw) · [SVG](07-w8a8-fusion.svg) |
| **主线 2 · 混合前缀缓存** | | | |
| 08 | 混合前缀流程 | 一条请求从匹配、clamp、分层命中到只算后缀、写回与降级 | [编辑](08-prefix-flow.excalidraw) · [SVG](08-prefix-flow.svg) |
| 09 | 前缀对齐与可复用边界 | KV 命中深度退到状态快照，active state 与快照的格式和大小 | [编辑](09-prefix-boundary.excalidraw) · [SVG](09-prefix-boundary.svg) |
| 10 | GDN 状态快照：两级缓存与生命周期 | GPU 层、host 层状态机，stream 顺序，两级之间的写入 / 降级 / 命中 / 回填 | [编辑](10-checkpoint-lifecycle.excalidraw) · [SVG](10-checkpoint-lifecycle.svg) |
| **主线 3 · 抢占恢复** | | | |
| 11 | 抢占恢复流程 | 一步 schedule 里的换回 / 水位 / 抢占决策，一个被抢占请求的 stream 时间线 | [编辑](11-preemption-flow.excalidraw) · [SVG](11-preemption-flow.svg) |
| 12 | KV + GDN 状态换出换回状态机 | 序列状态机、资源归属、host 页池、copy stream 路径、高低水位 | [编辑](12-swap-state-machine.excalidraw) · [SVG](12-swap-state-machine.svg) |
| **结果与附录** | | | |
| 13 | 三条主线实测结果 | 9B / 5090：问题 → 机制 → 证据 | [编辑](13-results.excalidraw) · [SVG](13-results.svg) |
| 14 | 附录：ARC 替换策略 | 可选策略（默认 LRU）：分区、ghost 反馈、块的分配与释放 | [编辑](14-arc-appendix.excalidraw) · [SVG](14-arc-appendix.svg) |

## 读图约定

- 流程图（03、08、11）只画执行顺序，机制细节留在同组后面的图里；实测数字在图 06 B 栏（KV 容量）和图 13（主表），几何推算标注为推算。
- 颜色：蓝色是 token 和控制流，紫色是计算和 GDN state，青色是 KV，橙色是传输或量化 scale。
- 箭头：实线表示数据依赖或状态迁移，虚线表示条件、恢复或反馈；不带箭头的灰色虚线表示局部展开。
- 矩阵方格只示意布局，格数不代表元素数；图中的 block_table、slot 等是自洽的示例值。
- 图与 README 统一把 GDN 的 checkpoint 叫「状态快照」；代码名照写，对应 `GDNCheckpointManager`、`HostCheckpointIndex` 等类。
- 图 06 B 栏的 KV 容量与图 13 来自 9B / 5090 的 [实测明细](benchmark-details.md#0-9b--rtx-5090-重测2026-10-03)。量化 / GDN、前缀、抢占分别来自独立批次；容量与 TPOT 使用不同的显存预算，不合并为一次运行结果。
- 公式只用来说明算法和布局。舍入、非有限值、mask 和各 backend 的具体行为以代码和测试为准。

## 维度与记号

图里的维度和公式量都用下表的缩写；函数、kernel、类、Config 字段、存储张量等没有缩写的对象照写代码全名，一个缩写只对应一个代码名。下表和每张图底部的「符号 ↔ 代码」行都由 [`symbols.py`](symbols.py) 生成：直接运行输出本表，加图编号输出该图的页脚，加 `--check` 检查图里用到的缩写是否都在表里。改记号只改这个脚本，不为了文档去改代码里的名字。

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
| `A_q / s_A` | W8A8 量化激活 / per-token scale | `x_q / x_scale` | — |
| `W_q / s_W` | W8A8 量化权重 / per-channel scale | `weight / weight_scale` | — |
| `K_q / V_q` | 8-bit KV payload | `k_cache / v_cache` | — |
| `s_K / s_V` | KV per-token-per-head scale | `k_scales / v_scales` | — |
| `s_min` | KV scale 下限 | `KV_SCALE_MIN` | 1e-6 |
| `U` | decode 沿 context 的 split 数 | `num_splits` | — |
| `L_max` | 本批最长 context | `max_context_len` | — |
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

容易混淆的几处：`S_t` 是 GDN recurrent state，`S_blk` 是 KV 页长。代码里 GDN 的衰减门和 attention 的输出门都叫 `gate`，图里分别写成 `g` 和 `gate_out`。MLP 里 `SiLU(gate)·up` 的 gate / up 是 `gate_up_proj` 输出的前后两半，与前两者无关。ARC 的记号沿用论文写法，对应 `ArcFreeBlockQueue`（KV）和 `ARCPolicy`（GDN 状态快照）里的同名私有字段。

## 各图补充说明

图中源码路径都相对仓库根目录。以下只写图面放不下、但读图需要的上下文。

### 背景

#### 01 系统总览

- 「3 层 GDN + 1 层 full attention，重复 8 次」在 9B 上也成立；text config 是 32 层（24 GDN、8 full attention），hidden size 为 4096，MLP 中间维度为 12288；代码按 `layer_types` 排列，不写死比例。数值取自 [Qwen3.5-9B text_config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)。图 01、02、04、06 的张量维度已同步为 9B。
- W8A8 INT8 / FP8 下，`input_layernorm` 产出的一份 A8 同时供 GDN 的两个输入投影和 attention 的 q/k/v 投影使用。GEMM 与 producer 的 backend 由 `Config` 固定，运行时不做探测。
- CUDA graph 默认开启（`enforce_eager=None` 解析为 `False`）；非投机模式只用于纯 decode 步，投机模式另外捕获纯验证批（见下文）。混合模型只回放与 batch 大小完全相同的 bucket。
- 图上的 ①②③ 标出三条主线落在哪些组件上，各主线从图 03、08、11 开始看。

#### 02 一步是怎么跑的

- 分块规则：本步只有第一个 prefill 能被 token 预算截断，后面的 prefill 必须整段放下，否则本步停止准入。
- GDN 状态快照还会进一步决定每个 prefill 停在哪里（`GDNCheckpointManager.chunk_limit`）。候选点有三类：固定间隔边界（默认 512 token）、prompt 尾部（`(L−1) // S_blk · S_blk`，即重放同一 prompt 时 KV 最多能命中到的位置）、KV 分叉点。默认 `in_kernel` 模式下 FLA 分块算子在前向中途导出这些点，只有找不到合法导出点时才截断调度步；合法点必须同时对齐 KV 块和 FLA 的 64 token 分块网格。
- 间隔边界和 KV 分叉点结束本步 prefill 准入，prompt 尾部不结束：尾部之后最多剩一块，下一步必然收尾，串行化只会让短 prompt 被逐条推进。
- CPU 侧顺序由 `Scheduler.schedule` 决定：先 poll 传输、启动一条 FIFO 换回、按水位提前换出，再排 decode、排 prefill，最后为本步所有快照写入点预留 GPU 槽。

### 主线 1 · 量化与解码

#### 03 解码流程

按「一步 → 一层」展开纯 decode 路径：A 栏是一步的外层流程，B 栏是一层 decoder 里 GDN、GQA、MLP 三条 FP8 算子链，橙框是 producer 融合点。B 栏 GDN 的 conv、recurrence 和 A8 输出框表示同一个 CUDA core 的阶段及输出（5090、CUDA W8A8 量化条件满足时），不是三个独立 kernel；旧架构或其他量化配置的路径见图 05。

#### 04 GDN 层

- CUDA frontend 与单 token core 只用于 cached 单 query decode；prefill、chunked prefill 与混批的 conv 由 `gdn_prefill_conv_backend` 决定（默认 `fla`），递归走 FLA chunk kernel。sm_90+ 单 token core 将 conv 融入同一 kernel；更早的架构仍先运行独立 `causal_conv_update_packed`。MTP 逐位置验证仍使用独立 conv。
- W8A8 激活的 per-token scale 和 KV 的 per-token-per-head scale 是两套不同的量化方式。

#### 05 GDN 解码 kernel

图 05 把图 04 里 cached 单 token decode 单独展开：A 栏是 FLA core 的 state gather / scatter；B 栏以 5090、CUDA W8A8 量化为例画融合 core 的阶段与输出（不是多个 kernel）；C 栏展开 CTA、cluster 与跨 CTA 的量化收尾；D 栏是改动理由；E 栏展开旧架构、FLA frontend 或 MTP 验证使用的独立 conv kernel。FLA 和 CUDA 两个分支共用输入投影，投影合并的收益不算在 core 替换上。

- `in_proj_qkvz` 与 `in_proj_ba` 用同一份 A8，输出分别是 `[q|k|v|z]` 和 `[b|a]`。W8A8 下是两个 GEMM；浮点 GDN 投影按 `segmented` 执行。
- sm_90+ 的单 token CUDA core 默认融合 conv，直接从原始 qkvz 计算而不先改写投影；同 key head 的 value-head CTA 组成 cluster，等待所有成员读完旧 Q/K history 后由 rank 0 写回。更早的架构使用独立 `causal_conv_update_packed` 原地改写 qkvz 的前 C 列；`causal_conv_update_qkv`（frontend=cuda 且 core=fla）写出三块连续的 Q/K/V 交给 FLA。两个独立入口共用 conv device helper。
- CUDA core 按 slot 直接更新 recurrent pool；epilogue 做 per-head RMSNorm、乘 norm 权重，再乘前处理已计算的 `SiLU(z)`。9B 默认活动态为 FP8（可显式改为 INT8）：每步反量化、更新、重新量化，scale 随状态一起保存。`out_proj` 为开启 producer 的 W8A8 且对应量化 backend 为 CUDA 时，`gdn_decode_core_gated_norm_quant_packed` 令各 CTA 暂存 BF16 输出与 head amax，由最后完成的 CTA 跨 head 归约并生成 A8 payload/scale，直接交给 `out_proj.forward_quantized`；否则 core 输出 BF16，再走独立量化。MTP 逐位置验证可融合量化，但 conv 仍独立。
- CUDA core 与 FLA 不逐位一致，容差见测试。

##### CTA 内算法与同步

一个 CTA 处理一条序列的一个 value head，256 个线程分为 8 个 warp，`D_k = D_v = 128`。融合 conv 的 GatedNorm 路径在 prologue 中按下表生产中间量；此时 warp3 处理的是输出门控 z，不是递归所用的 decay / β。

| Warp | 前处理分工 |
| --- | --- |
| warp0 | Q 的 conv + SiLU + L2 norm，每个 lane 处理 4 维 |
| warp1 | K 的 conv + SiLU + L2 norm，每个 lane 处理 4 维 |
| warp2 lane0 | 计算 decay = exp(g) 和 β；β 先舍到 BF16 再升回 FP32 |
| warp3 | 计算本 head 全部 128 维 `SiLU(z)`，每个 lane 处理 4 维，存入 FP32 `s_output_silu` |
| warp4 | V 的 0–31 通道：conv + SiLU，写回对应 history |
| warp5 | V 的 32–63 通道：conv + SiLU，写回对应 history |
| warp6 | V 的 64–95 通道：conv + SiLU，写回对应 history |
| warp7 | V 的 96–127 通道：conv + SiLU，写回对应 history |

V 与 `SiLU(z)` 都不依赖 Q/K norm 或 recurrent state，因此不必串在它们之后；Q/K 仍各用单 warp 归约，保持原来的归约次序。未融合 conv 时，warp0/1、warp4–7 读取独立 conv 已处理的 Q/K/V，分工不变；Raw 变体不读取 z，也不执行 warp3 的输出门控计算。

后续仍按图 04 的衰减、预测、delta rule、rank-1 更新和读出公式执行，只改变前处理的执行者：

1. **barrier 1** 发布 Q/K/V、decay、β 和预计算的 `SiLU(z)`。融合 conv 时，Q/K 的新 history 暂存 shared memory；V history 由当前 value-head CTA 独占，可直接写回。随后 `cluster_arrive()` 标记本 CTA 已读完旧 Q/K history。
2. **全部 8 个 warp 参与 recurrence。**state 进入寄存器，8-bit（INT8 / FP8）先按列 scale 反量化；衰减后，各 warp 计算 prediction 的部分和，**barrier 2** 发布这些部分和。
3. 各线程归约自己 4 列的 prediction，求 δ，做 rank-1 更新并计算 readout 的部分和；8-bit 同时累积列 absmax。**barrier 3** 发布 readout / absmax，供后续状态量化和输出使用。
4. 8-bit state 按列归约 absmax、重新量化写回；warp0 归约 readout 并完成 epilogue。输出逐级遵循 `readout → BF16 → RMSNorm → BF16 → ×norm_weight → BF16 → ×SiLU(z) → BF16`，预计算的 `SiLU(z)` 本身保持 FP32，不额外舍到 BF16。
5. 启用 core 内激活量化时，再由该 token 最后完成的 CTA 归约全部 head 的 amax，生成 payload / scale，并复位计数器。此阶段原有的 fence、CTA barrier 与原子计数保持不变。

V 与输出 `SiLU(z)` 的生产者调整复用 barrier 1，不新增 CTA barrier；上述三处 CTA barrier 不代表整个融合 kernel 的同步总数。单 token 融合 conv 仍在末尾 `cluster_wait()` 后由 rank 0 写回 Q/K history；逐位置变体仍用末尾 CTA barrier 保护 `s_output_silu` 等 shared memory，避免下一 token 提前覆盖当前 token 尚未读完的数据。

接线在 `myvllm/models/qwen3_5.py` 的 `_cuda_decode_core` / `_project_gated_output`，输入约束见 `operators/recurrent/gdn/cuda/kernel.py` 与 `myvllm/preflight.py`。CTA 调度与舍入边界见 `operators/recurrent/gdn/cuda/gdn_decode_core.cu` 的 `gdn_decode_core_kernel`；图 04 的递归公式不变。kernel 与层级的实测见 [benchmark-details.md](benchmark-details.md)「GDN 解码」。

#### 06 注意力与 FP8 分页 KV

- fresh prefill 用本轮算出的原精度 K/V，不回读 FP8；decode、prefix hit 与 chunked prefill 从 FP8 页读取。9B 生产配置中 `quantized_prefill_backend=auto` 在前提满足时解析为 `flash_attn`：prefix hit / chunked prefill 先反量化被引用的页到 256-token 临时页，decode 和 KV 写入仍用 CUDA 量化页。图 06 C 栏画的是满足前提时的 `flash_attn` 消费端；显式 `native` 或 `auto` 缺少前提时走 `paged_prefill_quantized`。
- FP8 KV 与 `cuda` / `triton` attention、16 token 页长成套使用，原精度 KV 与 `flash_attn`、256 的倍数页长成套使用，由 `myvllm/preflight.py` 校验。
- 分页 KV 也是主线 2 的基础：前缀复用按页的链式 hash 命中，见图 08、09。

#### 07 W8A8 与生产者融合

图 07 的五个 producer 键仍是 `rmsnorm_qkv`、`gdn_norm_out_proj`、`o_proj`、`rmsnorm_gate_up`、`silu_mul_down`。另有三个非 producer 能力：`gdn_decode_norm_in_core`（CUDA core 的 GatedNorm）、`gdn_decode_conv_in_core`（sm_90+ 单 token 融合 conv）、`gdn_decode_quant_in_core`（`out_proj` 为开启 producer 的 W8A8，且量化 backend 为 CUDA）。图示默认 `core=cuda` 时，`gdn_norm_out_proj` 只覆盖 prefill（图中②）；若显式选 `core=fla`，decode 也可走该 standalone producer。core 内量化不计作第六个 producer。

INT8 和 FP8 用同一套接线，只换量化尾段的 policy（qmax 分别是 127 和 448）。带 gate 的 producer（attention gate、GDN gated RMSNorm）只有 CUDA 实现；triton preset 下按 `Config` 走不融合的路径，这是配置决定的，不是运行时回退。GDN 投影量不量化，由 compressed-tensors 产物的 `ignore` 列表决定。

### 主线 2 · 混合前缀缓存

#### 08 混合前缀流程

从请求到达画到 decode 结束：KV 链式匹配 → clamp 到快照 → GPU / CPU / 无命中三路，在 `num_cached_tokens = τ*` 汇合，然后只 prefill 后缀；右侧支路是 GPU 槽满时的淘汰与降级。边界怎么算见图 09，两级快照的细节见图 10。

#### 09 前缀对齐与可复用边界

- 命中流程：KV 按链式 block hash 连续匹配，`GDNCheckpointManager.clamp` 把命中深度退到两层里最深的快照；深度相同时用 GPU 层。
- 两层用同一格式，由 `hybrid_state_checkpoint_dtype` 决定。Qwen3.5 开启前缀缓存时 auto 解析为 `fp8`（活动态显式为 `int8` 时跟随为 `int8`）：recurrent state 为 E4M3 / int8 负载加每（层，头，v）一个 FP32 scale，conv state 保持 BF16，每份约 13.9 MiB；`fp32` 每份约 49.5 MiB。9B 默认活动池同为 FP8，从活动池保存 / 恢复快照是逐字段拷贝、逐位一致；活动态与快照不能混用 INT8 与 FP8，单独将活动态或快照改为 FP32 时需重新考虑量化边界。

#### 10 GDN 状态快照：两级缓存与生命周期

![GDN 状态快照：两级缓存与生命周期](10-checkpoint-lifecycle.svg)

- GPU 层（`HybridStateIndex`）当前默认 **73 槽（约 1 GiB）**、LRU（`hybrid_state_gpu_eviction_policy`，ARC 需显式选择），淘汰时跳过被 pin 的槽。host 层（`HostCheckpointIndex`）是 pinned 内存上的 LRU，`hybrid_state_host_bytes=None` 时取 2 GiB；9B 前缀实测显式设为 32 GiB（另有 8 GiB swap 预算），不是默认值。图 10 画的是默认 73 槽；图 13 将 8 槽作为两级缓存的机制对照（与默认 73 槽另行比较）。
- GPU 层分两步写入：
  1. `reserve`（`Scheduler.schedule` 末尾）：此时只有 preview hash。只读的 `plan_admission` 先选出 victim，确认拿得到槽后由 `apply_admission` 一次提交，记进 pending。同样内容已发布或已有 pending 保存时直接返回 -1，不为重复内容淘汰别的快照。`in_kernel` 下本步所有写入点按优先级「KV 分叉点 > prompt 尾部 > decode 边界 > 间隔边界」预留，避免间隔点抢走分叉点的槽。
  2. `settle`（postprocess，`hash_blocks` 之后）：canonical hash 与 preview 一致才 `publish`，不一致直接报错。
- host 层的状态是 FREE → CAPTURING → READY；generation 与 epoch 用来识别过期 handle，遇到直接报错。
- D 栏是两级之间的六条路径：写入、GPU 命中、直写、CPU 命中、回填，以及 GPU 淘汰后逐项过滤的降级（`_demote_gpu_victim`）。host 层主要由降级写入：被淘汰的快照是语义点（KV 分叉点、prompt 尾部、decode 边界）或被复用过，且 KV 前缀仍驻留，才经 staging 拷到 host；条件不满足的计入 `demote_skipped_*`。只有 GPU 预留因全部槽被 pin 而失败时，才从步末 active state 直写 host，且不收间隔边界。
- 命中 host 时，H2D 在同一步排进前向之前，并顺带回填一个 GPU 槽；先后关系由 CUDA event 表达。staging 用尽时准入循环最多等最老的一趟恢复落地；GDN active slot 持有者（running、分块 prefill 中途、换出未落地、换回中）已满 `max_num_seqs` 时请求推迟到下一步，不退回更浅的命中。
- 恢复写入的目标槽（从 GPU 快照载入、从 host H2D、hybrid swap 换回）都会被整片覆盖，所以分配时不清零，覆盖写入排在 compute stream 之后。A 栏按 ARC 画出 T1 / T2 与 ghost，默认 LRU 下没有这些分区。

### 主线 3 · 抢占恢复

#### 11 抢占恢复流程

A 栏是 `Scheduler.schedule` 里与抢占相关的判断顺序（poll → 换回 → 低水位预检 → decode 抢占 → 准入），B 栏是一个请求从被抢占到恢复的三条时间线。状态机与资源归属见图 12。

#### 12 KV + GDN 状态换出换回状态机

- 恢复时，仍驻留在 GPU 上的同内容 KV 块直接复用：一个 chunk 全部命中就跳过 H2D，部分命中时只把连续的 miss 区间搬到 staging 再 scatter。链式 hash 按 generation 缓存，plan、allocate、publish 三处共用。
- host 页与 staging 按块主序排布，转置只发生在 GPU 侧的 gather / scatter。
- 水位（`preemption_watermark`，默认开启）有两条规则。准入与换回为每个活动请求预留再长一块的余量（`_headroom`），这只是准入时刻的检查，不持续保留，所以只减少而不消除「换回后很快又被抢占」；重算模式下也生效。hybrid swap 下每步 decode 前按下一步的确定需求从队尾提前换出（`_proactive_swap_out`，不抢最后一条 running）。
- E 栏左半画高水位：余量怎么算、空闲块数落在哪一段分别接纳、推迟或装不下；右半对比反应式抢占与低水位预检在 step k / k+1 / k+2 上的时序，以及预检的两步供需条件。
- 反应式抢占保留为兜底：decode 需要新块时，如果在途的换出很快会腾出足够的块，这条序列等一步，不再多抢占一个请求。
- host 容量不足以换出时由 `hybrid_swap_overflow` 决定：默认 `recompute` 退回重算，`reject` 直接抛错。

### 结果与附录

#### 13 三条主线实测结果

同一指标的条形共用刻度，基线为灰色。量化 / GDN 行区分容量、C=16 TPOT 两种测量；前缀行是 8 槽仅 GPU 对 8 槽 + 32 GiB CPU 层的 120 s 窗口；抢占行是 9B 自然 KV、ServeGen 参数驱动的 0.65 人工洪峰（重算对换出 + 水位）。三者不是同一个 workload。

#### 14 附录：ARC 替换策略

ARC 是可选策略：`prefix_cache_eviction_policy`（KV）与 `hybrid_state_gpu_eviction_policy`（GDN GPU 层）默认都是 `lru`。它是替换策略上的增强，不是混合前缀成立的前提，所以放在附录。

`T1/T2` 是 free pool 里仍带缓存内容的块；`T1_active/T2_active` 记正在使用的块，回池后分别进 T1 或 T2；`B1/B2` 只保存 content hash。前缀命中的块，不管还在 free pool 里还是正被别的请求持有，都记进 `T2_active`，释放回池时才进 `T2`。ghost 命中时 KV 已经没了，需要重算。

`c` 是物理块容量，`p=target_t1` 初始为 0。B1 命中时 p 变大，B2 命中时 p 变小；步长与源码一样用整数除法，在删掉命中的 ghost、做本次替换之前算好，替换用调整后的 p。替换时 `n1=|T1|+|T1_active|`，active 块计入容量但不会被选为 victim。T2 只表示「被复用过」，选 victim 时仍按 last_accessed，不按命中次数。

`myvllm/engine/kv/prefix_cache.py` 是按分配器场景改过的 ARC，与 FAST'03 原版有几处不同：

- 优先分配空白块，但空白块同样走 admission，ghost 命中一样会调整 p 并进入 `T2_active`。
- decode 等场景分配块时还不知道 hash，先记到 `T1_active`，注册 hash 时再补做 ghost 判断。
- 冷 miss 时如果 T1 已满，可以直接淘汰，不留 ghost。
- 同批内的 canonical 合并和 swap 回滚只是拿回块的所有权，保留原分区，不算前缀命中。

## 9B / 5090 的图示口径与保留能力

9B 的 GDN 头数、层数及快照尺寸与 4B 相同，但 hidden / MLP 宽度分别是 4096 / 12288；FP8 KV 每 token 占 16,640 B（8 层 × K/V × 4 KV head × 256 维 payload 加 FP32 scale）。活动池默认 FP8（INT8 同字节数），单份 14,548,992 B（约 13.9 MiB）。图 01 的两条 KV 直线和状态横线按这些值重算；文本配置见[上游模型配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)，执行路径以 `myvllm/config.py`、`myvllm/preflight.py` 为准。

- **量化与 prefill**：9B / 5090 的 FP8 W8A8 + FP8 KV 档位实测权重 10.23 GiB、KV 容量 1,049,312 token、C=8 稳态 TPOT 7.70 ms；BF16 / BF16 档分别是 16.68 GiB、324,352 token、14.10 ms。容量和 TPOT 使用不同的显存比例，不能用它们计算同一运行中的显存用量。量化 KV + `cuda` 时 `quantized_prefill_backend=auto` 在已安装 flash-attn 等条件满足后选 `flash_attn`，只替换 prefill 消费端；显式 `native` 或 `auto` 条件不足时才走量化分页 prefill（图 06 C 栏的备选路径）。WikiText-2 PPL 三档分别为 7.023（BF16 / BF16）、7.021（FP8 / BF16）、7.026（FP8 / FP8），相对 BF16 的差异约为 −0.03% / +0.04%；仅说明该评测下 PPL 接近，不据此宣称量化提高质量。
- **前缀缓存**：默认 GPU 快照池为 73 槽（约 1 GiB），host 层默认 2 GiB；9B / 5090 测量显式使用 32 GiB host、8 GiB swap 预算。Mooncake 前 120 s、输入不截断、拉伸 5 倍的对照中，8 槽只开 GPU 时每请求预填充 8,530 token、TTFT p50 4.40 s；加 host 后 7,133 token、3.42 s。73 槽 + host 同为 7,133 token、3.40 s，CPU 命中次数由 275 降至 19。4 GiB / 300 s 的部署预算测量 CPU 只命中 3 次，不能用该工作点说明两级缓存的收益；图 13 使用 8 槽的 120 s 窗口，详见[实测明细](benchmark-details.md#0-9b--rtx-5090-重测2026-10-03)。
- **抢占恢复**：9B 在 RTX 5090 上按 ServeGen 参数合成洪峰（不是原始生产 trace），自然 KV、最大并发 384；开启水位的重算在 0.65 档洪峰请求完成时延 p95 为 299.0 s，换出 + 水位为 295.1 s。换出消除重算，水位主要抑制反复抢占与搬运；图 13 使用 9B 自然 KV，不再使用 4B 固定 KV 高压实验。

### 保留能力：MTP 投机解码

9B 主表没有开启 MTP，也没有 9B / 5090 的 MTP 性能数据。`speculative_method='mtp'` 仅支持 Qwen3.5 text-only：`mtp_model` 指向 `python -m myvllm.quant.mtp_artifact` 从 BF16 base 单独抽取的 `mtp.*` 产物（W8A8 产物不含此权重），并要求 FP8 KV 与 CUDA GDN decode core；`myvllm/preflight.py` 在启动时验证。`num_speculative_tokens` 控制每轮 draft 数；`main.py` 的 `--mtp` / `--spec-tokens` 接入 CLI（CLI 默认 draft 2 个，`Config` 默认 3 个）。可选 `mtp_draft_vocab` 只缩小 draft lm_head 的词表，验证仍用全词表。

每条序列在 `HybridStatePool` 中持有 1+k 个状态槽：逐位置 GDN kernel 为验证中的每个 token 写独立状态；接受后移动槽索引而不复制状态。只对已接受 token 更新 KV 前缀哈希并发布快照，draft 不进入缓存身份。纯验证批可由 `myvllm/engine/spec_graph.py` 捕获 CUDA graph；混合批走常规路径。验证支持温度、top-p / top-k / min-p 和 presence penalty。逐位置 kernel 与逐 token kernel 可以逐位对拍，但整条输出因验证走 paged prefill 只保证近似平局，不承诺与非投机逐 token 相同。调用链见 `myvllm/engine/speculative.py`、`myvllm/engine/model_runner.py`、`myvllm/models/qwen3_5_mtp.py`；本组架构图尚未画 MTP 分支。

## 修改图

`.excalidraw` 是唯一事实源。改完图重跑 `python docs/export_svg.py` 重新生成 SVG（可加图编号只渲染部分图，如 `python docs/export_svg.py 05 13`）；需要 PNG 时加 `--png`（经 rsvg-convert，字体取 Noto Sans CJK SC）。SVG 与 PNG 都是派生物，删掉后重跑脚本即可重建。

- **文字**：在 `.excalidraw` 里改（或直接编辑元素 JSON）后重跑导出脚本。SVG 里每个 `<text>` 对应文本元素的一行，文档顺序一致。
- **记号**：先改 `symbols.py`，再用它生成页脚替换图中「符号 ↔ 代码」行，跑 `python docs/symbols.py --check`，最后重跑导出脚本。
- **公式**：GDN recurrence、FP8 Linear、paged KV、split-K 与 ARC 条件等公式用 LaTeX 排版后经 `latex + dvisvgm` 转成 SVG 路径，嵌在 `.excalidraw` 的 `files` 里，不依赖外部资源。源码在每个公式元素的 `customData.latex`。改公式要重新渲染并替换图片，Excalidraw 里不能直接编辑。
