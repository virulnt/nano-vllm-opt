# nano-vllm-opt 架构图

这组图按 token 怎么流动、张量怎么变形、状态怎么保存和恢复来组织。图里画的是计算图、张量形状、分支与残差、时间轴和状态机；具体维度写在数据边上，缩写统一见下面的记号表。

![系统总览](figures/01-system-overview.svg)

| 图 | 可编辑 Excalidraw | 矢量 SVG | PNG |
| --- | --- | --- | --- |
| 01 · 系统总览、每请求状态随长度增长、Qwen3.5-4B 维度与三条主线 | [编辑](01-system-overview.excalidraw) | [查看](figures/01-system-overview.svg) | [PNG](figures/01-system-overview.png) |
| 02 · 连续批处理（decode 优先 / 首个 prefill 分块）、step n 的完整 packed metadata 与 prefill_groups、一个 engine step 的顺序 | [编辑](02-request-lifecycle.excalidraw) | [查看](figures/02-request-lifecycle.svg) | [PNG](figures/02-request-lifecycle.png) |
| 03 · KV / GDN 共同前缀、两层 checkpoint 与命中后的接纳 | [编辑](03-hybrid-kv-gdn-state.excalidraw) | [查看](figures/03-hybrid-kv-gdn-state.svg) | [PNG](figures/03-hybrid-kv-gdn-state.png) |
| 04 · 抢占与恢复、资源归属、host page arena 与传输路径 | [编辑](04-preemption-swap-state-machine.excalidraw) | [查看](figures/04-preemption-swap-state-machine.svg) | [PNG](figures/04-preemption-swap-state-machine.png) |
| 05 · GDN 前向张量形状、delta rule、prefill/decode 执行路径、CUDA core CTA 映射与 W8A8 Linear | [编辑](05-core-algorithms-and-tensor-shapes.excalidraw) | [查看](figures/05-core-algorithms-and-tensor-shapes.svg) | [PNG](figures/05-core-algorithms-and-tensor-shapes.png) |
| 06 · Gated GQA、FP8 paged KV 布局与字节数、按 group 的读取方式、decode CTA 映射与 split-K 路由 | [编辑](06-gated-attention-and-paged-kv.excalidraw) | [查看](figures/06-gated-attention-and-paged-kv.svg) | [PNG](figures/06-gated-attention-and-paged-kv.png) |
| 07 · ARC 分区、ghost 反馈、active 块的生命周期与 GDN 复用 | [编辑](07-arc-prefix-cache.excalidraw) | [查看](figures/07-arc-prefix-cache.svg) | [PNG](figures/07-arc-prefix-cache.png) |
| 08 · GDN decode GatedNorm epilogue、原地 state 更新与 conv update kernel | [编辑](08-gdn-decode-operator-fusion.excalidraw) | [查看](figures/08-gdn-decode-operator-fusion.svg) | [PNG](figures/08-gdn-decode-operator-fusion.png) |
| 09 · GDN checkpoint 生命周期：GPU ARC、host 状态机与 stream 顺序 | [编辑](09-gdn-checkpoint-lifecycle.excalidraw) | [查看](figures/09-gdn-checkpoint-lifecycle.svg) | [PNG](figures/09-gdn-checkpoint-lifecycle.png) |
| 10 · W8A8 producer fusion 全景、量化协议与 backend preset | [编辑](10-w8a8-producer-fusion.excalidraw) | [查看](figures/10-w8a8-producer-fusion.svg) | [PNG](figures/10-w8a8-producer-fusion.png) |
| 11 · 三条主线：问题 → 机制 → 证据 | [编辑](11-three-mainlines-evidence.excalidraw) | [查看](figures/11-three-mainlines-evidence.svg) | [PNG](figures/11-three-mainlines-evidence.png) |

建议的阅读顺序：01 总览 → 02 一步调度 → 量化与 decode（10 → 05 → 08 → 06）→ 前缀复用（03 → 07 → 09）→ 抢占恢复（04）→ 11 结果汇总。

Excalidraw 里的节点和张量都是原生元素，节点已经分好组，主要的数据边绑在节点上。SVG 可以任意缩放，字体按 Noto Sans CJK / PingFang SC / sans-serif 的顺序取。每张图另附一份 1× PNG，可以直接贴进讲稿。

颜色：蓝色是 token 和控制流，紫色是计算和 GDN state，青色是 KV，橙色是传输或 FP8 缩放。实线箭头表示数据依赖或状态迁移，虚线箭头表示条件、恢复或反馈，不带箭头的灰色虚线表示局部展开。矩阵方格只示意布局，格数不代表真实元素数。

![GDN 计算图](figures/05-core-algorithms-and-tensor-shapes.svg)

## 维度与记号

图里的维度和公式量一律用下表的缩写；函数、kernel、类、Config 字段、存储张量这类没有缩写的，照写代码里的全名。一个缩写只对应一个代码名。下表和每张图底部的「符号 ↔ 代码」一行都由 [`figures/symbols.py`](figures/symbols.py) 生成：直接运行输出本表，加图编号输出该图的页脚，加 `--check` 检查图里用到的缩写是否都在表里。要改记号只改这个脚本，不为了文档去改代码里的名字。

| 简写 | 含义 | 代码名 | Qwen3.5-4B |
| --- | --- | --- | --- |
| `B` | 本步序列数 | `len(seqs)` | — |
| `T` | packed query token 总数；纯单 token decode 时 T=B | `cu_seqlens_q[-1]` | — |
| `q_i` | 第 i 条序列本轮 query 数 | `seq.num_scheduled_tokens` | — |
| `d` | hidden size | `hidden_size` | 2560 |
| `I` | MLP 中间维度 | `intermediate_size` | 9216 |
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
| `τ*` | 退到最深可用 GDN checkpoint 后的可恢复边界 | `GDNCheckpointManager.clamp 的返回值` | — |
| `T1 / T2` | ARC 驻留分区（recent / reused） | `_t1 / _t2` | — |
| `B1 / B2` | ARC ghost（只存 hash） | `_b1 / _b2` | — |
| `T1_active / T2_active` | 在用块回池后要进入的分区 | `_t1_active / _t2_active` | — |
| `pending_T1 / T2` | GDN checkpoint 已预留未发布的归属 | `_pending_t1 / _pending_t2` | — |
| `p` | ARC 的 T1 目标大小 | `target_t1` | — |
| `c` | ARC 容量 | `ARC 容量（capacity）` | — |

容易搞混的几处：`S_t` 是 GDN recurrent state，`S_blk` 是 KV 页长。代码里 GDN 的衰减门和 attention 的输出门都叫 `gate`，文档里分别写成 `g` 和 `gate_out`。MLP 里 `SiLU(gate)·up` 的 gate / up 是 `gate_up_proj` 输出的前后两半，跟前面两个都没关系。ARC 的记号沿用论文写法，对应 `ArcFreeBlockQueue`（KV）和 `ARCPolicy`（GDN checkpoint）里的同名私有字段。

## 以代码为准

图中的源码路径都相对于仓库根目录。几处主要的对照：模型结构和 GDN 调用看 `myvllm/models/qwen3_5.py`；KV / GDN 的几何看 `myvllm/engine/kv/layout.py` 和 `myvllm/engine/hybrid/state.py`；输入怎么打包看 `myvllm/engine/model_runner.py`；状态迁移的条件看 scheduler、prefix、offload 和 swap 的实现。

公式只用来解释算法和布局，舍入、非有限值、mask 和各 backend 的具体行为以代码和测试为准。几个容易误读的点：

- W8A8 激活的 per-token scale 和 KV 的 per-token-per-head scale 是两套不同的量化方式。
- fresh prefill 用的是本轮算出的原精度 K/V，不回读 FP8。
- GDN 的 CUDA frontend 只用于 cached 单 query decode；prefill 和混批的 conv 由 `gdn_prefill_conv_backend` 决定（默认 `fla`），decode core 默认是 `cuda`。
- W8A8 INT8 / FP8 下，`input_layernorm` producer 产出的一份 A8 同时供 GDN 的两个输入投影和 attention 的 q/k/v 投影使用。GEMM 和 producer 用哪个 backend 由 `Config` 固定，运行时不做探测，所以图里也没有画。
- 总览里「3 层 GDN + 1 层 full attention，重复 8 次」是 Qwen3.5-4B 的结构；换别的模型时按它 text config 里的 `layer_types` 来。

除了图 01 底部、图 06 B 栏的 KV 容量和图 11，其他图都不含实测数字。这三处的数字取自根目录 README §1–§4 的表格，只对 README 写明的硬件、版本和 workload 成立。

## ARC 前缀缓存

![ARC 算法与分配器生命周期](figures/07-arc-prefix-cache.svg)

[PNG 版本](figures/07-arc-prefix-cache.png)。`T1/T2` 是 free pool 里还带着缓存内容的块；`T1_active/T2_active` 记的是正在使用的块，回池后分别进 T1 或 T2；`B1/B2` 只保存 content hash。前缀命中的块，不管还在 free pool 里还是正被别的请求持有，都记进 `T2_active`，释放回池时才进 `T2`。ghost 命中时 KV 已经没了，需要重算。

`c` 是物理块容量，`p=target_t1` 初始为 0。B1 命中时 p 变大，B2 命中时 p 变小；步长和源码一样用整数除法，而且在删掉命中的 ghost、做本次替换之前算好，替换时用的是调整后的 p。替换时 `n1=|T1|+|T1_active|`，active 块算进容量，但不会被选中淘汰。T2 只表示「被复用过」，挑 victim 时仍然按 last_accessed，不是按命中次数。

这张图对应 `myvllm/engine/kv/prefix_cache.py`，是按 allocator 场景改过的 ARC，和 FAST'03 原版有几处不同：

- 优先分配空白块，但空白块也照样走 admission，ghost 命中一样会调整 p 并进入 `T2_active`。
- decode 等场景分配块时还不知道 hash，先记到 `T1_active`，等注册 hash 时再补做 ghost 判断。
- 冷 miss 时如果 T1 已满，可以直接淘汰，不留 ghost。
- 同批内的 canonical 合并和 swap 回滚只是把块的所有权拿回来，保留原来的分区，不算作前缀命中。

行为对照见 `tests/engine/kv_cache/test_prefix_arc.py` 和 `test_prefix_arc_reference.py`。

## GDN decode 算子融合

![GDN decode 算子与状态数据流](figures/08-gdn-decode-operator-fusion.svg)

[PNG 版本](figures/08-gdn-decode-operator-fusion.png)。图 08 把图 05 里 cached decode 这条路单独展开：上面是 FLA core 的 state gather / scatter，作对照用；中间是 W8A8 INT8 / FP8 下实际的接线；下面展开带 GatedNorm epilogue 的 CUDA core，画出 CTA 和寄存器怎么分工。FLA 和 CUDA 两个分支共用输入投影，投影合并带来的收益不算在 core 替换上。

- `in_proj_qkvz` 和 `in_proj_ba` 用同一份 A8，输出分别是 `[q|k|v|z]` 和 `[b|a]`。W8A8 下这是两个 GEMM；浮点 GDN 投影仍按 `segmented` 执行。
- E 栏展开 `operators/recurrent/gdn/cuda/causal_conv_update_qkv.cu`：一个线程负责一个 (序列, channel)，`grid=(⌈C/128⌉, B)`；一次 8 字节读进 4 个 BF16 历史值，FP32 FMA 之后先舍回 BF16 再做 SiLU，窗口左移后写回同一行。两个入口调用同一个 device helper，结果逐位一致：`causal_conv_update_packed`（core=cuda）原地写回；`causal_conv_update_qkv`（frontend=cuda 且 core=fla）写出三块连续的 Q/K/V 交给 FLA。
- `causal_conv_update_packed` 原地改写 qkvz 的前 C 列；`gdn_decode_core_gated_norm_packed` 按 stride 读取，直接更新 `state_slots` 指向的 FP32 recurrent pool，并在同一个 kernel 的 epilogue 里做完 per-head RMSNorm 和 `SiLU(z)` gate。conv 和 core 仍是两个独立的 kernel。
- `z` 保持 strided view，直接交给 core。core 输出 BF16 的 gated output；W8A8 路径再由 `quant_per_token` / `fp8_quant_per_token` 在全部 value heads 上求 per-token scale，得到 out_proj 要用的 A8。

接线在 `myvllm/models/qwen3_5.py` 的 `_cuda_decode_core` / `_project_gated_output`，输入要求见 `operators/recurrent/gdn/cuda/kernel.py` 和 `myvllm/preflight.py`。CUDA core 只用于 cached 单 query decode，prefill、chunked prefill 和混批都不走这条路。图里没有声称它和 FLA 逐位一致，也没有性能数字。相关测试是 `tests/kernels/test_gdn_causal_conv_update_packed.py`、`tests/kernels/test_gdn_decode_core.py` 和 `tests/quantization/test_gdn_decode_core_cudagraph.py`；这份文档本身只核对过图文件的结构、链接和渲染，没有跑这些 GPU 测试。

## 混合前缀：两层 GDN checkpoint

![KV / GDN 共同前缀](figures/03-hybrid-kv-gdn-state.svg)

图 03 里，KV 页和 GDN state 用同一条链式 block hash 来索引。KV 连续命中之后，`GDNCheckpointManager.clamp` 会把命中深度退到两层里最深的那份 checkpoint；深度相同时优先用 GPU 层。GPU 层（`HybridStateIndex`）是会跳过被 pin 的 slot 的 ARC，默认 8 个 slot；host 层（`HostCheckpointIndex`）是 pinned 内存上的 LRU，`hybrid_state_host_bytes=None` 时取 2 GiB。每份 checkpoint 的大小是按 Qwen3.5-4B 的结构算出来的（conv 约 1.5 MiB，recurrent 约 48 MiB），不是实测。命中 host 但拿不到 staging 或 active slot 时，请求会推迟到下一步，不会退回更浅的命中。

checkpoint 只能存在 prefill 停下的位置，所以 `chunk_limit` 决定了能存哪些。它先按本步 token 预算切 prefill，再把末端往回对齐到检查点间隔（默认 512 token），一步可以跨过好几个间隔，只在末端存一份；收尾那一步先停在 prompt 尾部的间隔边界，方便多轮对话续写时复用；碰到 KV 分叉点也会停下。host 层只收其中三类边界：KV 分叉点、prompt 尾部，以及 decode 阶段的边界；prefill 中途的边界只留在 GPU（`host_admits`，没收的记在 `skipped_not_admitted`）。

![GDN checkpoint 生命周期](figures/09-gdn-checkpoint-lifecycle.svg)

图 09 展开两层目录各自的状态机。

GPU 层分两步：

1. `reserve`：这时只有 preview hash。先用只读的 `plan_admission` 按调整后的 p 选出 victim，确认拿得到 slot 后再由 `apply_admission` 一次提交，并记进 pending_T1/T2。如果同样内容已经发布过，或者已有一次 pending 的保存，就直接返回 -1，不会为了重复内容去淘汰别的 checkpoint。
2. 前向结束后 `settle`：核对 canonical hash，一致才 `publish`。

host 层的状态是 FREE → CAPTURING → READY；generation 和 epoch 用来识别过期的 handle，遇到就直接报错。

恢复时写入的目标 slot（从 GPU checkpoint 载入、从 host H2D、hybrid_swap 换回）都会被整片覆盖，所以分配时不清零，覆盖写入排在 compute stream 之后。C 栏只画了 compute stream、copy stream 和 CPU 轮询的先后顺序，不代表耗时。KV 和 GDN 共用 `cache_policy.py` 里的 ARC 规则，两者的差别见图 07 的 E 栏。

## 抢占恢复：hybrid swap

图 04 除了状态机和资源归属的时间轴，还画了 host page arena（KV 分块和 GDN 字节流用同一种页）和 copy stream 上的数据路径。恢复时，仍驻留在 GPU 上的同内容块直接复用；一个 chunk 全部命中就跳过 H2D，部分命中时只把连续的 miss 区间搬到 staging 前部再 scatter，命中块的 host 数据不再搬。链式 hash 按 generation 缓存，plan、allocate、publish 三处共用。decode 需要新块时，如果正在进行的 swap-out 马上会腾出足够多的块，这条序列就让一步，不再多抢占一个请求。接线见 `myvllm/engine/hybrid/swap.py`、`myvllm/engine/scheduler.py` 和 `myvllm/engine/kv/block_manager.py`。

## W8A8 producer fusion

![W8A8 producer fusion](figures/10-w8a8-producer-fusion.svg)

图 10 对应 `Qwen3_5ForCausalLM.producer_fusion_capability()` 返回的 5 个 producer 键：`rmsnorm_qkv`、`gdn_norm_out_proj`、`o_proj`、`rmsnorm_gate_up`、`silu_mul_down`。另外还有一个不属于 producer 的键 `gdn_decode_norm_in_core`：decode core 为 `cuda` 时，GDN decode 的 Gated RMSNorm 在 core 的 epilogue 里做，后面总是接一个独立的 per-token 量化，和 producer 开关无关；这时 `gdn_norm_out_proj` 只管 prefill（图中②）。

INT8 和 FP8 用同一套接线，只是量化尾段的 policy 不同（qmax 分别是 127 和 448）。带 gate 的 producer（attention gate、GDN gated RMSNorm）只有 CUDA 实现；triton preset 下按 `Config` 走不融合的路径，这是配置决定的，不是运行时 fallback。GDN 投影量不量化，看 compressed-tensors 产物里的 `ignore` 列表。

## 三条主线的结果

![三条主线](figures/11-three-mainlines-evidence.svg)

图 11 把三条主线各写成一行「问题 → 机制 → 证据」。同一个指标的条形共用刻度，baseline 用灰色。数字来源和适用范围见上面「以代码为准」一节的最后一段。

### 修改公式

图里的数学公式（GDN recurrence、FP8 Linear、paged KV、split-K 和 ARC 的条件）都用 LaTeX 排版后转成 SVG 路径，嵌在 `.excalidraw` 的 `files` 里，不依赖外部资源，可以移动和缩放。早期公式的 LaTeX 源码在[公式目录](figures/formulas/)；每个公式元素的 `customData.latex` 里也都存着源码，统一用 latex + dvisvgm 按周围文字的字号排版。要改公式内容，得重新渲染再替换图片，Excalidraw 里不能直接编辑。张量形状、代码标识符、节点和箭头都是普通元素，可以直接改。
