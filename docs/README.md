# nano-vllm-opt 架构图

11 张图画的是 Qwen3.5-4B 在本仓库里的计算图、张量形状、状态机和时间顺序。每张图有三份：`.excalidraw` 可编辑，SVG 可缩放，PNG 为 1× 位图。

![系统总览](figures/01-system-overview.svg)

| 图 | 内容 | 文件 |
| --- | --- | --- |
| 01 | 系统总览：调度、前向、GDN state 与 paged KV 的位置，每请求状态随长度的增长，三条主线 | [编辑](01-system-overview.excalidraw) · [SVG](figures/01-system-overview.svg) · [PNG](figures/01-system-overview.png) |
| 02 | 请求生命周期：连续批处理、step n 的 packed metadata 与 `prefill_groups`、一个 engine step 的固定顺序 | [编辑](02-request-lifecycle.excalidraw) · [SVG](figures/02-request-lifecycle.svg) · [PNG](figures/02-request-lifecycle.png) |
| 03 | 混合前缀：KV 命中深度退到 GDN checkpoint、两层 checkpoint、命中后的准入 | [编辑](03-hybrid-kv-gdn-state.excalidraw) · [SVG](figures/03-hybrid-kv-gdn-state.svg) · [PNG](figures/03-hybrid-kv-gdn-state.png) |
| 04 | 抢占恢复：hybrid swap 状态机、资源归属、host 页池与 copy stream 路径 | [编辑](04-preemption-swap-state-machine.excalidraw) · [SVG](figures/04-preemption-swap-state-machine.svg) · [PNG](figures/04-preemption-swap-state-machine.png) |
| 05 | GDN 层：张量形状、delta rule、prefill / decode 执行路径、CUDA core 的 CTA 映射、W8A8 Linear | [编辑](05-core-algorithms-and-tensor-shapes.excalidraw) · [SVG](figures/05-core-algorithms-and-tensor-shapes.svg) · [PNG](figures/05-core-algorithms-and-tensor-shapes.png) |
| 06 | Gated GQA：FP8 paged KV 布局与字节数、按 group 的读取语义、decode CTA 映射与 split-K | [编辑](06-gated-attention-and-paged-kv.excalidraw) · [SVG](figures/06-gated-attention-and-paged-kv.svg) · [PNG](figures/06-gated-attention-and-paged-kv.png) |
| 07 | ARC 前缀缓存（可选策略，默认 LRU）：分区、ghost 反馈、块的分配与释放 | [编辑](07-arc-prefix-cache.excalidraw) · [SVG](figures/07-arc-prefix-cache.svg) · [PNG](figures/07-arc-prefix-cache.png) |
| 08 | GDN decode：原地 state 更新、GatedNorm epilogue、conv update kernel | [编辑](08-gdn-decode-operator-fusion.excalidraw) · [SVG](figures/08-gdn-decode-operator-fusion.svg) · [PNG](figures/08-gdn-decode-operator-fusion.png) |
| 09 | GDN checkpoint 生命周期：GPU 层、host 层状态机、stream 顺序 | [编辑](09-gdn-checkpoint-lifecycle.excalidraw) · [SVG](figures/09-gdn-checkpoint-lifecycle.svg) · [PNG](figures/09-gdn-checkpoint-lifecycle.png) |
| 10 | W8A8 producer 融合：5 个融合点、量化协议、backend preset、量化产物决定的边界 | [编辑](10-w8a8-producer-fusion.excalidraw) · [SVG](figures/10-w8a8-producer-fusion.svg) · [PNG](figures/10-w8a8-producer-fusion.png) |
| 11 | 三条主线：问题 → 机制 → 实测 | [编辑](11-three-mainlines-evidence.excalidraw) · [SVG](figures/11-three-mainlines-evidence.svg) · [PNG](figures/11-three-mainlines-evidence.png) |

阅读顺序：01 → 02 → 量化与 decode（10 → 05 → 08 → 06）→ 前缀复用（03 → 07 → 09）→ 抢占恢复（04）→ 11。

## 读图约定

- 颜色：蓝色是 token 和控制流，紫色是计算和 GDN state，青色是 KV，橙色是传输或量化 scale。
- 箭头：实线表示数据依赖或状态迁移，虚线表示条件、恢复或反馈；不带箭头的灰色虚线表示局部展开。
- 矩阵方格只示意布局，格数不代表元素数；图中的 block_table、slot 等是自洽的示例值。
- 图里的 checkpoint 就是 README 里的「状态快照」。图用代码里的叫法，便于对照 `GDNCheckpointManager`、`HostCheckpointIndex` 等类名。
- 只有三处带实测数字：图 01 底部、图 06 B 栏的 KV 容量、图 11。它们都取自 README「性能」与 [benchmark-details.md](benchmark-details.md)（2026-09-27 `readme-full` 批次），只对其中写明的硬件、版本和 workload 成立。其余图不含性能数字。
- 公式只用来说明算法和布局。舍入、非有限值、mask 和各 backend 的具体行为以代码和测试为准。

## 维度与记号

图里的维度和公式量都用下表的缩写；函数、kernel、类、Config 字段、存储张量等没有缩写的对象照写代码全名，一个缩写只对应一个代码名。下表和每张图底部的「符号 ↔ 代码」行都由 [`figures/symbols.py`](figures/symbols.py) 生成：直接运行输出本表，加图编号输出该图的页脚，加 `--check` 检查图里用到的缩写是否都在表里。改记号只改这个脚本，不为了文档去改代码里的名字。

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

容易混淆的几处：`S_t` 是 GDN recurrent state，`S_blk` 是 KV 页长。代码里 GDN 的衰减门和 attention 的输出门都叫 `gate`，图里分别写成 `g` 和 `gate_out`。MLP 里 `SiLU(gate)·up` 的 gate / up 是 `gate_up_proj` 输出的前后两半，与前两者无关。ARC 的记号沿用论文写法，对应 `ArcFreeBlockQueue`（KV）和 `ARCPolicy`（GDN checkpoint）里的同名私有字段。

## 各图补充说明

图中源码路径都相对仓库根目录。以下只写图面放不下、但读图需要的上下文。

### 01 系统总览

- 「3 层 GDN + 1 层 full attention，重复 8 次」是 Qwen3.5-4B 的结构，代码按 text config 的 `layer_types` 排列，不写死这个比例。
- W8A8 INT8 / FP8 下，`input_layernorm` 产出的一份 A8 同时供 GDN 的两个输入投影和 attention 的 q/k/v 投影使用。GEMM 与 producer 的 backend 由 `Config` 固定，运行时不做探测。
- CUDA graph 默认开启（`enforce_eager=None` 解析为 `False`），只用于纯 decode 步；混合模型只回放与 batch 大小完全相同的 bucket。

### 02 请求生命周期

- 分块规则：本步只有第一个 prefill 能被 token 预算截断，后面的 prefill 必须整段放下，否则本步停止准入。
- GDN checkpoint 还会进一步决定每个 prefill 停在哪里（`GDNCheckpointManager.chunk_limit`）。候选点有三类：固定间隔边界（默认 512 token）、prompt 尾部（`(L−1) // S_blk · S_blk`，即重放同一 prompt 时 KV 最多能命中到的位置）、KV 分叉点。默认 `in_kernel` 模式下 FLA 分块算子在前向中途导出这些点，只有找不到合法导出点时才截断调度步；合法点必须同时对齐 KV 块和 FLA 的 64 token 分块网格。
- 间隔边界和 KV 分叉点结束本步 prefill 准入，prompt 尾部不结束：尾部之后最多剩一块，下一步必然收尾，串行化只会让短 prompt 被逐条推进。
- CPU 侧顺序由 `Scheduler.schedule` 决定：先 poll 传输、启动一条 FIFO 换回、按水位提前换出，再排 decode、排 prefill，最后为本步所有 checkpoint 写入点预留 GPU 槽。

### 03 混合前缀与两层 checkpoint

- 命中流程：KV 按链式 block hash 连续匹配，`GDNCheckpointManager.clamp` 把命中深度退到两层里最深的 checkpoint；深度相同时用 GPU 层。
- GPU 层（`HybridStateIndex`）默认 8 槽、LRU（`hybrid_state_gpu_eviction_policy`，ARC 需显式选择），淘汰时跳过被 pin 的槽。host 层（`HostCheckpointIndex`）是 pinned 内存上的 LRU，`hybrid_state_host_bytes=None` 时取 2 GiB。
- 两层用同一格式，由 `hybrid_state_checkpoint_dtype` 决定。Qwen3.5 开启前缀缓存时 auto 解析为 `int8`：recurrent state 每（层，头，v）一个 FP32 scale，conv state 保持 BF16，每份约 13.9 MiB；`fp32` 每份约 49.5 MiB。INT8 下前缀命中与不命中的输出可以不逐 token 一致，需要一致时显式设 `fp32`。
- host 层主要由 GPU 淘汰降级写入：被淘汰的 checkpoint 是语义点（KV 分叉点、prompt 尾部、decode 边界）或被复用过，且 KV 前缀仍驻留，才经 staging 拷到 host。条件不满足的计入 `demote_skipped_*`。只有 GPU 预留因全部槽被 pin 而失败时，才从步末 active state 直写 host，且不收间隔边界。
- 命中 host 时，H2D 在同一步排进前向之前，并顺带回填一个 GPU 槽；先后关系由 CUDA event 表达。staging 用尽时准入循环最多等最老的一趟恢复落地；GDN active slot 持有者（running、分块 prefill 中途、换出未落地、换回中）已满 `max_num_seqs` 时请求推迟到下一步，不退回更浅的命中。

### 04 抢占恢复

- 恢复时，仍驻留在 GPU 上的同内容 KV 块直接复用：一个 chunk 全部命中就跳过 H2D，部分命中时只把连续的 miss 区间搬到 staging 再 scatter。链式 hash 按 generation 缓存，plan、allocate、publish 三处共用。
- host 页与 staging 按块主序排布，转置只发生在 GPU 侧的 gather / scatter。
- 水位（`preemption_watermark`，默认开启）有两条规则。准入与换回为每个活动请求预留再长一块的余量（`_headroom`），这只是准入时刻的检查，不持续保留，所以只减少而不消除「换回后很快又被抢占」；重算模式下也生效。hybrid swap 下每步 decode 前按下一步的确定需求从队尾提前换出（`_proactive_swap_out`，不抢最后一条 running）。
- 反应式抢占保留为兜底：decode 需要新块时，如果在途的换出很快会腾出足够的块，这条序列等一步，不再多抢占一个请求。
- host 容量不足以换出时由 `hybrid_swap_overflow` 决定：默认 `recompute` 退回重算，`reject` 直接抛错。

### 05 GDN 层

- CUDA frontend 与 core 只用于 cached 单 query decode；prefill、chunked prefill 与混批的 conv 由 `gdn_prefill_conv_backend` 决定（默认 `fla`），递归走 FLA chunk kernel。
- W8A8 激活的 per-token scale 和 KV 的 per-token-per-head scale 是两套不同的量化方式。

### 06 Gated GQA 与 paged KV

- fresh prefill 用本轮算出的原精度 K/V，不回读 FP8；只有 decode、prefix hit 与 chunked prefill 才从 FP8 页回读。
- FP8 KV 与 `cuda` / `triton` attention、16 token 页长成套使用，原精度 KV 与 `flash_attn`、256 的倍数页长成套使用，由 `myvllm/preflight.py` 校验。

### 07 ARC 前缀缓存

ARC 是可选策略：`prefix_cache_eviction_policy`（KV）与 `hybrid_state_gpu_eviction_policy`（GDN GPU 层）默认都是 `lru`。

`T1/T2` 是 free pool 里仍带缓存内容的块；`T1_active/T2_active` 记正在使用的块，回池后分别进 T1 或 T2；`B1/B2` 只保存 content hash。前缀命中的块，不管还在 free pool 里还是正被别的请求持有，都记进 `T2_active`，释放回池时才进 `T2`。ghost 命中时 KV 已经没了，需要重算。

`c` 是物理块容量，`p=target_t1` 初始为 0。B1 命中时 p 变大，B2 命中时 p 变小；步长与源码一样用整数除法，在删掉命中的 ghost、做本次替换之前算好，替换用调整后的 p。替换时 `n1=|T1|+|T1_active|`，active 块计入容量但不会被选为 victim。T2 只表示「被复用过」，选 victim 时仍按 last_accessed，不按命中次数。

`myvllm/engine/kv/prefix_cache.py` 是按分配器场景改过的 ARC，与 FAST'03 原版有几处不同：

- 优先分配空白块，但空白块同样走 admission，ghost 命中一样会调整 p 并进入 `T2_active`。
- decode 等场景分配块时还不知道 hash，先记到 `T1_active`，注册 hash 时再补做 ghost 判断。
- 冷 miss 时如果 T1 已满，可以直接淘汰，不留 ghost。
- 同批内的 canonical 合并和 swap 回滚只是拿回块的所有权，保留原分区，不算前缀命中。

行为对照见 `tests/engine/kv_cache/test_prefix_arc.py` 与 `test_prefix_arc_reference.py`。

### 08 GDN decode 算子融合

图 08 把图 05 里 cached decode 这条路单独展开：A 栏是 FLA core 的 state gather / scatter，作对照；B 栏是 W8A8 下的默认接线；C 栏展开 CUDA core 的 CTA 与寄存器分工；E 栏展开 conv update kernel。FLA 和 CUDA 两个分支共用输入投影，投影合并的收益不算在 core 替换上。

- `in_proj_qkvz` 与 `in_proj_ba` 用同一份 A8，输出分别是 `[q|k|v|z]` 和 `[b|a]`。W8A8 下是两个 GEMM；浮点 GDN 投影按 `segmented` 执行。
- `causal_conv_update_packed`（core=cuda）原地改写 qkvz 的前 C 列；`causal_conv_update_qkv`（frontend=cuda 且 core=fla）写出三块连续的 Q/K/V 交给 FLA。两者调用同一个 device helper，结果逐位一致。
- `gdn_decode_core_gated_norm_packed` 按 stride 读 q/k/v，直接更新 `state_slots` 指向的 FP32 recurrent pool，并在 epilogue 里做 per-head RMSNorm 与 `SiLU(z)` gate，输出 BF16。per-token 量化要跨全部 value head 取 amax，而一个 CTA 只负责一个 head，所以仍由独立的 `quant_per_token` / `fp8_quant_per_token` 完成。
- CUDA core 与 FLA 不逐位一致，容差见测试。

接线在 `myvllm/models/qwen3_5.py` 的 `_cuda_decode_core` / `_project_gated_output`，输入约束见 `operators/recurrent/gdn/cuda/kernel.py` 与 `myvllm/preflight.py`。相关测试：`tests/kernels/test_gdn_causal_conv_update_packed.py`、`tests/kernels/test_gdn_decode_core.py`、`tests/quantization/test_gdn_decode_core_cudagraph.py`。kernel 与层级的实测见 [benchmark-details.md](benchmark-details.md)「GDN 解码」。

### 09 GDN checkpoint 生命周期

![GDN checkpoint 生命周期](figures/09-gdn-checkpoint-lifecycle.svg)

GPU 层分两步写入：

1. `reserve`（`Scheduler.schedule` 末尾）：此时只有 preview hash。只读的 `plan_admission` 先选出 victim，确认拿得到槽后由 `apply_admission` 一次提交，记进 pending。同样内容已发布或已有 pending 保存时直接返回 -1，不为重复内容淘汰别的 checkpoint。`in_kernel` 下本步所有写入点按优先级「KV 分叉点 > prompt 尾部 > decode 边界 > 间隔边界」预留，避免间隔点抢走分叉点的槽。
2. `settle`（postprocess，`hash_blocks` 之后）：canonical hash 与 preview 一致才 `publish`，不一致直接报错。

host 层的状态是 FREE → CAPTURING → READY；generation 与 epoch 用来识别过期 handle，遇到直接报错。

恢复写入的目标槽（从 GPU checkpoint 载入、从 host H2D、hybrid swap 换回）都会被整片覆盖，所以分配时不清零，覆盖写入排在 compute stream 之后。A 栏按 ARC 画出 T1 / T2 与 ghost，默认 LRU 下没有这些分区；GPU 淘汰降级与 host 命中回填在 B、C 栏以文字标注。

### 10 W8A8 producer 融合

图 10 对应 `Qwen3_5ForCausalLM.producer_fusion_capability()` 返回的 5 个 producer 键：`rmsnorm_qkv`、`gdn_norm_out_proj`、`o_proj`、`rmsnorm_gate_up`、`silu_mul_down`。另有一个非 producer 键 `gdn_decode_norm_in_core`：decode core 为 `cuda` 时，GDN decode 的 Gated RMSNorm 在 core epilogue 里完成，后接独立的 per-token 量化，与 producer 开关无关；这时 `gdn_norm_out_proj` 只覆盖 prefill（图中②）。

INT8 和 FP8 用同一套接线，只换量化尾段的 policy（qmax 分别是 127 和 448）。带 gate 的 producer（attention gate、GDN gated RMSNorm）只有 CUDA 实现；triton preset 下按 `Config` 走不融合的路径，这是配置决定的，不是运行时回退。GDN 投影量不量化，由 compressed-tensors 产物的 `ignore` 列表决定。

### 11 三条主线的结果

同一指标的条形共用刻度，基线为灰色。抢占恢复一行的主证据是自然内存压力下「重算」对「换出 + 水位」；固定抢占实验的单次恢复停顿只作机制补充。

## 修改图

- **文字**：SVG 里每个 `<text>` 对应 Excalidraw 文本元素的一行，文档顺序一致。只改文字时，两边同步修改同一行，再用 `rsvg-convert figures/NN-*.svg -o figures/NN-*.png` 重出 PNG（字体取 Noto Sans CJK SC）。仓库里没有 Excalidraw → SVG 的导出脚本，增删行或挪动元素时 SVG 要手工同步几何位置。
- **记号**：先改 `figures/symbols.py`，再用它生成页脚替换图中「符号 ↔ 代码」行，最后跑 `python docs/figures/symbols.py --check`。
- **公式**：GDN recurrence、FP8 Linear、paged KV、split-K 与 ARC 条件等公式用 LaTeX 排版后经 `latex + dvisvgm` 转成 SVG 路径，嵌在 `.excalidraw` 的 `files` 里，不依赖外部资源。源码在每个公式元素的 `customData.latex`，早期公式另存于[公式目录](figures/formulas/)。改公式要重新渲染并替换图片，Excalidraw 里不能直接编辑。
