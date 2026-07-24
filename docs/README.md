# nano-vllm-opt 教学架构图

沿 token 流、张量变换和状态反馈阅读。主图采用计算图、张量堆叠、分支汇合、残差旁路、时间轴与状态回环；详细维度集中在图中的数据边和下方符号表。

![系统总览](figures/01-system-overview.svg)

| 图 | 可编辑 Excalidraw | 矢量 SVG | PNG |
| --- | --- | --- | --- |
| 01 · 系统总览、residual block 与三条主线 | [编辑](01-system-overview.excalidraw) | [查看](figures/01-system-overview.svg) | [PNG](figures/01-system-overview.png) |
| 02 · 连续批处理、packed inputs 与一个 engine step 的顺序 | [编辑](02-request-lifecycle.excalidraw) | [查看](figures/02-request-lifecycle.svg) | [PNG](figures/02-request-lifecycle.png) |
| 03 · KV / GDN 共同前缀、两层 checkpoint 与命中准入 | [编辑](03-hybrid-kv-gdn-state.excalidraw) | [查看](figures/03-hybrid-kv-gdn-state.svg) | [PNG](figures/03-hybrid-kv-gdn-state.png) |
| 04 · 抢占回环、资源所有权、host page arena 与传输数据路径 | [编辑](04-preemption-swap-state-machine.excalidraw) | [查看](figures/04-preemption-swap-state-machine.svg) | [PNG](figures/04-preemption-swap-state-machine.png) |
| 05 · GDN recurrence 与 W8A8 Linear | [编辑](05-core-algorithms-and-tensor-shapes.excalidraw) | [查看](figures/05-core-algorithms-and-tensor-shapes.svg) | [PNG](figures/05-core-algorithms-and-tensor-shapes.png) |
| 06 · Gated GQA、paged KV 与 split-K | [编辑](06-gated-attention-and-paged-kv.excalidraw) | [查看](figures/06-gated-attention-and-paged-kv.svg) | [PNG](figures/06-gated-attention-and-paged-kv.png) |
| 07 · ARC 分区、ghost 反馈、active 生命周期与 GDN 复用 | [编辑](07-arc-prefix-cache.excalidraw) | [查看](figures/07-arc-prefix-cache.svg) | [PNG](figures/07-arc-prefix-cache.png) |
| 08 · GDN decode GatedNorm epilogue 与原地 state 更新 | [编辑](08-gdn-decode-operator-fusion.excalidraw) | [查看](figures/08-gdn-decode-operator-fusion.svg) | [PNG](figures/08-gdn-decode-operator-fusion.png) |
| 09 · GDN checkpoint 生命周期：GPU ARC、host 状态机与 stream 顺序 | [编辑](09-gdn-checkpoint-lifecycle.excalidraw) | [查看](figures/09-gdn-checkpoint-lifecycle.svg) | [PNG](figures/09-gdn-checkpoint-lifecycle.png) |
| 10 · W8A8 producer fusion 全景、量化协议与 backend preset | [编辑](10-w8a8-producer-fusion.excalidraw) | [查看](figures/10-w8a8-producer-fusion.svg) | [PNG](figures/10-w8a8-producer-fusion.png) |
| 11 · 三条主线：问题 → 机制 → 证据（README 冻结批次） | [编辑](11-three-mainlines-evidence.excalidraw) | [查看](figures/11-three-mainlines-evidence.svg) | [PNG](figures/11-three-mainlines-evidence.png) |

阅读顺序建议：01 总览 → 02 一步调度 → 主线 ①（10 → 05 → 08 → 06）→ 主线 ②（03 → 07 → 09）→ 主线 ③（04）→ 11 证据汇总。

Excalidraw 中的节点与张量均为原生元素，节点已分组，主要数据边绑定到节点。SVG 可无损缩放；字体使用 Noto Sans CJK / PingFang SC / sans-serif。每张图都附 1× PNG，方便直接放入讲稿。

蓝色跟随 token / 控制流，紫色跟随计算与 GDN state，青色跟随 KV，橙色表示传输或 FP8 缩放。实线箭头表示数据依赖或状态迁移；虚线箭头表示条件、恢复或反馈；无箭头的灰色虚线是局部展开标记。矩阵方格仅示意布局，不代表实际元素数量。

![GDN 计算图](figures/05-core-algorithms-and-tensor-shapes.svg)

## 统一维度

| 符号 | 含义 |
| --- | --- |
| `B` / `T` | 本步序列数 / packed query token 总数；纯单 token decode 时 `T=B` |
| `q_i` / `d` | 第 i 条序列本轮 query 数 / 模型 hidden_size |
| `P` / `S` / `J` | KV 物理块总数 / 每块 token 数 / batch 内最长 block table 的块数 |
| `L_A` / `L_G` | full-attention 层数 / GDN 层数 |
| `R` | 一个 GDN pool 的 slot 容量；不同 pool 的容量分别计算 |
| `H_q` / `H_kv` / `D` | full attention 的 query heads / KV heads / head_dim |
| `H_k` / `H_v` | GDN key heads / value heads |
| `D_k` / `D_v` | GDN key / value head_dim |
| `C` / `w` | GDN conv channels `2H_kD_k+H_vD_v` / 卷积窗口宽度 |
| `M` / `K` / `N` | 当前 Linear 的行数 / 输入宽度 / 输出宽度 |
| `U` | attention 沿 context 划分的 split 数 |

GDN 公式中 `qn/kn` 表示 L2-normalized query/key，`S_decay` 表示衰减后的 recurrent state；`^T` 表示转置。该局部状态符号与 KV block size `S` 分属不同上下文。

## 事实源与边界

图中源码路径相对于仓库根目录。模型结构与 GDN 调用以 `myvllm/models/qwen3_5.py` 为准；KV / GDN 几何以 `myvllm/engine/kv/layout.py` 与 `myvllm/engine/hybrid/state.py` 为准；输入打包以 `myvllm/engine/model_runner.py` 为准；迁移条件以 scheduler、prefix、offload 和 swap 实现为准。

公式用于解释算法和布局，不替代算子的舍入、非有限值、mask 与 backend 契约。W8A8 activation 的 per-token scale 与 KV 的 per-token-per-head scale 是两种不同协议。fresh prefill 仍消费本轮原精度 K/V；GDN CUDA frontend 只覆盖合法的 cached 单 query decode，prefill / 混批的 conv 按 `gdn_prefill_conv_backend`（默认 `fla`）执行，decode core 默认解析为 `cuda`。W8A8 INT8 / FP8 下 `input_layernorm` producer 出的一份 A8 同时喂 GDN 两个输入投影与 attention q/k/v 投影；对应 GEMM 与 producer backend 由 `Config` 固定，图中不画运行时探测。除图 11 外，图中不包含性能实测结论；图 11 的数字全部取自根目录 README「实测结果」冻结批次，只代表其声明的硬件、版本与 workload。总览的 3×GDN + 1×full attention 重复 8 次对应 Qwen3.5-4B 示例；其他模型按实际 text config.layer_types 读取。

## ARC 前缀缓存

![ARC 算法与分配器生命周期](figures/07-arc-prefix-cache.svg)

[PNG 版本](figures/07-arc-prefix-cache.png)。图中 `T1/T2` 是 free cached 块，`T1_active/T2_active` 记录在用块的待兑现归属，`B1/B2` 只保存 content hash。前缀命中（无论块在 free pool 还是仍被其他请求持有）都进入 `T2_active`，释放回池时才进入 `T2`；ghost 命中需要重新计算 KV。

`c` 是物理块容量，`p=target_t1` 初始为 0。B1 命中增大 p，B2 命中减小 p，学习率按源码做整数除法，在删除命中 ghost 和本次替换之前计算；替换使用调整后的 p。替换时 `n1=|T1|+|T1_active|`；active 参与判断但不能被选作 victim。T2 表示复用归属，其 victim 仍按 last_accessed 选择，并非 LFU 计数排序。

此图对应 `myvllm/engine/kv/prefix_cache.py` 的 allocator ARC 适配，不等同于直接实现 FAST'03：空白块优先分配，但与淘汰分配一样做 admission（ghost 命中照常学习并进入 `T2_active`）；decode 等分配时 hash 未知的块先记 `T1_active`，注册身份时补做 ghost 判断；冷 miss 的 T1 满容量分支可直接淘汰而不建 ghost；同批 canonical 合并与 swap 回滚只取回所有权、保留原归属，不伪装成前缀命中。语义对照见 `tests/engine/kv_cache/test_prefix_arc.py` 与 `test_prefix_arc_reference.py`。

## GDN decode 算子融合

![GDN decode 算子与状态数据流](figures/08-gdn-decode-operator-fusion.svg)

[PNG 版本](figures/08-gdn-decode-operator-fusion.png)。图 08 单独展开图 05 的 cached decode 路径：上方对照 FLA core 的 state gather / scatter，中部展示 W8A8 INT8 / FP8 下的生产接线，下方展开带 GatedNorm epilogue 的 CUDA core CTA 与寄存器映射。当前 FLA / CUDA 分支共享输入投影；投影合并不属于 core 替换本身。

- `in_proj_qkvz` / `in_proj_ba` 消费同一份 A8；输出分别为 `[q|k|v|z]` / `[b|a]`。W8A8 下是两个 GEMM，浮点 GDN 投影仍按 `segmented` 执行。
- `causal_conv_update_packed` 原地改写 qkvz 前 C 列；`gdn_decode_core_gated_norm_packed` 按 stride 读取，直接更新 `state_slots` 指定的 FP32 recurrent pool，并在同一 kernel 的 epilogue 中完成 per-head RMSNorm 与 `SiLU(z)` gate。conv 与 core 仍是两个独立 kernel。
- `z` 保持 strided view 并直接交给 core。core 返回 BF16 gated output；W8A8 路径再由 `quant_per_token` / `fp8_quant_per_token` 跨全部 value heads 归约 per-token scale，生成 out_proj 消费的 A8。

接线见 `myvllm/models/qwen3_5.py` 的 `_cuda_decode_core` / `_project_gated_output`，契约见 `operators/recurrent/gdn/cuda/kernel.py` 与 `myvllm/preflight.py`。CUDA core 只用于合法的 cached 单 query decode，prefill / chunked / 混批不进入此路径；图中不声称与 FLA bit-exact，也不包含性能实测数字。相关测试为 `tests/kernels/test_gdn_causal_conv_update_packed.py`、`tests/kernels/test_gdn_decode_core.py` 与 `tests/quantization/test_gdn_decode_core_cudagraph.py`；本次文档改动只验证图文件结构、链接与渲染，未运行这些 GPU 测试。

## 混合前缀：两层 GDN checkpoint

![KV / GDN 共同前缀](figures/03-hybrid-kv-gdn-state.svg)

图 03 用同一条链式 block hash 同时索引 KV 页与 GDN state：KV 连续命中后由 `GDNCheckpointManager.clamp` 夹紧到两层中最深的 checkpoint（同深度优先 GPU）。GPU 层（`HybridStateIndex`）是 pin-aware ARC，默认 8 slots；host 层（`HostCheckpointIndex`）是 pinned LRU，`hybrid_state_host_bytes=None` 解析为 2 GiB。每份 checkpoint 的字节数按 Qwen3.5-4B 几何推算（conv 约 1.5 MiB + recurrent 约 48 MiB），不是实测值。host 命中拿不到 staging 或 active slot 时推迟接纳，不降级成更浅的命中。

![GDN checkpoint 生命周期](figures/09-gdn-checkpoint-lifecycle.svg)

图 09 展开两层目录的状态机：GPU 层 `reserve`（preview hash，先由只读的 `plan_admission` 按调整后的 p 选 victim，取得 slot 后 `apply_admission` 一次提交并占 pending_T1/T2 逻辑容量；hint 已发布或已有 pending save 时直接返回 -1，不为重复内容淘汰无关 checkpoint）→ 前向后 `settle` 校验 canonical hash 再 `publish`；host 层 FREE → CAPTURING → READY，generation / epoch 让 stale handle 显式报错。restore 目标 slot（GPU checkpoint 载入、host H2D、hybrid_swap 换回）整片覆盖，分配时不清零，覆盖写入排在 compute stream 之后。C 栏只示意 compute / copy stream 与 CPU poll 的先后，不代表耗时。KV 与 GDN 共用 `cache_policy.py` 的 ARC 规则，差异见图 07 E 栏。

## 抢占恢复：hybrid swap

图 04 在状态机与所有权时间轴之外补了 host page arena（KV chunk 页与 GDN 字节流共用同一种页）和 copy stream 数据路径；恢复时仍驻留的同内容块直接复用；全命中 chunk 跳过 H2D，部分命中 chunk 只把连续 miss 区间搬到 staging 前部再 scatter，命中块的 host 字节不再搬运。链式 hash 按 generation 缓存，供 plan / allocate / publish 共用。decode 需要新块而在途 swap-out 的独占块足以覆盖时，该序列让位一步，不再抢占下一个受害者。接线见 `myvllm/engine/hybrid/swap.py`、`myvllm/engine/scheduler.py` 与 `myvllm/engine/kv/block_manager.py`。

## W8A8 producer fusion

![W8A8 producer fusion](figures/10-w8a8-producer-fusion.svg)

图 10 对应 `Qwen3_5ForCausalLM.producer_fusion_capability()` 的 5 个 producer 键：`rmsnorm_qkv`、`gdn_norm_out_proj`、`o_proj`、`rmsnorm_gate_up`、`silu_mul_down`。另有非 producer 键 `gdn_decode_norm_in_core`：decode core 为 `cuda` 时 GDN decode 的 Gated RMSNorm 在 core epilogue 内完成，其后恒为独立 per-token 量化，与 producer 开关无关；`gdn_norm_out_proj` 此时只覆盖 prefill（图中②）。INT8 与 FP8 共用接线，只换量化尾段 policy（qmax 127 / 448）。gated producer（attention gate、GDN gated RMSNorm）只有 CUDA 实现；triton preset 下按 `Config` 走未融合路径，不是运行时 fallback。GDN 投影是否量化由 compressed-tensors 产物的 `ignore` 决定。

## 三条主线与证据

![三条主线](figures/11-three-mainlines-evidence.svg)

图 11 把三条主线各写成“问题 → 机制 → 证据”一行，条形在同一指标内共享刻度，baseline 为灰色。数字只来自 README 表格；更换硬件、版本或 workload 时需重新测量，不能外推。

### 公式编辑

图中的数学公式（包括 GDN recurrence、FP8 Linear、paged KV、split-K 与 ARC 条件）均以数学排版转为 SVG 路径，并内嵌在 `.excalidraw` 的 `files` 中，无需外部资源。公式可移动、缩放；早期公式的 LaTeX 源码位于 [公式目录](figures/formulas/)；所有公式元素（含新增与重新排版的）都在 `customData.latex` 中保留源码，统一用 latex + dvisvgm 按周围字号重新排版，修正了原先缩得过小、难以阅读的标注。修改数学内容需重新渲染并替换公式图像；它不是通用编辑器的原生公式编辑入口。张量 shape、代码标识符、节点和箭头仍保持原生可编辑元素。
