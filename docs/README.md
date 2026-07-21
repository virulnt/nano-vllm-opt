# nano-vllm-opt 教学架构图

沿 token 流、张量变换和状态反馈阅读。主图采用计算图、张量堆叠、分支汇合、残差旁路、时间轴与状态回环；详细维度集中在图中的数据边和下方符号表。

![系统总览](figures/01-system-overview.svg)

| 图 | 可编辑 Excalidraw | 矢量 SVG |
| --- | --- | --- |
| 01 · 系统总览与 residual block | [编辑](01-system-overview.excalidraw) | [查看](figures/01-system-overview.svg) |
| 02 · 连续批处理与 packed inputs | [编辑](02-request-lifecycle.excalidraw) | [查看](figures/02-request-lifecycle.svg) |
| 03 · KV / GDN 共同前缀与页寻址 | [编辑](03-hybrid-kv-gdn-state.excalidraw) | [查看](figures/03-hybrid-kv-gdn-state.svg) |
| 04 · 抢占回环与资源所有权时间轴 | [编辑](04-preemption-swap-state-machine.excalidraw) | [查看](figures/04-preemption-swap-state-machine.svg) |
| 05 · GDN recurrence 与 FP8 Linear | [编辑](05-core-algorithms-and-tensor-shapes.excalidraw) | [查看](figures/05-core-algorithms-and-tensor-shapes.svg) |
| 06 · Gated GQA、paged KV 与 split-K | [编辑](06-gated-attention-and-paged-kv.excalidraw) | [查看](figures/06-gated-attention-and-paged-kv.svg) |
| 07 · ARC 分区、ghost 反馈与 active 生命周期 | [编辑](07-arc-prefix-cache.excalidraw) | [查看](figures/07-arc-prefix-cache.svg) |
| 08 · GDN decode GatedNorm epilogue 与原地 state 更新 | [编辑](08-gdn-decode-operator-fusion.excalidraw) | [查看](figures/08-gdn-decode-operator-fusion.svg) |

Excalidraw 中的节点与张量均为原生元素，节点已分组，主要数据边绑定到节点。SVG 可无损缩放；字体使用 Noto Sans CJK / sans-serif。另附 [总览 PNG](figures/01-system-overview.png) 与 [GDN PNG](figures/05-core-algorithms-and-tensor-shapes.png)，方便直接放入讲稿。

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

公式用于解释算法和布局，不替代算子的舍入、非有限值、mask 与 backend 契约。W8A8 activation 的 per-token scale 与 KV 的 per-token-per-head scale 是两种不同协议。fresh prefill 仍消费本轮原精度 K/V；GDN CUDA frontend 只覆盖合法的 cached 单 query decode，prefill / 混批的 conv 按 `gdn_prefill_conv_backend`（默认 `fla`）执行，decode core 默认解析为 `cuda`。W8A8 INT8 / FP8 下 `input_layernorm` producer 出的一份 A8 同时喂 GDN 两个输入投影与 attention q/k/v 投影；对应 GEMM 与 producer backend 由 `Config` 固定，图中不画运行时探测。图中不包含性能实测结论。总览的 3×GDN + 1×full attention 重复 8 次对应 Qwen3.5-4B 示例；其他模型按实际 text config.layer_types 读取。

## ARC 前缀缓存

![ARC 算法与分配器生命周期](figures/07-arc-prefix-cache.svg)

[PNG 版本](figures/07-arc-prefix-cache.png)。图中 `T1/T2` 是 free cached 块，`T1_active/T2_active` 记录在用块的待兑现归属，`B1/B2` 只保存 content hash。命中 free 前缀块后进入 `T2_active`，释放回池时才进入 `T2`；ghost 命中需要重新计算 KV。

`c` 是物理块容量，`p=target_t1` 初始为 0。B1 命中增大 p，B2 命中减小 p，学习率按源码做整数除法，并在删除命中 ghost 前计算。替换时 `n1=|T1|+|T1_active|`；active 参与判断但不能被选作 victim。T2 表示复用归属，其 victim 仍按 last_accessed 选择，并非 LFU 计数排序。

此图对应 `myvllm/engine/kv/prefix_cache.py` 的 allocator ARC 适配，不等同于直接实现 FAST'03：空白块优先分配且不触发 ghost 学习；冷 miss 的 T1 满容量分支可直接淘汰而不建 ghost；同批 canonical 合并保留原归属，不伪装成前缀命中。语义对照见 `tests/engine/kv_cache/test_prefix_arc.py` 与 `test_prefix_arc_reference.py`。

## GDN decode 算子融合

![GDN decode 算子与状态数据流](figures/08-gdn-decode-operator-fusion.svg)

[PNG 版本](figures/08-gdn-decode-operator-fusion.png)。图 08 单独展开图 05 的 cached decode 路径：上方对照 FLA core 的 state gather / scatter，中部展示 W8A8 INT8 / FP8 下的生产接线，下方展开带 GatedNorm epilogue 的 CUDA core CTA 与寄存器映射。当前 FLA / CUDA 分支共享输入投影；投影合并不属于 core 替换本身。

- `in_proj_qkvz` / `in_proj_ba` 消费同一份 A8；输出分别为 `[q|k|v|z]` / `[b|a]`。W8A8 下是两个 GEMM，浮点 GDN 投影仍按 `segmented` 执行。
- `causal_conv_update_packed` 原地改写 qkvz 前 C 列；`gdn_decode_core_gated_norm_packed` 按 stride 读取，直接更新 `state_slots` 指定的 FP32 recurrent pool，并在同一 kernel 的 epilogue 中完成 per-head RMSNorm 与 `SiLU(z)` gate。conv 与 core 仍是两个独立 kernel。
- `z` 保持 strided view 并直接交给 core。core 返回 BF16 gated output；W8A8 路径再由 `quant_per_token` / `fp8_quant_per_token` 跨全部 value heads 归约 per-token scale，生成 out_proj 消费的 A8。

接线见 `myvllm/models/qwen3_5.py` 的 `_cuda_decode_core` / `_project_gated_output`，契约见 `operators/recurrent/gdn/cuda/kernel.py` 与 `myvllm/preflight.py`。CUDA core 只用于合法的 cached 单 query decode，prefill / chunked / 混批不进入此路径；图中不声称与 FLA bit-exact，也不包含性能实测数字。相关测试为 `tests/kernels/test_gdn_causal_conv_update_packed.py`、`tests/kernels/test_gdn_decode_core.py` 与 `tests/quantization/test_gdn_decode_core_cudagraph.py`；本次文档改动只验证图文件结构、链接与渲染，未运行这些 GPU 测试。

### 公式编辑

图中的数学公式（包括 GDN recurrence、FP8 Linear、paged KV、split-K 与 ARC 条件）均以数学排版转为 SVG 路径，并内嵌在 `.excalidraw` 的 `files` 中，无需外部资源。公式可移动、缩放；其 LaTeX 源码位于 [公式目录](figures/formulas/)，元素的 `customData.latex` 也保留同一源码。修改数学内容需重新渲染并替换公式图像；它不是通用编辑器的原生公式编辑入口。张量 shape、代码标识符、节点和箭头仍保持原生可编辑元素。
