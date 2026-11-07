# Qwen3.5-9B 单卡推理实现

Qwen3.5-9B 有 8 层 Attention 和 24 层 GDN。KV 随序列增长，当前 BF16 serving 中，每个请求槽的 GDN 状态固定占 25.5 MiB。

![Qwen3.5-9B 的调度、混合 decoder 和状态池](diagrams/qwen35-system-overview.svg)

## FP8 GEMM 与量化

Decode 的输入行数少，沿 K 拆分可增加并行度，但需要额外归约。分派器按矩阵形状选择 tile 和 split-K。SM120 用 TMA 搬下一块数据，同时用 Tensor Core 计算当前块。

W8A8 producer-fused 路径中，RMSNorm 和 SiLU 门控直接输出 FP8 激活。MLP 的 [CuTe SiLU producer](../operators/quant/swiglu.py) 在 FP32 中计算 SiLU(gate) * up，舍回模型 dtype 后按 token 量化，payload 和 scale 直接送入 down projection；权重按输出通道缩放。

![SM120 FP8 GEMM 的 TMA 与 MMA 流水](diagrams/fp8-gemm-pipeline.svg)

[形状分派](../operators/gemm/fp8/dispatch.py) · [SM120 kernel](../operators/gemm/fp8/sm120.py)

## GDN 解码与 MTP 验证

单 token GDN decode 固定走 CuTe：先按 slot 更新四步卷积 history，再由递归 kernel 按 value head 和 V 方向的 tile 分工，以 FP32 更新状态并舍回 BF16 活动槽。递归核写出 BF16 读出。W8A8 输出投影启用 producer 融合且 batch 不超过 4 时，[输出量化核](../operators/quant/activation_fp8.py) 在一个 CTA 内完成一个 token 的 gated RMSNorm 和 FP8 量化：每个 warp 处理一个 head，32 个 head 共享一个 scale。其余普通 decode 保留独立 gated RMSNorm。GDN prefill 的递归仍由 FlashInfer 执行，其 FP32 工作区与状态池之间的转置由自研 kernel 完成。

MTP 配置为最多提议 4 个候选。首遍仍为所有行写 MTP KV；首候选的 draft head 和后续递推只处理还有候选额度的请求，并给下轮 correction/bonus 留一个输出位置。纯 decode 的 Target Graph 按实际验证宽度和 batch size 捕获。混合宽度按宽度分组回放，不补虚假 token；各组 hidden 按原请求顺序写回，Target head 和 MTP 首遍仍使用完整批次。包含 prefill 的批次仍走 eager。增加宽度桶会增加捕获时间和常驻资源，分组也会改变算子形状，不能据此推断吞吐或跨形状的 greedy token 一致性。

RTX 5090 的通用 CuTe GDN verify 随 batch 大小选择 `v_tile`，B=16、T=5 满宽批使用专用 Verify5。不同拼批可以采用不同的浮点归约顺序，不要求生成结果跨批次逐 token 一致。

在 RTX 5090 的 B=1、T=5 专用路径上，CuTe 实现在 5 个位置融合因果卷积与递归更新，并执行门控 RMSNorm，逐位置保存状态。若候选只接受一部分，引擎取该边界的卷积和递归状态继续生成。

![单 token GDN 解码的状态池读写与输出量化](diagrams/gdn-decode-fusion.svg)

[卷积更新](../operators/gdn/conv.py) · [decode / verify 分派](../operators/gdn/dispatch.py) · [FlashInfer prefill 与检查点导出](../operators/gdn/flashinfer.py) · [decode / 通用 verify](../operators/gdn/decode.py) · [Verify5 递归与卷积收尾](../operators/gdn/verify5.py) · [Gated RMSNorm](../operators/gdn/gated_norm.py) · [prefill 门控与状态转置](../operators/gdn/prefill.py) · [MTP 状态提交](../myvllm/engine/model_runner.py)

## 混合前缀缓存

Prefill 在块边界保存 GDN 快照。KV 留在 GPU，被淘汰的快照可异步转存 CPU。新请求沿命中的 KV 块向前查找，从最近一个仍有 GDN 快照的边界继续计算。

CPU 命中时，scheduler 先检查剩余 prefill 能否入批，再领取 KV 引用并发起 GDN 恢复。不做跨批预取；已入批的恢复仍由 compute stream 等待完成事件。

MTP 层和主模型共用页表。MTP 每页最后一行还依赖下一 token，因此开启 MTP 时，块的链式身份包含块内容及一个后继 token；命中查找、重复页合并、GDN 身份和 swap 换回使用同一规则。后继分叉时不能共享这一页。步末尚待采样的后继不用于预留 GDN 快照；KV 在后继确定后发布。

![GDN 快照的 GPU 淘汰、CPU 转存和命中恢复](diagrams/hybrid-prefix-checkpoints.svg)

[前缀匹配](../myvllm/engine/hybrid/prefix.py) · [异步传输](../myvllm/engine/hybrid/prefix_offload.py)

## 请求抢占与恢复

抢占时，D2H stream 将同一 token 边界的 KV 和 GDN 状态换出到 CPU。换回使用独立 H2D stream，复用仍在 GPU 的 KV 块，只传缺失的块和请求的 GDN 状态。两个方向各有一套 staging，可以独立提交；实际传输重叠程度取决于设备和负载。

![抢占时 KV 和 GDN 的换出、换回与事件顺序](diagrams/hybrid-swap-recovery.svg)

**源页何时释放。** 每个方向的 staging 只容纳一个 KV chunk，逐块搬运并复用。整份 KV/GDN 的 D2H 完成后才释放源块，在途源块持有引用。换回在准入时一并领取历史缺页和恢复后逻辑尾 token 所需页，H2D 只写 checkpoint 覆盖的历史页。

**恢复与新请求如何争用显存。** 水位控制为后续 KV 增长预留空间。仍有 `swapped` 请求排队时暂停接纳新请求。无排队且只剩已领取目标资源的 H2D 在途时，开启水位并关闭前缀缓存可在 KV 页、增长余量和状态槽充足时接纳新请求。恢复启动前失败会回滚目标页，保留 host checkpoint 和 `num_cached_tokens` 供重试。传输已经入队时，manager 等待对应 stream 的完成事件；无法确认停止时隔离资源。

**MTP 如何使用剩余页。** 调度器先满足基础 decode，同时保护未入批 running 请求的基础页需求，再按尾页空间和生成配额截短 draft。开启水位时还要预留全接受时的 bonus 尾页和下一步增长余量。验证提交后释放超出逻辑长度的 draft 尾页。

| 可选策略（默认关闭） | 开启后的行为 |
| --- | --- |
| `mtp_reserve_proposal_pages` | 基础页准入后，为仍有生成额度的请求临时补充提案页。 |
| `mtp_causal_row_attention` | Target verify 和 MTP 首遍按每个 query 的位置确定可见 KV 长度，eager 与 Graph 共用 FlashInfer decode 规划。fresh prefill 仍读原精度 K/V。 |
| `hybrid_swap_wait_for_decode_pages` | 若最老一笔在途 D2H 足以补齐本批基础页，每次组批至多等待一个 checkpoint，再通过原轮询路径归还源块。 |

[调度与水位控制](../myvllm/engine/scheduler.py) · [换出与恢复](../myvllm/engine/hybrid/swap.py) · [64 请求压力档](rtx5090-benchmark-evidence.md#抢占恢复)

<details>
<summary>Swap 显存预算与诊断计数</summary>

显存规划扣除 `2 * (chunk_blocks * kv_block_bytes + gdn_bytes) + index_bytes`。`chunk_blocks` 按整块向下取整并受最大上下文限制。Host 页与 index 行按 checkpoint lease 独占，同一 lease 等 D2H 完成后才允许 H2D。

`run_scheduled_draft_tokens` 统计送入验证的候选数，`swap_decode_page_waits` 统计为基础页等待的次数，`run_admissions_during_restore` 统计恢复期间准入的新请求数。整批性能另看 `last_completion_s` 和受影响请求的生成停顿。

</details>

<details>
<summary>架构图源文件与历史状态格式</summary>

[系统总览](diagrams/qwen35-system-overview.excalidraw) · [FP8 GEMM](diagrams/fp8-gemm-pipeline.excalidraw) · [GDN decode](diagrams/gdn-decode-fusion.excalidraw) · [前缀缓存](diagrams/hybrid-prefix-checkpoints.excalidraw) · [抢占恢复](diagrams/hybrid-swap-recovery.excalidraw)

历史 FP8 递归状态的快照大小和容量测量保存在[测试记录的补充测量](rtx5090-benchmark-evidence.md#补充测量)。

</details>
