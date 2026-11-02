# Qwen3.5-9B 单卡推理实现

Qwen3.5-9B 有 8 层 Attention 和 24 层 GDN。KV 随序列增长，每个请求槽的 BF16 GDN 状态固定占 25.5 MiB。

![Qwen3.5-9B 的调度、混合 decoder 和状态池](diagrams/qwen35-system-overview.svg)

## FP8 GEMM 与量化

Decode 的输入行数少，沿 K 拆分可增加并行度，但需要额外归约。分派器按矩阵形状选择 tile 和 split-K。SM120 用 TMA 搬下一块数据，同时用 Tensor Core 计算当前块。

W8A8 路径中，RMSNorm 和 SiLU 门控直接输出 FP8 激活。激活按 token、权重按输出通道缩放。

![SM120 FP8 GEMM 的 TMA 与 MMA 流水](diagrams/fp8-gemm-pipeline.svg)

[形状分派](../operators/gemm/fp8/dispatch.py) · [SM120 kernel](../operators/gemm/fp8/sm120.py)

## GDN 解码与 MTP 验证

单 token decode 时，每个 CTA 负责一个请求的一个 value head，读取槽内的 BF16 递归状态，以 FP32 更新后写回原槽。输出经门控 RMSNorm 后送入 BF16 或 W8A8 输出投影。

MTP 每轮提议 4 个候选。CuTe kernel 在 5 个位置融合因果卷积、递归更新和门控 RMSNorm，并逐位置保存状态。若候选只接受一部分，引擎取该边界的卷积和递归状态继续生成。

![单 token GDN 解码的状态池读写与输出量化](diagrams/gdn-decode-fusion.svg)

[CUDA decode](../operators/gdn/cuda/decode.cu) · [CuTe 验证](../operators/gdn/cute/decode.py) · [MTP 状态提交](../myvllm/engine/model_runner.py)

## 混合前缀缓存

Prefill 在块边界保存 GDN 快照。KV 留在 GPU，被淘汰的快照可异步转存 CPU。新请求沿命中的 KV 块向前查找，从最近一个仍有 GDN 快照的边界继续计算。

![GDN 快照的 GPU 淘汰、CPU 转存和命中恢复](diagrams/hybrid-prefix-checkpoints.svg)

[前缀匹配](../myvllm/engine/hybrid/prefix.py) · [异步传输](../myvllm/engine/hybrid/prefix_offload.py)

## 请求抢占与恢复

抢占时，独立传输流将同一 token 位置的 KV 和 GDN 状态换出到 CPU，拷贝完成后才释放源块。换回时复用仍在 GPU 上的 KV 块。水位控制为后续 KV 增长预留空间，减少刚恢复就再次被抢占的情况。

![抢占时 KV 和 GDN 的换出、换回与事件顺序](diagrams/hybrid-swap-recovery.svg)

[调度与水位控制](../myvllm/engine/scheduler.py) · [换出与恢复](../myvllm/engine/hybrid/swap.py)
